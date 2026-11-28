"""Group-relative policy optimisation (GRPO) for the pit-stop policy.

Why. The PPO diagnosis (Stage 4 v1) found a critic that explained under a third
of the reward variance: a race outcome is dominated by the *world* (safety
cars, retirements, rivals' plans), not by the focal car's decisions, so the
advantage a critic can offer is mostly noise. The simulator, however, supports
common random numbers: the same world can be replayed under different action
sequences. GRPO uses that directly — for every (race, focal, world) it samples a
*group* of G trajectories from the current policy on the identical world and
scores each against the group mean. The group baseline removes the world
component of the reward exactly, with no critic to fit.

    A_i = (R_i - mean_g R) / (std_g R + eps)          per trajectory
    L   = -E[min(rho * A, clip(rho, 1-c, 1+c) * A)] - ent * H   (PPO clip, no value loss)

Everything else is shared with the PPO arms: the same masked environment
(hard legality mask, lap-1 start, rival model, reward), the same evaluation
protocol (`evaluate_policy`), the same run-directory layout so the curves page
picks the run up. `arm: grpo` in a config routes `pace-f1 rl train` here.

Compute. Rollouts run in a fork pool of worker processes; each task is one
group on one world. The policy is a small CPU MLP, so the rollout cost is the
simulator, as with PPO.
"""

from __future__ import annotations

import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from pace_f1.envs.gym_env import PitStopEnv
from pace_f1.rl.sampler import Pool, build_pool, usable_focals
from pace_f1.settings import ARTIFACT_DIR

GRPO_DEFAULTS = {
    "group_size": 8,           # trajectories per world
    "groups_per_iter": 64,     # worlds per policy update
    "grpo_epochs": 4,
    "minibatch": 2048,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "learning_rate": 3e-4,
    "max_grad_norm": 0.5,
    "workers": 16,
}


# ----------------------------------------------------------------- policy
class MaskedMLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int]):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_actions)

    def logits(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.head(self.body(obs))
        return z.masked_fill(~mask, -1e9)

    @torch.no_grad()
    def predict(self, obs, action_masks=None, deterministic=True):
        """sb3-compatible signature so `evaluate_policy` can score this policy."""
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32)).reshape(1, -1)
        m = (torch.ones(1, self.head.out_features, dtype=torch.bool) if action_masks is None
             else torch.as_tensor(np.asarray(action_masks, dtype=bool)).reshape(1, -1))
        lg = self.logits(o, m)
        a = lg.argmax(-1) if deterministic else torch.distributions.Categorical(logits=lg).sample()
        return int(a.item()), None


# ---------------------------------------------------------------- workers
_W: dict = {}


def _worker_init(pool: Pool, env_kw: dict, arch: list[int], obs_dim: int, n_actions: int):
    torch.set_num_threads(1)
    _W["pool"], _W["env_kw"] = pool, env_kw
    _W["policy"] = MaskedMLPPolicy(obs_dim, n_actions, arch)
    _W["weights_path"] = None


def _rollout_group(task: tuple) -> dict:
    """One world, G trajectories from the current policy. Returns flat arrays."""
    weights_path, race_idx, focal, world_seed, G = task
    if _W["weights_path"] != weights_path:
        _W["policy"].load_state_dict(torch.load(weights_path, map_location="cpu"))
        _W["weights_path"] = weights_path
    pol: MaskedMLPPolicy = _W["policy"]
    race, strat = _W["pool"][race_idx]
    obs_l, mask_l, act_l, logp_l, traj_l, rewards, infos = [], [], [], [], [], [], []
    for g in range(G):
        env = PitStopEnv(race, strat, focal, seed=world_seed, **_W["env_kw"])
        obs, _ = env.reset()
        done, ret = False, 0.0
        while not done:
            mask = env.action_masks()
            with torch.no_grad():
                lg = pol.logits(torch.as_tensor(obs).reshape(1, -1), torch.as_tensor(mask).reshape(1, -1))
                dist = torch.distributions.Categorical(logits=lg)
                a = dist.sample()
                lp = dist.log_prob(a)
            obs_l.append(obs.copy()); mask_l.append(mask.copy()); act_l.append(int(a)); logp_l.append(float(lp)); traj_l.append(g)
            obs, r, done, _, info = env.step(int(a))
            ret += r
        rewards.append(ret)
        infos.append({k: info[k] for k in ("finish_position", "reference_position", "absolute_value", "legal",
                                             "n_stops", "illegal_actions", "retired", "peer_value", "stops", "mask_hits")})
    return {"obs": np.asarray(obs_l, np.float32), "mask": np.asarray(mask_l, bool), "act": np.asarray(act_l, np.int64),
            "logp": np.asarray(logp_l, np.float32), "traj": np.asarray(traj_l, np.int64),
            "rewards": np.asarray(rewards, np.float32), "infos": infos, "event_id": race.event_id, "focal": focal}


# ------------------------------------------------------------------ train
def train_grpo(cfg: dict) -> dict:
    from pace_f1.rl.ppo import _env_kw, evaluate_policy, exp_id

    cfg = {**GRPO_DEFAULTS, **cfg}
    eid = exp_id(cfg)
    out = ARTIFACT_DIR / "policies" / eid
    out.mkdir(parents=True, exist_ok=True)
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    t0 = time.time()
    train_pool = build_pool(cfg["train_years"])
    eval_pool = build_pool(cfg["eval_years"])
    t_pool = time.time() - t0
    env_kw = _env_kw(cfg)
    probe = PitStopEnv(train_pool[0][0], train_pool[0][1], train_pool[0][0].cars[0].driver_id, **env_kw)
    obs_dim, n_actions = probe.observation_space.shape[0], probe.action_space.n
    focals = [(ri, c.driver_id) for ri, (race, strat) in enumerate(train_pool) for c in usable_focals(race, strat)]

    policy = MaskedMLPPolicy(obs_dim, n_actions, cfg["net_arch"]).to(device)
    if float(cfg.get("stay_bias", 0.0)) != 0.0:
        from pace_f1.envs.gym_env import STAY_OUT
        with torch.no_grad():
            policy.head.bias[STAY_OUT] += float(cfg["stay_bias"])
    opt = torch.optim.Adam(policy.parameters(), lr=cfg["learning_rate"])
    G, n_groups = int(cfg["group_size"]), int(cfg["groups_per_iter"])
    ctx = get_context("fork")
    workers = ctx.Pool(int(cfg["workers"]), initializer=_worker_init,
                       initargs=(train_pool, env_kw, cfg["net_arch"], obs_dim, n_actions))
    weights_dir = out / "_weights"; weights_dir.mkdir(exist_ok=True)

    rows, progress, steps, it = [], [], 0, 0
    t1 = time.time()
    try:
        while steps < cfg["total_timesteps"]:
            it += 1
            wpath = str(weights_dir / f"it{it}.pt")
            torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, wpath)
            tasks = []
            for _ in range(n_groups):
                ri, focal = focals[int(rng.integers(len(focals)))]
                tasks.append((wpath, ri, focal, int(rng.integers(2**31 - 1)), G))
            groups = workers.map(_rollout_group, tasks, chunksize=1)

            # ---- group-relative advantages ------------------------------------
            O, M, A_, LP, ADV = [], [], [], [], []
            gstd, gspan = [], []
            all_returns = np.concatenate([g["rewards"] for g in groups]).tolist()
            for gr in groups:
                R = gr["rewards"]
                mu, sd = float(R.mean()), float(R.std())
                gstd.append(sd); gspan.append(float(R.max() - R.min()))
                if cfg.get("baseline", "group") == "none":
                    # no per-world baseline: the batch mean is subtracted later,
                    # so a group contributes its raw deviation from the run mean
                    adv_traj = R - float(np.mean(all_returns)) if all_returns else R - mu
                else:
                    adv_traj = (R - mu) / (sd + 1e-6) if sd > 1e-6 else np.zeros_like(R)
                steps += len(gr["act"])
                for k, info in enumerate(gr["infos"]):
                    rows.append({"timesteps": steps, "event_id": gr["event_id"], "focal": gr["focal"],
                                 "finish_position": info["finish_position"], "reference_position": info["reference_position"],
                                 "absolute_value": info["absolute_value"], "legal": bool(info["legal"]),
                                 "n_stops": info["n_stops"], "illegal_actions": info["illegal_actions"],
                                 "retired": bool(info["retired"]), "peer_value": info["peer_value"],
                                 "stop_laps": ";".join(str(l) for l, _ in info["stops"]),
                                 "stop_comps": ";".join(c[0] for _, c in info["stops"]),
                                 "mask_two_compound": info["mask_hits"].get("two_compound", 0),
                                 "mask_inventory": info["mask_hits"].get("inventory", 0)})
                if sd <= 1e-6 and cfg.get("baseline", "group") != "none":
                    continue        # identical outcomes: no learning signal in this world
                O.append(gr["obs"]); M.append(gr["mask"]); A_.append(gr["act"]); LP.append(gr["logp"])
                ADV.append(adv_traj[gr["traj"]])
            if not O:
                continue
            O = torch.as_tensor(np.concatenate(O), device=device)
            M = torch.as_tensor(np.concatenate(M), device=device)
            A_ = torch.as_tensor(np.concatenate(A_), device=device)
            LP = torch.as_tensor(np.concatenate(LP), device=device)
            ADV = torch.as_tensor(np.concatenate(ADV), dtype=torch.float32, device=device)
            if cfg.get("baseline", "group") == "none":
                # the group arm is normalised per world by construction; normalise
                # the batch here too, or the two arms differ in effective step size
                # as well as in baseline and the comparison confounds the two
                ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-6)

            # ---- PPO-clip update, no critic -----------------------------------
            n = len(A_); kls, clips, pgs, ents = [], [], [], []
            for _ in range(int(cfg["grpo_epochs"])):
                perm = torch.randperm(n, device=device)
                for s0 in range(0, n, int(cfg["minibatch"])):
                    idx = perm[s0:s0 + int(cfg["minibatch"])]
                    lg = policy.logits(O[idx], M[idx])
                    dist = torch.distributions.Categorical(logits=lg)
                    lp = dist.log_prob(A_[idx])
                    ratio = torch.exp(lp - LP[idx])
                    adv = ADV[idx]
                    pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - cfg["clip_range"], 1 + cfg["clip_range"]) * adv).mean()
                    ent = dist.entropy().mean()
                    loss = pg - cfg["ent_coef"] * ent
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), cfg["max_grad_norm"])
                    opt.step()
                    with torch.no_grad():
                        kls.append(float((LP[idx] - lp).mean())); clips.append(float(((ratio - 1).abs() > cfg["clip_range"]).float().mean()))
                        pgs.append(float(pg)); ents.append(float(ent))
            progress.append({"time/time_elapsed": round(time.time() - t1), "time/total_timesteps": steps, "time/iterations": it,
                             "train/policy_gradient_loss": float(np.mean(pgs)), "train/entropy_loss": -float(np.mean(ents)),
                             "train/approx_kl": float(np.mean(kls)), "train/clip_fraction": float(np.mean(clips)),
                             "train/value_loss": np.nan, "train/explained_variance": np.nan,
                             "train/group_reward_std": float(np.mean(gstd)), "train/group_reward_span": float(np.mean(gspan)),
                             "train/groups_informative": float(np.mean([s > 1e-6 for s in gstd]))})
            pd.DataFrame(progress).to_csv(out / "progress.csv", index=False)
            pd.DataFrame(rows).to_csv(out / "learning_curve.csv", index=False)
            if it > 1:
                os.remove(str(weights_dir / f"it{it - 1}.pt"))
    finally:
        workers.close(); workers.join()
    t_train = time.time() - t1

    policy = policy.cpu().eval()
    torch.save(policy.state_dict(), out / "policy.pt")
    df = pd.DataFrame(rows)
    df["bucket"] = (df["timesteps"] // 10_000) * 10_000
    learning_curve = df.groupby("bucket").agg(
        episodes=("absolute_value", "size"), mean_absolute_value=("absolute_value", "mean"),
        mean_finish_position=("finish_position", "mean"), illegal_action_rate=("illegal_actions", "mean"),
        illegal_plan_rate=("legal", lambda x: 1.0 - x.mean()), mean_stops=("n_stops", "mean"),
    ).reset_index().to_dict(orient="list")

    t2 = time.time()
    metrics = {
        "exp_id": eid, "device": device, "config": cfg,
        "seconds": {"pool_build": round(t_pool, 1), "train": round(t_train, 1)},
        "train_pool_races": len(train_pool), "eval_pool_races": len(eval_pool),
        "learning_curve": learning_curve,
        "policy": evaluate_policy(policy, eval_pool, cfg, max_races=cfg["eval_races"]),
    }
    metrics["seconds"]["eval"] = round(time.time() - t2, 1)
    metrics["policy_summary"] = {k: v for k, v in metrics["policy"].items() if k != "episodes"}
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    slim = {k: v for k, v in metrics.items() if k != "policy"}
    with open(out / "summary.json", "w") as f:
        json.dump(slim, f, indent=2, default=str)
    return slim
