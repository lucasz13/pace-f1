"""Feed-forward PPO baseline with action masking (README §13.1, Stage 4 arm 1).

Trains sb3-contrib's MaskablePPO on `MultiRaceEnv` and evaluates on a held-out
race pool with the SAME per-episode worlds for every policy compared, so
differences between arms are attributable to the policy (CRN, README §10.3).

Every run is identified per README §17 as
    YYYYMMDD_rl_ffppo_<reward>_<split>_s<seed>
and writes resolved config, metrics and the checkpoint under
artifacts/policies/<exp_id>/.

Heavy imports (torch, sb3) are deferred so the module and the CLI load without
them installed.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pace_f1.envs.gym_env import STAY_OUT
from pace_f1.rl.sampler import MultiRaceEnv, Pool, build_pool, usable_focals
from pace_f1.settings import ARTIFACT_DIR

DEFAULTS = {
    "arm": "ffppo",          # ffppo (MaskablePPO) | rppo (RecurrentPPO, LSTM) | grpo (group-relative, no critic)
    "history": 0,            # >0: stack the last k observations (MaskablePPO with a memory window)
    "rivals": "actual",      # actual (replay real plans) | reactive (sampled prior plans + RivalRule)
    "rival_sc_window": 8,
    "rival_undercut_gap": 2.5,
    "lstm_hidden_size": 128,
    "mask_in_obs": False,    # forced True for rppo, which has no hard masking
    "illegal_penalty": 0.0,  # per-step charge for an illegal action (rppo shaping)
    "train_years": [2018, 2019, 2020, 2021, 2022, 2023],
    "eval_years": [2024],
    "reward": "absolute",    # absolute (A only) | peer (A + peer_weight * pace-matched peer value)
    "loss_aversion": 2.0,    # reward='lossaverse': multiplier on negative A
    "peer_threshold_s": 0.080,
    "peer_weight": 1.0,
    "start_from": "grid",    # grid | lap1 (resume from the real end-of-lap-1 state)
    "obs": "v1",             # v1 (22 features) | v2 (+13: since-stop, undercut exposure, neighbours, circuit prior)
    "return_mode": "reference",  # reference (R = P_ref - P_policy, same world) | raw (R = -P_policy)
    "baseline": "group",     # grpo arm only: group (per-world group mean) | none (batch mean)
    "n_envs": 16,
    "total_timesteps": 300_000,
    "n_steps": 256,
    "batch_size": 512,
    "learning_rate": 3e-4,
    "gamma": 1.0,           # one terminal reward per race, no discounting
    "gae_lambda": 0.95,
    "ent_coef": 0.01,
    "clip_range": 0.2,
    "n_epochs": 4,
    "net_arch": [256, 256],
    "eval_episodes_per_race": 4,
    "eval_races": 21,
    "seed": 0,
    "device": "auto",
    "min_stint": 1,   # legality only; stint-length heuristics live in the enumerator
    # Initial logit bias on STAY_OUT. A uniform initial policy pits on 3 of 4 laps
    # (12 stops/race under the mask) and PPO has to *discover* staying out from
    # there; 2 of 10 v2 seeds never did, and raising the entropy bonus made all
    # 5 seeds linger there. +4.0 gives P(stay) ~ 0.95 at init (~3 stops/race);
    # +2.5 (P ~ 0.80) still produced ~10 stops under the mask.
    "stay_bias": 0.0,
}


def exp_id(cfg: dict, model: str | None = None) -> str:
    model = model or cfg.get("arm", "ffppo")
    if cfg.get("history", 0):
        model = f"{model}h{int(cfg['history'])}"
    split = "chrono" if cfg["eval_years"] == [2024] else "-".join(map(str, cfg["eval_years"]))
    # the step budget is part of the identity: a 1M control and a 300k run with
    # the same seed must never share (and overwrite) one directory
    budget = f"{cfg['total_timesteps'] // 1000}k"
    frame = "" if cfg.get("rivals", "actual") == "actual" else f"_{cfg['rivals']}"
    start = "" if cfg.get("start_from", "grid") == "grid" else f"_{cfg['start_from']}"
    if cfg.get("obs", "v1") != "v1":
        model = f"{model}o{cfg['obs']}"
    if cfg.get("return_mode", "reference") != "reference":
        model = f"{model}raw"
    if cfg.get("baseline", "group") != "group":
        model = f"{model}b{cfg['baseline']}"
    tag = f"_{cfg['tag']}" if cfg.get("tag") else ""   # free-form recipe label, e.g. ent3, sb
    return f"{datetime.now(UTC):%Y%m%d}_rl_{model}_{cfg['reward']}_{split}{frame}{start}_{budget}{tag}_s{cfg['seed']}"


def _env_kw(cfg: dict) -> dict:
    """Environment options implied by the arm: the recurrent policy cannot take
    a hard mask, so it sees the legality bits in the observation and pays for
    illegal actions instead."""
    from pace_f1.sim.state import RivalRule

    recurrent = cfg["arm"] == "rppo"
    kw = {
        "min_stint": cfg["min_stint"],
        "reward": cfg["reward"],
        "mask_in_obs": bool(cfg["mask_in_obs"] or recurrent),
        "illegal_penalty": float(cfg["illegal_penalty"]),
        "start_from": cfg.get("start_from", "grid"),
        "obs": cfg.get("obs", "v1"),
        "obs_ablate": tuple(cfg.get("obs_ablate", ()) or ()),
        "return_mode": cfg.get("return_mode", "reference"),
        "loss_aversion": float(cfg.get("loss_aversion", 2.0)),
        "peer_threshold_s": float(cfg.get("peer_threshold_s", 0.080)),
        "peer_weight": float(cfg.get("peer_weight", 1.0)),
    }
    if cfg["rivals"] == "reactive":
        kw["rival_plans"] = "sampled"
        kw["rival_rule"] = RivalRule(sc_window_laps=int(cfg["rival_sc_window"]),
                                     undercut_gap_s=float(cfg["rival_undercut_gap"]))
    elif cfg["rivals"] != "actual":
        raise ValueError(f"unknown rivals mode {cfg['rivals']!r}: use 'actual' or 'reactive'")
    return kw


class EpisodeStats:
    """Records every finished training episode (README §17: learning curves).

    Built lazily as an SB3 callback so the module imports without sb3.
    """

    def __new__(cls, out_dir: Path):
        from stable_baselines3.common.callbacks import BaseCallback

        class _CB(BaseCallback):
            def __init__(self):
                super().__init__(verbose=0)
                self.rows: list[dict] = []

            def _on_rollout_end(self) -> None:
                # flush incrementally so the curve can be monitored mid-run
                if self.rows:
                    import pandas as pd

                    pd.DataFrame(self.rows).to_csv(out_dir / "learning_curve.csv", index=False)

            def _on_step(self) -> bool:
                for info in self.locals.get("infos", []):
                    if "finish_position" in info:
                        self.rows.append({
                            "timesteps": int(self.num_timesteps),
                            "event_id": info.get("event_id"), "focal": info.get("focal"),
                            "finish_position": info["finish_position"],
                            "reference_position": info["reference_position"],
                            "absolute_value": info["absolute_value"],
                            "legal": bool(info["legal"]), "n_stops": info["n_stops"],
                            "illegal_actions": info["illegal_actions"], "retired": bool(info["retired"]),
                            "peer_value": info.get("peer_value", 0.0),
                            # behaviour: when and onto what it pitted (lap fractions), mask activity
                            "stop_laps": ";".join(str(l) for l, _ in info.get("stops", [])),
                            "stop_comps": ";".join(c[0] for _, c in info.get("stops", [])),
                            "mask_two_compound": info.get("mask_hits", {}).get("two_compound", 0),
                            "mask_inventory": info.get("mask_hits", {}).get("inventory", 0),
                        })
                return True

            def save(self) -> dict:
                import pandas as pd

                if not self.rows:
                    return {}
                df = pd.DataFrame(self.rows)
                df.to_csv(out_dir / "learning_curve.csv", index=False)
                # downsampled curve: mean pace-adjusted value per 10k-step bucket
                df["bucket"] = (df["timesteps"] // 10_000) * 10_000
                curve = df.groupby("bucket").agg(
                    episodes=("absolute_value", "size"),
                    mean_absolute_value=("absolute_value", "mean"),
                    mean_finish_position=("finish_position", "mean"),
                    illegal_action_rate=("illegal_actions", "mean"),
                    illegal_plan_rate=("legal", lambda x: 1.0 - x.mean()),
                    mean_stops=("n_stops", "mean"),
                ).reset_index()
                return {"n_train_episodes": len(df),
                        "curve": curve.round(4).to_dict(orient="records")}

        return _CB()


def _wrap(env, cfg: dict):
    if cfg.get("history", 0):
        from pace_f1.envs.wrappers import HistoryStack

        return HistoryStack(env, k=int(cfg["history"]))
    return env


def _make_vec_env(pool: Pool, cfg: dict, seed: int):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    def factory(rank: int):
        def _f():
            return _wrap(MultiRaceEnv(pool, seed=seed + 1000 * rank, **_env_kw(cfg)), cfg)
        return _f
    fns = [factory(k) for k in range(cfg["n_envs"])]
    return SubprocVecEnv(fns) if cfg["n_envs"] > 1 else DummyVecEnv(fns)


def evaluate_policy(model, pool: Pool, cfg: dict, seed: int = 12345, max_races: int | None = None) -> dict:
    """Score a policy (or `None` for the always-stay-out / reference baselines).

    Each (race, focal) episode draws its world from a seed fixed by
    (race index, focal index, episode), so every policy evaluated here faces the
    identical worlds — the reference position in each world is the actual plan's
    result in that same world, which makes `absolute_value` pace-adjusted.
    """
    from pace_f1.envs.gym_env import PitStopEnv

    rows = []
    races = pool[: max_races or len(pool)]
    for ri, (race, strat) in enumerate(races):
        for fi, car in enumerate(usable_focals(race, strat)):
            for ep in range(cfg["eval_episodes_per_race"]):
                env = _wrap(PitStopEnv(race, strat, car.driver_id, seed=seed + 10_000 * ri + 100 * fi + ep,
                                       **_env_kw(cfg)), cfg)
                obs, info = env.reset()
                done = False
                lstm_state, episode_start = None, np.ones((1,), dtype=bool)
                while not done:
                    mask = env.action_masks()
                    if model is None:
                        # rule baseline: one stop at lap 20 onto the hardest legal
                        # compound that differs from the one currently fitted
                        a = STAY_OUT
                        base = env.unwrapped
                        if base.lap + 1 == 20 and mask[1:].any():
                            cur = base.car.start_compound if not base.stops else base.stops[-1][1]
                            for cand, comp in ((3, "HARD"), (2, "MEDIUM"), (1, "SOFT")):
                                if mask[cand] and comp != cur:
                                    a = cand
                                    break
                    elif cfg["arm"] == "rppo":
                        a, lstm_state = model.predict(
                            obs, state=lstm_state, episode_start=episode_start, deterministic=True
                        )
                        episode_start = np.zeros((1,), dtype=bool)
                    else:
                        a, _ = model.predict(obs, action_masks=mask, deterministic=True)
                    obs, r, done, _, info = env.step(int(a))
                rows.append({
                    "event_id": race.event_id, "focal": car.driver_id, "episode": ep,
                    "finish_position": info["finish_position"], "reference_position": info["reference_position"],
                    "absolute_value": info["absolute_value"], "legal": info["legal"],
                    "n_stops": info["n_stops"], "illegal_actions": info["illegal_actions"],
                    "retired": info["retired"], "reward": r,
                    "peer_value": info.get("peer_value", 0.0), "n_peers": info.get("n_peers", 0),
                    "sc_total": info.get("sc_total", -1), "rival_reactions": info.get("rival_reactions", 0),
                    "stops": info.get("stops", []),
                })
    a = np.array([r["absolute_value"] for r in rows])
    return {
        "n_episodes": len(rows),
        "n_races": len(races),
        "mean_finish_position": float(np.mean([r["finish_position"] for r in rows])),
        "mean_reference_position": float(np.mean([r["reference_position"] for r in rows])),
        "mean_absolute_value": float(a.mean()),
        "absolute_value_ci90": [float(np.quantile(a, 0.05)), float(np.quantile(a, 0.95))],
        "share_better_than_reference": float((a > 0).mean()),
        "share_worse_than_reference": float((a < 0).mean()),
        "illegal_plan_rate": float(np.mean([not r["legal"] for r in rows])),
        "illegal_action_rate_per_episode": float(np.mean([r["illegal_actions"] for r in rows])),
        "mean_stops": float(np.mean([r["n_stops"] for r in rows])),
        "mean_peer_value": float(np.mean([r["peer_value"] for r in rows])),
        "mean_n_peers": float(np.mean([r["n_peers"] for r in rows])),
        "episodes": rows,
    }


def train(cfg_in: dict) -> dict:
    import torch
    cfg = {**DEFAULTS, **cfg_in}
    if cfg["arm"] == "grpo":
        from pace_f1.rl.grpo import train_grpo

        return train_grpo(cfg)
    eid = exp_id(cfg)
    out = ARTIFACT_DIR / "policies" / eid
    out.mkdir(parents=True, exist_ok=True)
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    train_pool = build_pool(cfg["train_years"])
    eval_pool = build_pool(cfg["eval_years"])
    t_pool = time.time() - t0

    vec = _make_vec_env(train_pool, cfg, cfg["seed"])
    common = dict(
        seed=cfg["seed"], device=device, verbose=0,
        n_steps=cfg["n_steps"], batch_size=cfg["batch_size"], learning_rate=cfg["learning_rate"],
        gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"], ent_coef=cfg["ent_coef"],
        clip_range=cfg["clip_range"], n_epochs=cfg["n_epochs"],
    )
    if cfg["arm"] == "rppo":
        from sb3_contrib import RecurrentPPO

        model = RecurrentPPO(
            "MlpLstmPolicy", vec, **common,
            policy_kwargs={"net_arch": cfg["net_arch"], "lstm_hidden_size": cfg["lstm_hidden_size"],
                           "n_lstm_layers": 1, "shared_lstm": False, "enable_critic_lstm": True},
        )
    elif cfg["arm"] == "ffppo":
        from sb3_contrib import MaskablePPO

        model = MaskablePPO("MlpPolicy", vec, **common, policy_kwargs={"net_arch": cfg["net_arch"]})
    else:
        raise ValueError(f"unknown arm {cfg['arm']!r}: use 'ffppo' or 'rppo'")
    if float(cfg.get("stay_bias", 0.0)) != 0.0:
        with torch.no_grad():
            model.policy.action_net.bias[STAY_OUT] += float(cfg["stay_bias"])
    from stable_baselines3.common.logger import configure

    # losses / KL / entropy / explained variance per update -> <out>/progress.csv,
    # written progressively so a run can be monitored while it trains
    model.set_logger(configure(str(out), ["csv"]))
    stats = EpisodeStats(out)
    t1 = time.time()
    model.learn(total_timesteps=cfg["total_timesteps"], callback=stats)
    t_train = time.time() - t1
    learning_curve = stats.save()
    vec.close()
    model.save(out / "policy.zip")

    t2 = time.time()
    metrics = {
        "exp_id": eid, "device": device, "config": cfg,
        "seconds": {"pool_build": round(t_pool, 1), "train": round(t_train, 1)},
        "train_pool_races": len(train_pool), "eval_pool_races": len(eval_pool),
        "learning_curve": learning_curve,
        "policy": evaluate_policy(model, eval_pool, cfg, max_races=cfg["eval_races"]),
        "baseline_one_stop_lap20": evaluate_policy(None, eval_pool, cfg, max_races=cfg["eval_races"]),
    }
    metrics["seconds"]["eval"] = round(time.time() - t2, 1)
    for k in ("policy", "baseline_one_stop_lap20"):
        metrics[k + "_summary"] = {kk: v for kk, v in metrics[k].items() if kk != "episodes"}
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    slim = {k: v for k, v in metrics.items() if k not in ("policy", "baseline_one_stop_lap20")}
    with open(out / "summary.json", "w") as f:
        json.dump(slim, f, indent=2, default=str)
    return slim


def load_config(path: str | Path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text()).get("rl", {})
