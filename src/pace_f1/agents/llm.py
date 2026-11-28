"""Provider-agnostic LLM calls with a result cache (plan §9.11).

One interface, `Adapter.complete(system, prompt, schema, model)`, returning the
structured output and token counts. `ClaudeCLI` runs headless `claude -p` on the
author's subscription for development; the API adapters for the final
cross-family runs plug in behind the same interface.

Every call is cached by (adapter, model, system, prompt, schema) in
artifacts/agents/cache/, so any reported number can be regenerated without a
new call, and the pilot gives real token counts.

The CLI runs in an empty sandbox folder with no tools and no setting sources,
so an agent sees the fact sheet and nothing of this project (its files, notes or
the known-case list).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Protocol

from pace_f1.settings import ARTIFACT_DIR

CACHE = ARTIFACT_DIR / "agents" / "cache"
SANDBOX = ARTIFACT_DIR / "agents" / "sandbox"


@dataclass
class LLMResult:
    output: dict | None
    text: str
    adapter: str
    model: str
    usage: dict = field(default_factory=dict)
    cost_usd: float = 0.0
    seconds: float = 0.0
    cached: bool = False
    error: str | None = None


class Adapter(Protocol):
    name: str

    def complete(self, system: str, prompt: str, schema: dict, model: str) -> LLMResult: ...


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:32]


def api_env() -> dict:
    """The environment for `claude -p`: billed to an Anthropic API key, never to a claude.ai plan.

    The key comes from ANTHROPIC_API_KEY, or from the repo's `.env` file (gitignored,
    one line `ANTHROPIC_API_KEY=...`). Without a key, agent runs stop here, because
    `claude -p` would otherwise fall back to the logged-in subscription. Set
    PACE_ALLOW_SUBSCRIPTION=1 to allow that on purpose.
    """
    import os
    env = dict(os.environ)
    if not env.get("ANTHROPIC_API_KEY"):
        from pace_f1.settings import PROJECT_ROOT
        f = PROJECT_ROOT / ".env"
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                k, _, v = line.strip().partition("=")
                if k.strip() == "ANTHROPIC_API_KEY" and v.strip():
                    env["ANTHROPIC_API_KEY"] = v.strip().strip('"').strip("'")
    if not env.get("ANTHROPIC_API_KEY") and env.get("PACE_ALLOW_SUBSCRIPTION") != "1":
        raise RuntimeError("no ANTHROPIC_API_KEY (env or .env): agent runs are billed to an API key only")
    return env


class ClaudeCLI:
    """Headless Claude Code (`claude -p`), structured output via --json-schema."""

    name = "claude_cli"

    def __init__(self, timeout_s: float = 600.0, retries: int = 2, cache: bool = True):
        self.exe = shutil.which("claude")
        if self.exe is None:
            raise RuntimeError("claude CLI not found on PATH")
        self.timeout_s, self.retries, self.cache = timeout_s, retries, cache
        self.env = api_env()
        SANDBOX.mkdir(parents=True, exist_ok=True)
        CACHE.mkdir(parents=True, exist_ok=True)

    def complete(self, system: str, prompt: str, schema: dict, model: str) -> LLMResult:
        f = CACHE / f"{_key(self.name, model, system, prompt, schema)}.json"
        if self.cache and f.exists():
            return LLMResult(**(json.loads(f.read_text(encoding="utf-8")) | {"cached": True}))
        cmd = [self.exe, "-p", "--model", model, "--output-format", "json", "--tools", "",
               "--no-session-persistence", "--setting-sources", "", "--system-prompt", system,
               "--json-schema", json.dumps(schema)]
        err = None
        for _ in range(self.retries + 1):
            t = time.time()
            try:
                r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                                   cwd=SANDBOX, timeout=self.timeout_s, env=self.env)
                d = json.loads(r.stdout)
            except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                err = f"{type(exc).__name__}: {exc}"
                continue
            out = d.get("structured_output")
            if d.get("is_error") or out is None:
                err = f"cli error: {str(d.get('result'))[:300]}"
                continue
            mu = next(iter(d.get("modelUsage", {}).values()), {})
            res = LLMResult(out, d.get("result", ""), self.name, mu.get("canonicalModel", model),
                            usage={k: d.get("usage", {}).get(k, 0) for k in
                                   ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                    "cache_creation_input_tokens")},
                            cost_usd=float(d.get("total_cost_usd", 0.0)), seconds=round(time.time() - t, 1))
            if self.cache:
                f.write_text(json.dumps(asdict(res)), encoding="utf-8")
            return res
        return LLMResult(None, "", self.name, model, error=err)
