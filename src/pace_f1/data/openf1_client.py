"""Minimal OpenF1 API client with throttling, 429 backoff, and raw-JSON caching.

Raw zone contract (immutable): every successful response is written once to
``data/raw/openf1/<endpoint>/<params-hash>.json`` and never re-fetched. The
cached file stores the full request URL and params alongside the payload so
the raw zone is self-describing.

API docs: https://openf1.org/docs/  (base: https://api.openf1.org/v1/)
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

BASE_URL = "https://api.openf1.org/v1"
DEFAULT_CACHE_DIR = Path("data/raw/openf1")


class OpenF1Error(RuntimeError):
    """Raised when a request ultimately fails after retries."""


def _params_hash(params: Mapping[str, Any]) -> str:
    """Stable short hash of a params mapping (order-independent)."""
    canonical = json.dumps(
        {str(k): str(v) for k, v in params.items()}, sort_keys=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class OpenF1Client:
    """Throttled, caching client for the unauthenticated OpenF1 API.

    Parameters
    ----------
    cache_dir:
        Root of the raw cache zone (default ``data/raw/openf1``).
    min_interval_s:
        Minimum seconds between HTTP requests (~2 req/s by default).
    max_retries:
        Attempts per request before giving up.
    backoff_429_s:
        Base sleep after an HTTP 429; grows linearly with each retry.
    """

    def __init__(
        self,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        min_interval_s: float = 0.5,
        max_retries: int = 6,
        backoff_429_s: float = 30.0,
        timeout_s: float = 60.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.backoff_429_s = backoff_429_s
        self._last_request_t = 0.0
        self._http = httpx.Client(timeout=timeout_s, follow_redirects=True)
        self.n_http_requests = 0
        self.n_cache_hits = 0

    # ------------------------------------------------------------------ cache

    def cache_path(self, endpoint: str, params: Mapping[str, Any]) -> Path:
        endpoint = endpoint.strip("/")
        return self.cache_dir / endpoint / f"{_params_hash(params)}.json"

    # ------------------------------------------------------------------ fetch

    def fetch(
        self, endpoint: str, params: Mapping[str, Any] | None = None
    ) -> Any:
        """Return parsed JSON for ``GET {BASE_URL}/{endpoint}?{params}``.

        Serves from the raw cache when present (immutable zone: a cached
        response is never re-fetched). On a miss, throttles, retries on
        HTTP 429 / 5xx with backoff, then caches and returns the payload.

        The OpenF1 API returns ``{"detail": "No results found."}`` (a dict)
        for empty result sets; that is cached and returned verbatim, so
        callers should be prepared for non-list payloads.
        """
        params = dict(params or {})
        endpoint = endpoint.strip("/")
        path = self.cache_path(endpoint, params)

        if path.exists():
            self.n_cache_hits += 1
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)["data"]

        url = f"{BASE_URL}/{endpoint}"
        status, data = self._request_with_retries(url, params)

        path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "url": url,
            "endpoint": endpoint,
            "params": params,
            "status": status,
            "fetched_at": datetime.now(UTC).isoformat(),
            "data": data,
        }
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(envelope, fh)
        tmp.replace(path)  # atomic-ish: never leave a half-written cache file
        return data

    # --------------------------------------------------------------- internal

    def _throttle(self) -> None:
        wait = self.min_interval_s - (time.monotonic() - self._last_request_t)
        if wait > 0:
            time.sleep(wait)

    def _request_with_retries(
        self, url: str, params: Mapping[str, Any]
    ) -> tuple[int, Any]:
        """Return (status_code, parsed_json).

        OpenF1 signals an empty result set with HTTP 404 and a body of
        ``{"detail": "No results found."}``; that is treated as a valid
        (empty) response, not an error.
        """
        last_err: str | None = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                self._last_request_t = time.monotonic()
                self.n_http_requests += 1
                resp = self._http.get(url, params=params)
            except httpx.HTTPError as exc:  # network hiccup: brief retry
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(5.0 * attempt)
                continue

            if resp.status_code in (200, 404):
                try:
                    return resp.status_code, resp.json()
                except json.JSONDecodeError as exc:
                    last_err = f"invalid JSON: {exc}"
                    time.sleep(5.0 * attempt)
                    continue
            if resp.status_code == 429:
                sleep_s = self.backoff_429_s * attempt
                time.sleep(sleep_s)
                continue
            if resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}"
                time.sleep(5.0 * attempt)
                continue
            # 4xx other than 429: not retryable
            raise OpenF1Error(
                f"GET {url} params={dict(params)} -> HTTP {resp.status_code}: "
                f"{resp.text[:300]}"
            )
        raise OpenF1Error(
            f"GET {url} params={dict(params)} failed after "
            f"{self.max_retries} attempts (last error: {last_err})"
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OpenF1Client:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
