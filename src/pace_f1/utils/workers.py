"""One spawned process per job, each started only when memory allows.

The author's PC often has 2-5 GB free, and a review worker peaks at about
0.5-0.9 GB while it loads. A fixed pool starts every worker at once; here the
first job starts immediately and another only when fewer than `workers` are
running, `stagger_s` has passed since the last start (so the previous worker's
load peak has settled), and at least `min_free_gb` of RAM is available. Each
job gets a fresh process, so memory is returned between jobs. A job whose
process dies (e.g. out of memory) is reported, not retried; the scripts skip
finished rounds, so a rerun resumes it.
"""

from __future__ import annotations

import queue
import time
from collections.abc import Callable, Iterable, Iterator
from multiprocessing import get_context


def free_gb() -> float | None:
    """Available physical memory in GB, or None when it cannot be read."""
    try:
        import psutil
    except ImportError:
        return None
    return psutil.virtual_memory().available / 2**30


def _call(fn, job, idx, q) -> None:
    q.put((idx, fn(job)))


def run_staggered(fn: Callable, jobs: Iterable, workers: int, min_free_gb: float = 2.0,
                  stagger_s: float = 120.0, poll_s: float = 5.0,
                  log: Callable[[str], None] = lambda m: print(m, flush=True)) -> Iterator:
    """Yield fn(job) as jobs finish; fn must be a picklable top-level function.

    With unknown free memory (no psutil) only one job runs at a time.
    """
    mp = get_context("spawn")
    q = mp.Queue()
    pending = list(enumerate(jobs))
    running: dict[int, tuple] = {}             # idx -> (process, job, polls since exit)
    results: dict[int, object] = {}
    last_start = float("-inf")
    waiting = False
    while pending or running:
        while True:
            try:
                idx, res = q.get(timeout=0.05)
            except queue.Empty:
                break
            results[idx] = res
        for idx, (p, job, polls) in list(running.items()):
            if p.is_alive():
                continue
            if idx in results:
                p.join()
                del running[idx]
                yield results.pop(idx)
            elif p.exitcode != 0 or polls >= 3:
                p.join()
                del running[idx]
                yield f"job {job!r} died without a result (exit code {p.exitcode})"
            else:                               # exited cleanly; result still in the pipe
                running[idx] = (p, job, polls + 1)
        if pending and len(running) < workers and time.monotonic() - last_start >= stagger_s:
            free = free_gb()
            if not running or (free is not None and free >= min_free_gb):
                idx, job = pending.pop(0)
                p = mp.Process(target=_call, args=(fn, job, idx, q))
                p.start()
                running[idx] = (p, job, 0)
                last_start = time.monotonic()
                waiting = False
                continue
            if not waiting:
                shown = "unknown" if free is None else f"{free:.1f} GB"
                log(f"waiting for memory before the next job: {shown} free, need {min_free_gb} GB")
                waiting = True
        time.sleep(poll_s)
