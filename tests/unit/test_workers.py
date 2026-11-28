"""The staggered launcher: results, dead workers, and the memory gate."""

import os
import time

from pace_f1.utils import workers


def _timed(job):
    start = time.time()
    time.sleep(1.0)
    return job, start, time.time()


def _dies(job):
    if job == "bad":
        os._exit(3)
    return job


def test_every_job_returns_and_two_can_overlap():
    out = list(workers.run_staggered(_timed, [1, 2, 3], workers=2, min_free_gb=0.0,
                                     stagger_s=0.0, poll_s=0.05))
    assert sorted(job for job, _, _ in out) == [1, 2, 3]
    spans = sorted((s, e) for _, s, e in out)
    assert any(b[0] < a[1] for a, b in zip(spans, spans[1:]))


def test_a_dead_worker_is_reported_and_the_rest_finish():
    out = list(workers.run_staggered(_dies, ["ok", "bad", "fine"], workers=2, min_free_gb=0.0,
                                     stagger_s=0.0, poll_s=0.05))
    assert "ok" in out and "fine" in out
    assert any("'bad'" in str(m) and "exit code 3" in str(m) for m in out)


def test_short_memory_runs_jobs_one_at_a_time():
    logged = []
    out = list(workers.run_staggered(_timed, [1, 2], workers=2, min_free_gb=1e9,
                                     stagger_s=0.0, poll_s=0.05, log=logged.append))
    (_, s1, e1), (_, s2, e2) = sorted(out, key=lambda r: r[1])
    assert s2 >= e1                                   # the second waited for the first
    assert logged and "waiting for memory" in logged[0]
