"""Recompute the V06 single-entry baseline using the Python standard library."""

import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def percentile(values, q):
    ordered = sorted(values)
    index = (len(values) - 1) * q
    low = math.floor(index)
    return ordered[low] + (ordered[math.ceil(index)] - ordered[low]) * (index - low)


def verify(folder):
    env = json.loads((folder / "environment.json").read_text())
    s = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "turns.jsonl").read_text().splitlines()]
    assert env["upstream"] == (HERE / "base.sha").read_text().strip()
    assert env["script_sha256"] == hashlib.sha256((HERE / "bench_setup.py").read_bytes()).hexdigest()
    assert env["setup_capacity"] == 1 and env["settings"]["cache_setup"] and env["settings"]["cuda_graphs"]
    assert not env["settings"]["warmup_variable_chunks"]
    assert len(rows) == s["turns"] == 12 and "".join(row["reference"] for row in rows) == "AB" * 6
    keys = [r["prompt_key"] for r in rows]
    assert len(set(keys)) == 2 and keys == keys[:2] * 6
    assert [r["encode_calls"] for r in rows] == [1, 1] + [0] * 10 and s["encode_hits"] == 10
    assert [r["setup_calls"] for r in rows] == [1] * 12 and s["setup_hits"] == 0
    assert len({row["samples"] for row in rows}) == 1 and rows[0]["samples"] > 0
    assert s["all_prompts_evicted"]
    assert all(v > 0 for v in s["graphs_end"].values()) and len(s["graphs_end"]) == 2
    times = [r["setup_ms"] for r in rows]
    assert all(math.isfinite(t) and t > 0 for t in times)
    median, p95 = statistics.median(times), percentile(times, 0.95)
    assert math.isclose(median, s["setup_ms_p50"]) and math.isclose(p95, s["setup_ms_p95"])
    for state in ("before_evict", "after_evict"):
        for key in ("allocated", "reserved"):
            mib = (s[state + "_bytes"][key] - s["startup_bytes"][key]) / 2**20
            assert math.isclose(mib, s[state + "_delta_mib"][key])
    allocated, reserved = (s["after_evict_delta_mib"][key] for key in ("allocated", "reserved"))
    print(
        f"{folder.name}  hits=10/0  p50={median:.2f} ms  p95={p95:.2f} ms  "
        f"turns 3-12 median={statistics.median(times[2:]):.2f} ms  "
        f"post-eviction delta={allocated:.2f}/{reserved:.2f} MiB  samples={rows[0]['samples']}"
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions")
    runs = sorted((HERE / "results").glob("*-single"))
    if not runs:
        raise SystemExit("No runs found")
    for run in runs:
        if not (run / "summary.json").is_file():
            raise SystemExit(f"Run still in progress or interrupted, missing summary.json in {run}")
        verify(run)
