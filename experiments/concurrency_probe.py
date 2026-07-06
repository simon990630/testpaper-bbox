"""Concurrency probe for the glm-5v-turbo verify call.

Fires N identical verify-style requests in parallel and reports per-call
latency, success rate, and any 429 / rate-limit responses. Used to decide
whether ThreadPoolExecutor(max_workers=4) in pipeline.run_bbox_pipeline
can safely be bumped to 5, 10, or higher.

Usage:
    python concurrency_probe.py --image path/to/crop.png --levels 5,10,15
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Make the workflow package importable when run from the repo root.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workflow.glm_client import call_glm  # noqa: E402

# A short, representative verify-style prompt. Uses thinking=True to match
# the real verify path (thinking is the dominant latency component).
PROMPT = """这是一张试卷的局部裁剪图。请简要判断：图中的题目内容是否完整可见？
只输出 JSON：{"complete": true 或 false, "notes": "简述"}"""


def fire_one(idx: int, image: str) -> dict:
    t0 = time.perf_counter()
    try:
        res = call_glm([image], PROMPT, thinking=True, temperature=0.2, top_p=0.6, timeout=120)
        dt = time.perf_counter() - t0
        ok = bool(res.get("success"))
        err = res.get("error") or ""
        has_429 = "429" in err
        return {"idx": idx, "ok": ok, "dt": dt, "err": err, "rate_limited": has_429}
    except Exception as e:
        dt = time.perf_counter() - t0
        return {"idx": idx, "ok": False, "dt": dt, "err": f"exception: {e}", "rate_limited": False}


def run_level(image: str, n: int) -> dict:
    print(f"\n=== N={n} ===", flush=True)
    t0 = time.perf_counter()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(fire_one, i, image) for i in range(n)]
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            tag = "OK" if r["ok"] else ("429" if r["rate_limited"] else "ERR")
            print(f"  [{len(results):>2}/{n}] idx={r['idx']:>2}  {tag:<3}  {r['dt']:5.1f}s  "
                  f"{r['err'][:80] if not r['ok'] else ''}", flush=True)
    wall = time.perf_counter() - t0
    oks = [r for r in results if r["ok"]]
    fails = [r for r in results if not r["ok"]]
    rate_429 = sum(1 for r in fails if r["rate_limited"])
    lat = sorted(r["dt"] for r in oks)
    return {
        "n": n,
        "wall": wall,
        "ok": len(oks),
        "fail": len(fails),
        "rate_429": rate_429,
        "p50": lat[len(lat) // 2] if lat else None,
        "p99": lat[-1] if lat else None,
        "min": lat[0] if lat else None,
        "max": lat[-1] if lat else None,
        "mean": statistics.mean(lat) if lat else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="path to a crop image to send in every call")
    ap.add_argument("--levels", default="5,10,15", help="comma-separated concurrency levels")
    args = ap.parse_args()
    levels = [int(x) for x in args.levels.split(",") if x.strip()]

    print(f"image: {args.image}")
    print(f"levels: {levels}")
    print(f"prompt tokens (approx): small static prompt + 1 image, thinking=ON")

    summary: list[dict] = []
    for n in levels:
        summary.append(run_level(args.image, n))

    print("\n========== SUMMARY ==========")
    print(f"{'N':>4} {'wall':>7} {'ok':>4} {'fail':>5} {'429':>4} {'p50':>6} {'p99':>6} {'max':>6}")
    for s in summary:
        print(f"{s['n']:>4} {s['wall']:>6.1f}s {s['ok']:>4} {s['fail']:>5} {s['rate_429']:>4} "
              f"{(f'{s['p50']:.1f}s' if s['p50'] else '—'):>6} "
              f"{(f'{s['p99']:.1f}s' if s['p99'] else '—'):>6} "
              f"{(f'{s['max']:.1f}s' if s['max'] else '—'):>6}")


if __name__ == "__main__":
    main()
