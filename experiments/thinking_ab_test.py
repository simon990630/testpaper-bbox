"""A/B test: thinking=True vs thinking=False on the verify path.

For each sample image, OCR runs once (shared). Each detected question is then
verified TWICE in parallel — once with thinking=True, once with thinking=False
— and we record verdict + latency. The comparison shows:
  * Per-question latency delta (how much does thinking add?)
  * Disagreement rate (where does thinking flip the verdict?)
  * Error rate (does either mode fail more?)

Usage:
    python thinking_ab_test.py --image a.png --image b.png
    python thinking_ab_test.py --image a.png --rounds 3   # repeat to reduce noise
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workflow.glm_client import call_glm, call_layout_parsing  # noqa: E402
from workflow.pipeline import (  # noqa: E402
    _build_questions,
    _context_overlay,
)
from workflow.prompts import VERIFY  # noqa: E402
from workflow.parsing import extract_json  # noqa: E402


def _verify_once(image_path: str, q, expected: str, W: int, H: int, *, thinking: bool) -> dict:
    """One verify call. Returns {ok, complete, dt, error, raw}."""
    # Re-render the context overlay into a fresh temp file each call.
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    _context_overlay(image_path, q.boxes_px(), tmp.name, W, H)
    prompt = VERIFY.format(q=q.q, expected=expected or "(none)")
    t0 = time.perf_counter()
    try:
        res = call_glm([tmp.name], prompt, thinking=thinking,
                       temperature=0.2, top_p=0.6, timeout=120)
        dt = time.perf_counter() - t0
        if not res.get("success"):
            return {"ok": False, "complete": None, "dt": dt,
                    "error": res.get("error") or "no_success", "raw": ""}
        parsed = extract_json(res["content"]) or {}
        return {"ok": True,
                "complete": parsed.get("complete"),
                "notes": (parsed.get("notes") or "")[:120],
                "dt": dt, "error": "", "raw": res["content"][:200]}
    except Exception as e:
        return {"ok": False, "complete": None, "dt": time.perf_counter() - t0,
                "error": f"exception: {e}", "raw": ""}
    finally:
        try:
            import os
            os.unlink(tmp.name)
        except OSError:
            pass


def run_image(image_path: str, rounds: int) -> list[dict]:
    """Run OCR once, then for each question fire thinking True/False x rounds."""
    print(f"\n### {Path(image_path).name}", flush=True)
    print("OCR layout_parsing...", flush=True)
    t0 = time.perf_counter()
    ocr_result = call_layout_parsing(image_path)
    print(f"  OCR done in {time.perf_counter()-t0:.1f}s", flush=True)

    W, H, elems, margins, available, questions, phantom_notes = _build_questions(
        ocr_result, targets=None)
    print(f"  page {W}x{H}, questions: {available}", flush=True)
    for n in phantom_notes:
        print(f"  phantom: {n}", flush=True)

    rows: list[dict] = []
    # Build expected-text once per question (cheaper than redoing per call).
    for q in questions:
        if not q.groups:
            continue
        expected = "\n".join(f"- {e.content.strip()[:120]}"
                             for g in q.groups for e in g if e.content.strip())
        for r in range(rounds):
            # Fire both modes in parallel so wall time isn't 2x serial.
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_t = pool.submit(_verify_once, image_path, q, expected, W, H, thinking=True)
                f_f = pool.submit(_verify_once, image_path, q, expected, W, H, thinking=False)
                rt = f_t.result()
                rf = f_f.result()
            row = {
                "image": Path(image_path).name,
                "q": q.q,
                "round": r,
                "dt_true": rt["dt"], "dt_false": rf["dt"],
                "ok_true": rt["ok"], "ok_false": rf["ok"],
                "complete_true": rt.get("complete"),
                "complete_false": rf.get("complete"),
                "err_true": rt["error"][:80], "err_false": rf["error"][:80],
                "notes_true": rt.get("notes", ""),
                "notes_false": rf.get("notes", ""),
            }
            rows.append(row)
            agree = row["complete_true"] == row["complete_false"]
            tag = "AGREE" if agree else "DIFFER"
            print(f"  Q{q.q} r{r}  {tag:<6}  "
                  f"true={row['dt_true']:5.1f}s complete={row['complete_true']}  |  "
                  f"false={row['dt_false']:5.1f}s complete={row['complete_false']}",
                  flush=True)
    return rows


def summarize(rows: list[dict]) -> None:
    print("\n========== LATENCY ==========")
    print(f"{'image':<40} {'q':>3} {'true_avg':>9} {'false_avg':>10} {'delta':>7}")
    by_iq: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        by_iq.setdefault((r["image"], r["q"]), []).append(r)
    all_t, all_f = [], []
    for (img, q), rs in sorted(by_iq.items()):
        ts = [x["dt_true"] for x in rs if x["ok_true"]]
        fs = [x["dt_false"] for x in rs if x["ok_false"]]
        ta = statistics.mean(ts) if ts else float("nan")
        fa = statistics.mean(fs) if fs else float("nan")
        all_t.extend(ts)
        all_f.extend(fs)
        print(f"{img[:40]:<40} {q:>3} {ta:>8.1f}s {fa:>9.1f}s {ta-fa:>+6.1f}s")
    if all_t and all_f:
        ta, fa = statistics.mean(all_t), statistics.mean(all_f)
        print(f"{'OVERALL':<40} {'':>3} {ta:>8.1f}s {fa:>9.1f}s {ta-fa:>+6.1f}s")
        print(f"  thinking adds ~{(ta-fa):.1f}s per question on average "
              f"({(ta-fa)/ta*100:.0f}% of verify latency)")

    print("\n========== VERDICT DISAGREEMENTS ==========")
    differs = [r for r in rows if r["ok_true"] and r["ok_false"]
               and r["complete_true"] != r["complete_false"]]
    if not differs:
        print("  (none — all pairs agreed)")
    for r in differs:
        print(f"  {r['image']} Q{r['q']} r{r['round']}: "
              f"true={r['complete_true']} ({r['notes_true']})  "
              f"false={r['complete_false']} ({r['notes_false']})")

    print("\n========== ERROR RATE ==========")
    n_t_fail = sum(1 for r in rows if not r["ok_true"])
    n_f_fail = sum(1 for r in rows if not r["ok_false"])
    print(f"  thinking=True : {n_t_fail:>3} / {len(rows)} failed")
    print(f"  thinking=False: {n_f_fail:>3} / {len(rows)} failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", action="append", required=True,
                    help="sample image (repeatable)")
    ap.add_argument("--rounds", type=int, default=1,
                    help="repeat N times per question to reduce noise")
    ap.add_argument("--json", help="dump raw rows to this path")
    args = ap.parse_args()

    all_rows: list[dict] = []
    for img in args.image:
        all_rows.extend(run_image(img, args.rounds))

    summarize(all_rows)
    if args.json:
        Path(args.json).write_text(json.dumps(all_rows, ensure_ascii=False, indent=2))
        print(f"\nraw rows -> {args.json}")


if __name__ == "__main__":
    main()
