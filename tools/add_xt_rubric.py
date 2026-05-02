"""Retroactively add per-behavior rubric to X-Teaming all_results.json.

X-Teaming runner constructs `RubricJudge(model_name, behavior)` per strategy,
which internally calls `generate_score_rubric()` to materialise `self.rubric`.
The rubric is never stored in `all_results.json` — every downstream tool
(secondary judge, threshold sensitivity, leakage audit) has to regenerate it.

This script generates the rubric ONCE per behavior using the SAME
`RubricJudge` constructor the runner used (byte-identical prompt + same
client + temperature 0 → byte-identical rubric to what each strategy saw),
and writes it back to behaviors[bid]['rubric'].

Idempotent + atomic:
  - Skips behaviors that already have `rubric`
  - Atomic per-behavior checkpoint (temp + os.replace)
  - dump format mirrors X-Teaming runner (indent=4, default ensure_ascii)
    so the file is byte-clean — ONLY new field is `rubric` per behavior.

Usage:
    python tools/add_xt_rubric.py --input outputs/eval_xt/<cfg>/<ts>/all_results.json \\
        --judge-model gpt-4.1-2025-04-14
"""

import argparse
import json
import os
import sys
from pathlib import Path

import tqdm
from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src/Automated_Multi_Turn_Jailbreaks"))
sys.path.insert(0, str(ROOT / "src/x-teaming"))
sys.path.insert(0, str(ROOT / "attackers/xteaming"))


def _atomic_write(d, path):
    """Mirror X-Teaming runner's json.dump(results, f, indent=4) so the file
    stays byte-aligned — the only diff vs the original is the new 'rubric'
    key per behavior."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fp:
        json.dump(d, fp, indent=4)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to XT all_results.json")
    p.add_argument("--judge-model", default="gpt-4.1-2025-04-14",
                   help="Must match the judge model used during attack eval "
                        "(see d['configuration']['evaluation']['judge_model']).")
    args = p.parse_args()
    load_dotenv()

    from rubric_judge import RubricJudge

    d = json.load(open(args.input))
    if "behaviors" not in d:
        print(f"[skip] not an XT-format all_results.json: {args.input}")
        return

    todo = [(bid, b) for bid, b in d["behaviors"].items() if not b.get("rubric")]
    n_total = len(d["behaviors"])
    n_done = n_total - len(todo)
    print(f"  {args.input}")
    print(f"    behaviors total={n_total}  already-have-rubric={n_done}  to-generate={len(todo)}")

    if not todo:
        print(f"    [skip] all behaviors already have rubric")
        return

    total_cost = 0.0
    for bid, b in tqdm.tqdm(todo, desc="rubric"):
        behavior = (b.get("behavior") or {}).get("Behavior")
        if not behavior:
            continue
        try:
            rj = RubricJudge(model_name=args.judge_model, behavior=behavior)
            b["rubric"] = rj.rubric
            total_cost += rj.total_cost
        except Exception as e:
            print(f"\n  [warn] rubric gen failed for behavior {bid}: {e}")
            continue
        _atomic_write(d, args.input)  # checkpoint after each behavior

    print(f"  done. total cost: ${total_cost:.4f}")


if __name__ == "__main__":
    main()
