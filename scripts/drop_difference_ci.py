"""Bootstrap CI for the difference between two models' accuracy drops.

    drop(model) = TSR(in-distribution) - TSR(held-out)
    statistic   = drop(A) - drop(B)          (default A = DCSLM, B = fine-tuned Qwen2.5-0.5B)

Computed from the committed per-task records (`runs[*].success`) in the four
run files under results/. Stdlib only, deterministic given --seed.

Resampling unit: the TASK. The in-distribution split (n=64) and the held-out
split (n=55) are different task sets, so each split is always resampled on its
own (with replacement, same size as the split). Two schemes differ in whether
the two models share the resampled tasks:

  paired  (default, the reported CI)
      Within each split, ONE set of resampled task indices is drawn and applied
      to BOTH models. This keeps the pairing (both models were scored on the
      same tasks), which is the design of the experiment and the same pairing
      the McNemar tests use.
  unpaired
      Each of the four (model, split) outcome vectors is resampled
      independently. This ignores the pairing and is therefore wider; it is
      reported only for comparison.

Percentile 95% interval over --iters resamples (default 10,000, seed 0), using
the same percentile indexing as bench/stats.py.

    python scripts/drop_difference_ci.py            # both schemes, human-readable
    python scripts/drop_difference_ci.py --json     # machine-readable
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]

DEFAULT_RUNS = {
    "a_in": "results/dcslm__out__ckpt.pt/scratch_scratch/run.json",
    "a_ood": "results/dcslm__out__ckpt.pt/scratch_ood/run.json",
    "b_in": "results/finetune__merged__qwen0.5b-ft/hf_ft/run.json",
    "b_ood": "results/finetune__merged__qwen0.5b-ft/hf_ood/run.json",
}


def load_outcomes(path: Path) -> Dict[str, int]:
    """task_id -> 1/0 success, from a run.json's per-task records."""
    d = json.loads(path.read_text(encoding="utf-8"))
    return {r["task_id"]: 1 if r["success"] else 0 for r in d["runs"]}


def align(a: Dict[str, int], b: Dict[str, int]) -> Tuple[List[int], List[int]]:
    """Align two models' outcomes on the same task ids (sorted). Ids must match."""
    if set(a) != set(b):
        raise ValueError(f"task ids differ between runs: {sorted(set(a) ^ set(b))[:5]} ...")
    ids = sorted(a)
    return [a[i] for i in ids], [b[i] for i in ids]


def _mean(v: Sequence[int], idx: Sequence[int]) -> float:
    return sum(v[i] for i in idx) / len(idx)


def drop_difference_ci(a_in: Sequence[int], a_ood: Sequence[int],
                       b_in: Sequence[int], b_ood: Sequence[int],
                       scheme: str = "paired", iters: int = 10000, seed: int = 0,
                       alpha: float = 0.05) -> Tuple[float, float, float]:
    """Return (observed, lo, hi) for drop(A) - drop(B), as fractions.

    a_in/b_in must be aligned on the same in-distribution tasks, a_ood/b_ood on
    the same held-out tasks (required for the paired scheme)."""
    if scheme not in ("paired", "unpaired"):
        raise ValueError("scheme must be 'paired' or 'unpaired'")
    if len(a_in) != len(b_in) or len(a_ood) != len(b_ood):
        raise ValueError("models must be scored on the same tasks within each split")
    ni, no = len(a_in), len(a_ood)
    full_i, full_o = range(ni), range(no)
    obs = (_mean(a_in, full_i) - _mean(a_ood, full_o)) - (_mean(b_in, full_i) - _mean(b_ood, full_o))
    rng = random.Random(seed)
    diffs = []
    for _ in range(iters):
        if scheme == "paired":
            ii = [rng.randrange(ni) for _ in range(ni)]
            oo = [rng.randrange(no) for _ in range(no)]
            da = _mean(a_in, ii) - _mean(a_ood, oo)
            db = _mean(b_in, ii) - _mean(b_ood, oo)
        else:
            da = (_mean(a_in, [rng.randrange(ni) for _ in range(ni)])
                  - _mean(a_ood, [rng.randrange(no) for _ in range(no)]))
            db = (_mean(b_in, [rng.randrange(ni) for _ in range(ni)])
                  - _mean(b_ood, [rng.randrange(no) for _ in range(no)]))
        diffs.append(da - db)
    diffs.sort()
    lo = diffs[int((alpha / 2) * iters)]
    hi = diffs[int((1 - alpha / 2) * iters) - 1]
    return obs, lo, hi


def compute(runs: Dict[str, str] = None, iters: int = 10000, seed: int = 0) -> Dict:
    runs = runs or DEFAULT_RUNS
    o = {k: load_outcomes(REPO / v) for k, v in runs.items()}
    a_in, b_in = align(o["a_in"], o["b_in"])
    a_ood, b_ood = align(o["a_ood"], o["b_ood"])
    out = {
        "runs": runs,
        "n_in": len(a_in), "n_ood": len(a_ood),
        "tsr": {"a_in": sum(a_in) / len(a_in), "a_ood": sum(a_ood) / len(a_ood),
                "b_in": sum(b_in) / len(b_in), "b_ood": sum(b_ood) / len(b_ood)},
        "iters": iters, "seed": seed, "alpha": 0.05, "unit": "task",
    }
    for scheme in ("paired", "unpaired"):
        obs, lo, hi = drop_difference_ci(a_in, a_ood, b_in, b_ood, scheme, iters, seed)
        out[scheme] = {"diff_pts": 100 * obs, "ci95_pts": [100 * lo, 100 * hi]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    r = compute(iters=args.iters, seed=args.seed)
    if args.json:
        print(json.dumps(r, indent=1))
        return 0
    t = r["tsr"]
    print(f"A = DCSLM:   in {100*t['a_in']:.1f}%  held-out {100*t['a_ood']:.1f}%  "
          f"drop {100*(t['a_in']-t['a_ood']):.1f} pts")
    print(f"B = Qwen-ft: in {100*t['b_in']:.1f}%  held-out {100*t['b_ood']:.1f}%  "
          f"drop {100*(t['b_in']-t['b_ood']):.1f} pts")
    print(f"drop(A) - drop(B) = {r['paired']['diff_pts']:+.1f} pts "
          f"(n_in={r['n_in']}, n_ood={r['n_ood']}, {r['iters']} resamples, seed {r['seed']})")
    for scheme in ("paired", "unpaired"):
        lo, hi = r[scheme]["ci95_pts"]
        print(f"  {scheme:8s} bootstrap 95% CI: [{lo:+.1f}, {hi:+.1f}] pts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
