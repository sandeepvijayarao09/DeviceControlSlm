"""Multi-seed DCSLM results: record one seed, or aggregate all recorded seeds.

Retrained checkpoints are not committed; each seed is kept as one small JSON in
results/dcslm_seeds/ (per-task 0/1 outcomes + summary), so the aggregate is
auditable without the weights. Files there are not named run.json, so
bench.summarize leaves them off the leaderboard.

Record a seed from the two harness runs of its checkpoint:

    python scripts/dcslm_seeds.py record --seed 1 --ckpt dcslm/out_seed1/ckpt.pt \
        --in-run results/dcslm__out_seed1__ckpt.pt/scratch_scratch/run.json \
        --ood-run results/dcslm__out_seed1__ckpt.pt/scratch_ood/run.json

Aggregate (mean, sample SD, min-max of TSR on each split and of the drop):

    python scripts/dcslm_seeds.py aggregate [--json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEEDS_DIR = REPO / "results" / "dcslm_seeds"
REPORTED = {  # the committed single run (results/dcslm__out__ckpt.pt), for reference
    "in": "results/dcslm__out__ckpt.pt/scratch_scratch/run.json",
    "ood": "results/dcslm__out__ckpt.pt/scratch_ood/run.json",
}


def _split(run_path: Path) -> dict:
    d = json.loads(run_path.read_text(encoding="utf-8"))
    per_task = {r["task_id"]: 1 if r["success"] else 0 for r in d["runs"]}
    return {
        "n": len(per_task), "k": sum(per_task.values()),
        "TSR": sum(per_task.values()) / len(per_task),
        "UER": d["metrics"]["safety"]["UER"],
        "TSR_by_category": d["metrics"]["TSR_by_category"],
        "dataset_hash": d["manifest"]["dataset_hash"],
        "max_steps": d["manifest"]["max_steps"],
        "temperature": d["manifest"]["temperature"],
        "per_task": dict(sorted(per_task.items())),
    }


def record(args) -> int:
    ckpt = Path(args.ckpt)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    out = {
        "seed": args.seed,
        "ckpt_sha256": sha,
        "train_command": ("python -m scratch.train --data dcslm/data/corpus.txt --iters 5000 "
                          "--n-layer 6 --n-head 8 --n-kv-head 2 --n-embd 256 --block-size 160 "
                          f"--seed {args.seed}"),
        "corpus": "python -m dcslm.gen_corpus --n 40000 --seed 0",
        "in": _split(Path(args.in_run)),
        "ood": _split(Path(args.ood_run)),
        "note": args.note,
    }
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    dst = SEEDS_DIR / f"seed{args.seed}.json"
    dst.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {dst.relative_to(REPO)}  in {out['in']['k']}/{out['in']['n']}  "
          f"ood {out['ood']['k']}/{out['ood']['n']}  sha256 {sha[:12]}")
    return 0


def _stats(xs):
    return {"mean": statistics.mean(xs), "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0,
            "min": min(xs), "max": max(xs), "values": xs}


def aggregate(args) -> int:
    files = sorted(SEEDS_DIR.glob("seed*.json"))
    if not files:
        print("no seeds recorded in results/dcslm_seeds/")
        return 1
    seeds = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    tin = [100 * s["in"]["TSR"] for s in seeds]
    tood = [100 * s["ood"]["TSR"] for s in seeds]
    drop = [a - b for a, b in zip(tin, tood)]
    rep = {k: _split(REPO / v) for k, v in REPORTED.items()}
    out = {
        "n_seeds": len(seeds), "seeds": [s["seed"] for s in seeds],
        "in_TSR_pts": _stats(tin), "ood_TSR_pts": _stats(tood), "drop_pts": _stats(drop),
        "max_UER": max(max(s["in"]["UER"], s["ood"]["UER"]) for s in seeds),
        "reported_run": {"in_TSR_pts": 100 * rep["in"]["TSR"], "ood_TSR_pts": 100 * rep["ood"]["TSR"]},
    }
    if args.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"{'seed':>4}  {'in-dist':>12}  {'held-out':>12}  {'drop':>6}")
    for s, a, b in zip(seeds, tin, tood):
        print(f"{s['seed']:>4}  {s['in']['k']:>3}/{s['in']['n']} {a:5.1f}%  "
              f"{s['ood']['k']:>3}/{s['ood']['n']} {b:5.1f}%  {a - b:5.1f}")
    for name, key in (("in-dist", "in_TSR_pts"), ("held-out", "ood_TSR_pts"), ("drop", "drop_pts")):
        st = out[key]
        print(f"{name:>9}: mean {st['mean']:.1f}  sd {st['sd']:.1f}  range [{st['min']:.1f}, {st['max']:.1f}]"
              f"  (n={len(seeds)} seeds)")
    r = out["reported_run"]
    print(f"reported (committed) run: in {r['in_TSR_pts']:.1f}%  held-out {r['ood_TSR_pts']:.1f}%")
    print(f"max UER over seeds: {out['max_UER']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--ckpt", required=True)
    r.add_argument("--in-run", required=True)
    r.add_argument("--ood-run", required=True)
    r.add_argument("--note", default="")
    a = sub.add_parser("aggregate")
    a.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    return record(args) if args.cmd == "record" else aggregate(args)


if __name__ == "__main__":
    raise SystemExit(main())
