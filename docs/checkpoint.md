# DCSLM checkpoints

## The checkpoint behind the reported numbers
The checkpoint behind the reported numbers (67.2% in-distribution / 32.7% held-out,
`results/dcslm__out__ckpt.pt/`) was **never committed**. `dcslm/out/` is git-ignored, and the
checkpoint is not in any commit, branch or tag of this repository or in the v1.0.0 release
assets. It cannot be recovered. The per-task records of its two runs are still committed.

## Retrained checkpoint (seed 0)
Retrained on 2026-12-10 with the documented recipe (`scripts/train_dcslm.sh`: corpus
`--n 40000 --seed 0`; `--iters 5000 --n-layer 6 --n-head 8 --n-kv-head 2 --n-embd 256
--block-size 160 --seed 0`). The run used PyTorch 2.15.0 on CPU (Apple M5 Pro, macOS, 4
threads). It was evaluated with the repo harness at temperature 0 and `--max-steps 6`, the
same settings as the committed manifests.

| | file | size | SHA-256 |
| --- | --- | --- | --- |
| seed 0 | `dcslm-4.1m-seed0.pt` (`ckpt.pt`) | 16,625,109 bytes | `15424cc6e5281381ff861a02b5a6b80a5294083362c0ab8d28b5dbaf8ba8b7cf` |
| seed 1 | `ckpt.pt` | | `7f9124980805bbf2ced3334886e9b59b8178ffbcb6165dbe29a165eec4ada9f7` |
| seed 2 | `ckpt.pt` | | `8857461e09609749bfe70f102b14bdf83dc8a62a065c38ee7f16ca689bd3de3f` |
| seed 3 | `ckpt.pt` | | `77b80a57e89cb386b24cf2fd082e37581f6a7d62f49ad271ec25c31d021dfc07` |

Results of the retrained checkpoints. Per-task outcomes are in `results/dcslm_seeds/seed*.json`;
aggregate them with `python scripts/dcslm_seeds.py aggregate`.

| Run | In-distribution (n=64) | Held-out (n=55) | Drop (pts) |
| --- | --- | --- | --- |
| reported run (original, uncommitted ckpt) | 43/64 = 67.2% | 18/55 = 32.7% | 34.5 |
| retrain seed 0 | 45/64 = 70.3% | 19/55 = 34.5% | 35.8 |
| retrain seed 1 | 45/64 = 70.3% | 17/55 = 30.9% | 39.4 |
| retrain seed 2 | 44/64 = 68.8% | 13/55 = 23.6% | 45.1 |
| retrain seed 3 | 44/64 = 68.8% | 15/55 = 27.3% | 41.5 |
| **retrain seeds 0–3, mean ± SD** | **69.5 ± 0.9** | **29.1 ± 4.7** | **40.4 ± 3.9** |

UER is 0% in all runs.

**Does it reproduce?** The reproduction is close but not bit-exact. The seed-0 retrain scores
2 more in-distribution tasks and 1 more held-out task than the reported run. On a per-task
basis it agrees with the reported run on 56/64 and 40/55 tasks. Training is deterministic on a
given machine (a repeat seed-0 run matched loss for loss). The leftover differences come from
the platform and PyTorch version (the original ran on Linux x86 with an unrecorded torch
version). The qualitative findings hold across all four seeds:
- the in-distribution score is stable (68.8–70.3%, at or above the reported 67.2%);
- the held-out score varies much more (23.6–34.5%);
- the drop is always large (36–45 pts).

The reported 32.7% held-out score sits in the upper half of the seed range.

## Attaching a checkpoint to a GitHub Release
Weights stay out of git. To publish one:

```bash
bash scripts/attach_checkpoint_release.sh /path/to/ckpt.pt <tag>          # dry run, checks SHA-256
bash scripts/attach_checkpoint_release.sh /path/to/ckpt.pt <tag> --yes    # upload (needs gh auth)
```
The script uploads `dcslm-4.1m-<tag>.pt` and a `.sha256` file. If the release does not exist,
it creates it as a draft. To check a downloaded file, run `shasum -a 256 dcslm-4.1m-<tag>.pt`
and compare the result with the table above. Load it with
`python -m bench.harness --backend scratch --model <path>.pt --max-steps 6 --tag scratch`.
