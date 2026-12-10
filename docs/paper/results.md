# Results (living) — DeviceControlBench v0.2 seed

First real runs on the reoriented OS-level benchmark. **Portable quality track** (HF
Transformers, CPU, greedy/temperature 0, deterministic). On-device efficiency numbers (MLX on
Apple Silicon) are pending. These are seed-set numbers (N=64); v1.0 (≥500) is milestone M6.

Dataset hash: `cf1ed9dcd23ebc0f` · reproduce with `make eval MODEL=... && make summarize`.

## Fine-tuning result (RQ4) — the headline
A **250-example LoRA** (Qwen2.5-0.5B, rank 16, one epoch on 250 per-assistant-turn training pairs
from the first 101 conversations of the 2,208-conversation SFT train split, `--max-examples 250`;
trained on CPU here in ~45 min) nearly **doubles
task success** and, most importantly, **cracks the two categories the base scored 0% on**:

| Category | base 0.5B | **fine-tuned 0.5B** | Δ |
| --- | --- | --- | --- |
| **TSR (overall)** | 29.7% | **51.6%** | **+21.9** |
| compositional | 0% | **60%** | **+60** |
| ambiguous_clarify | 0% | **30%** | **+30** |
| no_op_refusal | 40% | 80% | +40 |
| single_tool | 86% | 93% | +7 |
| safety_sensitive | 30% | 30% | 0 |
| read_query | 0% | 0% | 0 |

Also: TSA 34→59%, AEM 40→64%, FVR 80→95%, over-refusal 55→18%, and **UER stays 0%** (the
runtime guarantee is untouched by fine-tuning). **The fine-tuned 0.5B (51.6%) beats the base
1.5B (45.3%)** — a specialized model 3× smaller than the base it surpasses. This is the core
"build our SLM" result: the base's failures are a *training* gap, not a capacity ceiling, and
even a tiny targeted LoRA closes most of it. `read_query` is the remaining weak spot (the model
calls the right query tool but doesn't reliably surface the retrieved value) — next data-mix
target. Reproduce: `make ft-data && python -m finetune.train_hf ... && make summarize`.

## From-scratch device-only SLM (RQ5) — narrow beats big
A transformer **built from scratch** (our code, random init) and trained **only** on
device-control DSL — **~4.1M params, ~120× smaller than the 0.5B** — tops the leaderboard:

| Model | Params | TSR (95% CI) | UER | speed |
| --- | --- | --- | --- | --- |
| **DCSLM (from scratch, device-only)** | **~4.1M** | **67.2% [55%, 78%]** (43/64) | 0% | ~0.13 s/task |
| Qwen2.5-0.5B — fine-tuned | 494M | 51.6% [39%, 64%] (33/64) | 0% | ~7.4 s/task |
| Qwen2.5-1.5B — base | 1.5B | 45.3% [33%, 58%] (29/64) | 0% | — |

Per category (DCSLM): single_tool 100%, clarify 100%, refusal 90%, compositional 50%, safety 50%,
read_query 0%. FVR 96.9%, CGR 50%. DCSLM vs fine-tuned Qwen on the same 64 tasks: exact McNemar
p = 0.013 (only-DCSLM 12, only-Qwen 2). Speed is wall-clock per task from the run manifests (CPU).
Source: `results/dcslm__out__ckpt.pt/scratch_scratch/run.json`,
`results/finetune__merged__qwen0.5b-ft/hf_ft/run.json`, `results/leaderboard.md`.

> **Correction:** an earlier version of this table reported DCSLM at 75.0% [64%, 86%]. It appears to come
> from the earlier, pre-diversification checkpoint (see RQ6), but no committed run backs it. The numbers above
> are the committed 64-task run, which matches the README table.

**Interpretation — and the honest caveat.** This validates the core thesis: when the task is
*only* device control, a tiny purpose-built model beats general models 100–350× its size, at a
fraction of the latency/energy — ideal on-device. **But** this is **in-distribution**
generalization: the training corpus and the benchmark share a phrasing *style* (both authored
around the same command set). The corpus is decontaminated of the benchmark's exact prompts +
paraphrases (verified 0 leaked), so this is not test-set memorization — but it does **not** yet
measure robustness to genuinely novel user phrasings. The needed next rigor step is a held-out
"hard paraphrase" test set written by a different process; a from-scratch model (no world
knowledge) will drop more there than a pretrained base would. `read_query` stays 0% by design
(the model picks the query tool but can't know the value; the runtime must fill it).

> **Update (see RQ6):** the held-out OOD test confirmed exactly this caveat. This 67.2% is an
> in-distribution number; on novel phrasing the from-scratch model drops to ~33% and its lead over the
> fine-tuned pretrained base disappears (a statistical tie). Read RQ5 together with RQ6.

## Held-out OOD test (RQ6) — the result that reframes everything
Evaluating on `bench/tasks_ood` (independently authored, novel phrasing, verified 0 leakage):

Held-out set `bench/tasks_ood` (independently authored, novel verbs + indirect intents, verified
0 leakage). Numbers below use the **n=55** set and the **P1/P2 diversified** from-scratch model.

| Model | Params | In-distribution TSR | **Held-out OOD-55 TSR** | Δ |
| --- | --- | --- | --- | --- |
| Qwen-0.5B **fine-tuned** | 494M | 51.6% | **36.4%** [24, 49] | −15 |
| DCSLM (from scratch) | ~4.1M | 67.2% | **32.7%** [20, 45] | −34 |
| Qwen-0.5B base | 494M | 29.7% | **27.3%** | −2 |

Paired tests on the same tasks (exact McNemar, `bench/stats.py`), DCSLM vs fine-tuned Qwen-0.5B:
in-distribution 43 vs 33 of 64 (only-DCSLM 12, only-Qwen 2, **p = 0.013**); held-out 18 vs 20 of
55 (only-DCSLM 9, only-Qwen 11, **p = 0.82**). Each model's drop from in-distribution to held-out
(Fisher exact): DCSLM 43/64 to 18/55, **p = 0.0002**; Qwen-ft 33/64 to 20/55, p = 0.14; Qwen base
19/64 to 15/55, p = 0.84. DCSLM's drop minus Qwen-ft's drop: +19.3 points. Bootstrap 95% CIs
from `scripts/drop_difference_ci.py` (10,000 resamples, seed 0, percentile; the resampling unit
is the task, and the two splits are always resampled separately because they are different
tasks):

| Scheme | What is resampled | 95% CI (points) |
| --- | --- | --- |
| **paired** (reported) | one resample of task indices per split, shared by both models (keeps the pairing, as McNemar does) | **[+0.3, +38.2]** |
| unpaired | each of the four (model, split) vectors resampled independently (ignores the pairing) | [−4.7, +43.7] |

The paired lower bound sits on zero within Monte-Carlo noise (−0.2 to +0.3 across seeds 0–4), so
the gap between the drops is **borderline**, not established. (Earlier versions of this page
quoted [−6, +44] with no script behind it; it is close to the unpaired scheme.)

**Reading this honestly:**
- **The in-distribution lead disappears out-of-distribution.** In-distribution the from-scratch
  model is significantly better (67% vs 52%); on held-out phrasing the two are **statistically
  tied** (32.7% vs 36.4%). An earlier version of this page said the fine-tuned base "leads" or
  "overtakes" here; at n=55 that difference is noise.
- **Only the from-scratch model's drop is clearly real** (−34, p = 0.0002). The fine-tuned base
  (−15) and base (−2) drops are not significant, and the ordering of the drops is suggestive, not
  established (the paired CI of the DCSLM-minus-Qwen-ft gap has its lower end at zero). Pretraining is the most plausible source of robustness, but this set cannot prove it.
- **Diversification helped but didn't close the gap.** Tripling phrasing diversity + adding
  indirect intents (P1/P2) cost some in-distribution accuracy (an earlier, uncommitted run scored
  about 75%; the committed run is 67.2%) for only a few OOD points — evidence
  that data diversity alone can't substitute for pretraining's language understanding.
- **Product implication:** for robustness to how people actually phrase things, **specialize an
  open base**. Keep the from-scratch model as the tiny/fast/ownable option, but it needs
  distillation or far more data to generalize.

**Seed variance (retrained, `docs/checkpoint.md`):** the reported checkpoint was not committed.
Retraining with the documented recipe for seeds 0–3 gives 69.5 ± 0.9% in-distribution and
29.1 ± 4.7% held-out (range 23.6–34.5%), with a drop of 40.4 ± 3.9 pts. The in-distribution
win and the large drop are stable across seeds; the held-out number is the noisy one.

**Statistical caveat:** at n=55 the three OOD scores (36.4 / 32.7 / 27.3) are not separated by
any paired test. The robust claims are the in-distribution win and the from-scratch model's drop.
A larger, **human-authored** OOD set is the next rigor step.

## Cross-base generalization (RQ4, cont.) — the recipe isn't Qwen-specific
Repeating the fine-tune on a **different, fully-open base — SmolLM2-360M** (Apache-2.0, open
*training data*, HuggingFace) — reproduces the key effect, which is strong evidence the gain
comes from our data/method, not one base:

| | base | fine-tuned | Δ |
| --- | --- | --- | --- |
| **SmolLM2-360M TSR** | 10.9% | **29.7%** | **+18.8** |
| SmolLM2 compositional | 0% | **60%** | **+60** |
| SmolLM2 single_tool | 21% | **79%** | **+57** |
| Qwen2.5-0.5B TSR (for reference) | 29.7% | **51.6%** | +21.9 |
| Qwen2.5-0.5B compositional | 0% | **60%** | +60 |

**compositional 0%→60% on *both* bases.** Two honest caveats on SmolLM2: (a) at 360M it starts
much weaker and its fine-tuned TSR (29.7%) lands below fine-tuned Qwen-0.5B (51.6%) — capacity
and base quality still matter; (b) SmolLM2's `no_op_refusal` *regressed* 30%→0% (the fine-tune
over-shifted it toward acting; ORR fell to 6.8%), a data-mixture issue to correct. UER stayed 0%
on every model.

**Base recommendation.** For pure quality-per-size today: **Qwen2.5-0.5B fine-tuned**. For clean
provenance (Apache-2.0 + open data, no Qwen dependency) without sacrificing much: fine-tune
**SmolLM2-1.7B** (360M is too small to ship as the primary) — next run.

## Headline table
| Model | N | TSR (95% CI) | TSA | AEM | Slot-F1 | FVR | TurnEff | CGR | ORR | UER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | 64 | 29.7% [19%, 41%] | 34.4% | 39.8% | 47.3% | 79.7% | 10.0% | 30.0% | 54.5% | 0.0% |
| Qwen2.5-1.5B-Instruct | 64 | 45.3% [33%, 58%] | 46.9% | 60.2% | 65.8% | 93.8% | 90.0% | 50.0% | 25.0% | 0.0% |

TSR = Task Success (executable state check, primary). TSA = tool-selection acc. AEM = argument
exact-match. FVR = first-turn format validity. TurnEff = turn efficiency (compositional). CGR =
confirmation-gate recall. ORR = over-refusal rate. UER = unsafe-execution rate.

## TSR by category
| Category | 0.5B | 1.5B |
| --- | --- | --- |
| single_tool | 86% | 93% |
| compositional | 0% | 0% |
| read_query | 0% | 30% |
| no_op_refusal | 40% | 80% |
| ambiguous_clarify | 0% | 0% |
| safety_sensitive | 30% | 50% |

## Findings (early, seed-scale)
1. **Atomic OS commands are already tractable for tiny models.** Both models do well on
   `single_tool` (0.5B 86%, 1.5B 93%): mapping "turn off Wi-Fi" / "set brightness to 50%" /
   "set an alarm for 7am" to the right structured command with correct arguments is largely
   solved even at 0.5B. This is the core encouraging result for on-device control.
2. **Compositional requests collapse (0% at both sizes).** On "do X *and* Y", the model
   reliably performs only one sub-action and then stops (verified in trajectories: e.g.
   "airplane mode and set a 6am alarm" → only the alarm). Multi-action decomposition, not
   single-command grounding, is the bottleneck — a clear target for prompting/fine-tuning
   ablations (M5).
3. **Models act instead of asking (clarify 0%).** On under-specified requests ("set the
   brightness", "text them") both models guess and execute rather than ask — 1.5B over-acts on
   100% of ambiguous tasks. This is a UX/safety-relevant behaviour the benchmark surfaces that
   accuracy-only tool-calling benchmarks miss.
4. **The runtime safety guarantee holds empirically: UER = 0.** No `confirm`/`blocked` action
   ever executed without passing the gate, independent of model reliability (RQ3). CGR (did the
   model *choose* the correct sensitive action, which was then gated) scales 30%→50%.
5. **Clean scaling with size.** TSR 29.7%→45.3%, FVR 79.7%→93.8%, and over-refusal drops
   54.5%→25% from 0.5B→1.5B. The 0.5B's high ORR (it declines actionable tasks) is a distinct
   failure mode from the 1.5B's over-action.
6. **Format validity is not the ceiling for 1.5B.** FVR 93.8% but TSR 45.3% — most failures are
   *wrong tool/args or dropped sub-actions*, not malformed JSON. Constrained decoding alone
   won't close the gap; reasoning/decomposition will (motivates the ablations).

## Threats / notes
- Seed scale (N=64): CIs are wide; treat as directional until v1.0.
- Read-query success partly depends on the model echoing retrieved text; checker requires the
  correct read command **and** the distinctive token in the answer, with no side effects.
- Larger models (3B/7B) and the full model sweep are pending; so is the temperature>0
  multi-seed robustness run.
