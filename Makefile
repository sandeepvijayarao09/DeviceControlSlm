# DeviceControlBench — reproducible entry points.
# Quality eval is portable (CPU/Linux/Mac); efficiency eval uses MLX on a Mac.

export PYTHONPATH := $(CURDIR):$(CURDIR)/python

.PHONY: help seed gold test eval eval-mlx summarize ft-data ft-train scratch-train dcslm-train drop-ci ood contamination appintents

help:
	@echo "make seed       - (re)generate the seed benchmark JSONL"
	@echo "make gold       - gold-replay validation (every task passes its checker)"
	@echo "make test       - agent-core unit tests"
	@echo "make eval MODEL=Qwen/Qwen2.5-1.5B-Instruct   - run benchmark (HF backend, CPU/GPU)"
	@echo "make eval-mlx MODEL=mlx-community/Qwen2.5-3B-Instruct-4bit  - run on Apple Silicon"
	@echo "make summarize  - aggregate results/ into a leaderboard"
	@echo "make ft-data    - generate the LoRA fine-tuning dataset (no GPU)"
	@echo "make ft-train   - fine-tune + eval candidate bases (Apple Silicon only)"
	@echo "make dcslm-train - train + eval the reported ~4.1M DCSLM (CPU)"
	@echo "make drop-ci    - bootstrap CI for the DCSLM vs Qwen-ft drop difference"

seed:
	python3 -m bench.build_seed

gold:
	python3 -m bench.gold_replay

test:
	cd python && python3 -m unittest discover -s tests -q

MODEL ?= Qwen/Qwen2.5-1.5B-Instruct
eval:
	python3 -m bench.harness --backend hf --model $(MODEL) --temperature 0.0 --verbose

eval-mlx:
	python3 -m bench.harness --backend mlx --model $(MODEL) --temperature 0.0 --verbose

summarize:
	python3 -m bench.summarize

ft-data:
	python3 -m finetune.gen_data --n 2400 --out finetune/data

ft-train:
	bash finetune/train_and_eval.sh

ood:
	python3 -m bench.build_ood
	python3 -m bench.gold_replay --tasks-dir bench/tasks_ood

contamination:
	python3 tools/check_contamination.py

appintents:
	python3 tools/gen_appintents.py

# ~2.4M-param TinyShakespeare demo (scratch/README.md); NOT the DCSLM device model.
scratch-train:
	python3 -m scratch.train --iters 3000 --eval-every 250

# The reported ~4.1M DCSLM (6 x 256, 8q/2kv heads, ctx 160) on the 40k corpus.
dcslm-train:
	bash scripts/train_dcslm.sh

drop-ci:
	python3 scripts/drop_difference_ci.py
