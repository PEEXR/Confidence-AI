# prod500-recap

Branch `prod500-recap` = `prod500` (e607761, the paper's reproducible record, untouched) plus a larger
answer cap, for a rerun of the two smallest models.

## Why
At the original CoT caps (C1 256, C2 320, C3 448 new tokens) Qwen2.5-0.5B-Instruct and 1.5B-Instruct were
truncated mid-reasoning on 20-57% of CoT rows. The 3B and 7B models never reached the cap, so only the two
small instruct models are rerun, on the CoT tiers C1-C3 only. Retrieval tiers (32 tokens) are unchanged.

## What changed
- `confidence_pipeline.py` TIER_SPECS: `max_new_tokens` of C1, C2, C3 = 4096 (lines 233, 244, 255).
- `confidence_pipeline.py` line 303: default `RUN_NAME = "prod500_recap"`, so output goes to
  `confidence_out/prod500_recap/` and can never overwrite `confidence_out/prod500/`.
- `confidence_pipeline.ipynb` regenerated from the .py (`tools/sync_notebook.py`).
- `seed_from_base_run` is called with `subs=("data",)`: only the frozen bank is seeded. prod500's `raw/`
  (also in git) holds generations made at the old caps; seeding it would make the resume logic skip
  generation and silently reproduce the truncated outputs.
- Fixed a latent bug in `seed_from_base_run`: it called `LOG` before `LOG` exists, so the first real seed
  crashed the import (NameError). It now prints instead.
- New `run_recap.py`: restricts to both models and C1-C3 via `ONLY_MODELS` / `ONLY_TIERS` and drops the
  `data` stage so the frozen bank is read, not rebuilt.

## Run (fresh Linux GPU box, Python 3.12, 96 GB GPU)
```
git clone -b prod500-recap https://github.com/PEEXR/Confidence-AI.git Confidence-AI && cd Confidence-AI
python -m venv .venv && . .venv/bin/activate
pip install torch "transformers>=4.44" "datasets>=2.20" accelerate scikit-learn scipy numpy pandas \
    matplotlib statsmodels sympy tqdm math-verify pyarrow
# frozen bank: seed_from_base_run copies confidence_out/prod500/data/* automatically at import;
# doing it explicitly is harmless (bank_manifest.json must travel with question_bank.json):
mkdir -p confidence_out/prod500_recap/data
cp confidence_out/prod500/data/question_bank.json confidence_out/prod500/data/bank_manifest.json \
   confidence_out/prod500_recap/data/
export CODE_SHA=$(git rev-parse HEAD)
PYTHONUTF8=1 python run_recap.py 2>&1 | tee recap.log
```
The run resumes from checkpoints if interrupted; just rerun the same command.
Downloads: the two Qwen weights plus `microsoft/deberta-large-mnli` (NLI grader); the LLM judge is disabled.
Optional CPU check before the run: `python tools/tests/run_all.py` (5/5 pass).

## Notes
- Batch size is auto-sized from free VRAM with seq = 512 + 4096; at 96 GB this gives roughly 80 (0.5B) and
  40 (1.5B) rows per greedy batch and 8 / 4 for the N=10 sampling pass, with OOM halving as a backstop.
- A 4096 cap lets degenerate repetition loops run to the cap, so wall time will be far above the
  old estimate (`estimate_compute` printout is token-count based and just scales up).
- Pilot/band gating is recomputed on the new generations; cell commitment may differ from prod500.
