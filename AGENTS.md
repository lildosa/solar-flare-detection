# AGENTS.md

Instructions for AI coding agents working on this repository. Read `PRD.md` first; it is the source of truth for scope and requirements.

## Project
A minimal research pipeline for a CNN-BiLSTM solar flare predictor (binary task: M/X flare in the next 24h). It exists to produce honest experimental results for an IEEE conference paper. It is **not** a product.

## Golden rules
1. **Never fabricate results.** Do not hardcode, estimate, or "illustrate" accuracy, TSS, HSS or any metric. Numbers come only from `eval` and `report`.
2. **No leakage.** Splits must be disjoint by active region AND chronological. No frame after the prediction time `t` may reach the model. Never weaken or skip `check_leakage` to make a run pass.
3. **Change one thing at a time.** Variants A-D differ by a single factor each. Everything else (loss, optimizer, splits, seeds, threshold method) stays identical.
4. **Keep it minimal.** No new frameworks, databases, web servers, or abstractions beyond the PRD. Target under ~1,500 lines total. If a feature is not in the PRD, ask before adding it.
5. **No invented citations or dataset facts.** If you are unsure about a data field, series name, or API behaviour, say so and check the docs rather than guessing.

## Commands
```
python -m flare fetch  --start 2012-01-01 --end 2012-12-31
python -m flare build  --config configs/B.yaml
python -m flare train  --config configs/B.yaml --seed 0
python -m flare eval   --run runs/B_24h/seed0
python -m flare report                      # writes results/summary.csv
pytest -q
```

## Repo layout
```
flare/data.py      fetch, sequences, splits, check_leakage
flare/models.py    CNN, BiLSTM, SHARP fusion, PIL attention
flare/train.py     training loop, weighted BCE, threshold selection
flare/metrics.py   Table II metrics
flare/pil.py       PIL mask extraction
configs/*.yaml     one file per variant
tests/             metrics, leakage, window tests
```

## Domain definitions (do not change)
- Cadence: **6 hours**. Windows: 24h = 4 frames, 48h = 8, 72h = 12, ending at `t`.
- Label: 1 if an M or X flare occurs in `(t, t+24h]`.
- Metrics (names are fixed in code):
  - `recall = TP/(TP+FN)`
  - `precision = TP/(TP+FP)`
  - `far_ratio = FP/(TP+FP)`
  - `far_rate = FP/(FP+TN)`
  - `tss = recall - far_rate`
  - `hss = 2(TP*TN - FP*FN) / ((TP+FN)(FN+TN) + (TP+FP)(FP+TN))`
- Never mix `far_ratio` and `far_rate`.
- Threshold is tuned on **validation** TSS, then frozen. Never tune on test.
- Loss: weighted BCE, weight from training-set class ratio.

## Coding conventions
- Python 3.10+, type hints on public functions, small functions, no dead code.
- All randomness seeded from the config seed (python, numpy, torch, dataloader workers).
- Configs are YAML; no hardcoded hyperparameters in code.
- Secrets (JSOC email) come from environment variables, never committed. Add `data/` and `runs/` to `.gitignore`.
- Cache downloads; commands must be re-runnable without re-downloading.
- Each run writes its own folder: config copy, log, model, threshold, `metrics.json`.

## Testing requirements
Write tests before or alongside the code they cover:
- `test_metrics.py`: hand-computed confusion matrices give the exact expected TSS, HSS, FAR ratio and FAR rate.
- `test_leakage.py`: an AR appearing in two splits, or a test sample earlier than a train sample, must make `check_leakage` fail.
- `test_windows.py`: 24/48/72h produce 4/8/12 frames and nothing later than `t`.

Run `pytest -q` before reporting any task as done.

## Workflow
Work in the PRD milestone order (M1 -> M5). For each task:
1. State what you will change and which PRD section it serves.
2. Implement the smallest change that satisfies it.
3. Add or update tests, run `pytest -q`.
4. Run the pipeline on the one-year slice, not the full dataset, while developing.
5. Summarize what changed and anything uncertain.

## Definition of done
- Tests pass and the leakage check passes on real data.
- The change is covered by a PRD requirement.
- No metric values appear anywhere except generated files in `runs/` and `results/`.
- `README.md` commands still work from a clean install.

## Do not
- Add features, models, or datasets not in the PRD.
- Report results from a single seed as final; use 5 seeds and report mean +/- std.
- Edit `results/summary.csv` by hand.
- Silently change the split, cadence, label definition or metric formulas. If you believe one is wrong, stop and explain why.
- Hide a negative result (for example, baseline beating the hybrid). Report it as it is.

## When unsure
Ask. Prefer a short question over a confident guess, especially on JSOC series names, keywords, units, and GOES label handling.
