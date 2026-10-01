# AGENTS.md: Solar Flare Forecast Prototype

This file is the working contract for any coding agent (Claude Code, Codex, etc.) implementing this project. Read it fully before writing code. Work through the tasks in order. Do not skip ahead.

---

## 0. Mission

Build a working prototype web app that shows, for each solar active region (AR), the probability of an **M- or X-class flare within the next 24 hours**, with an explanation of the prediction.

- Data: SDO/HMI (SHARP) magnetic data and parameters, optionally SDO/AIA images, GOES flare catalog for labels.
- Models: (A) baseline on SHARP parameters, then (B) CNN-BiLSTM on image sequences fused with SHARP parameters.
- App: FastAPI backend + Streamlit dashboard, with a **replay mode** (forecast "as of" a past time) as the default demo path.
- This is a **prototype / demonstrator**. It is not an operational forecasting service. The UI must always display that disclaimer.

Product requirements live in `PRD_Solar_Flare_Forecast_Prototype.md`. If this file and the PRD disagree, follow this file and note the conflict in `PROGRESS.md`.

---

## 1. Hard Rules (never violate)

1. **No data leakage.** Splits are chronological and AR-disjoint. Thresholds, scalers, class weights and hyperparameters are fit on train/validation only. The test set is touched once per final model, via `scripts/evaluate.py`.
2. **Never fabricate results.** Do not hardcode metrics, make up datasets, or fill tables with placeholder numbers. If something cannot be run, say so in `PROGRESS.md` and leave the output empty.
3. **Never use accuracy as a headline metric.** Report TSS, HSS, precision, recall, PR-AUC, ROC-AUC, Brier score.
4. **Verify external interfaces before relying on them.** JSOC series/keyword names, SunPy/drms APIs, and GOES/NOAA endpoints must be checked against the installed library docs or a live smoke test. If a name in this file is wrong, fix it, and log the correction in `PROGRESS.md`.
5. **No secrets in the repo.** Read credentials (for example a JSOC-registered email) from environment variables. Provide `.env.example`.
6. **Reproducibility.** Seed every run (`random`, `numpy`, `torch`). Every training run saves its config, git commit hash, metrics and seed alongside the checkpoint.
7. **Small, verifiable steps.** After each task: run its acceptance checks, run `pytest`, update `PROGRESS.md`, commit.
8. **Fail loudly.** Do not swallow exceptions in data code. Log missing frames, dropped samples and label mismatches, with counts.
9. **Ask or log when ambiguous.** If a decision from "Open Decisions" (Section 12) blocks you, choose the documented default, log it in `PROGRESS.md`, and continue.

---

## 2. Repository Layout

```
solar-flare-forecast/
  AGENTS.md
  PRD_Solar_Flare_Forecast_Prototype.md
  PROGRESS.md                 # running log, updated every task
  README.md
  pyproject.toml              # or requirements.txt + requirements-dev.txt
  .env.example
  docker-compose.yml
  configs/
    data.yaml
    baseline.yaml
    deep.yaml
  data/                       # gitignored
    raw/                      # downloaded files
    interim/
    processed/                # samples.parquet, tensors
  artifacts/                  # gitignored: checkpoints, metrics, figures
  src/solarflare/
    __init__.py
    config.py                 # load YAML into typed dataclasses/pydantic
    logging_utils.py
    data/
      jsoc.py                 # SHARP params + image download/caching
      goes.py                 # flare catalog + AR matching
      labels.py               # label rule
      samples.py              # sample builder (windows, crops, normalization)
      splits.py               # chronological + AR-disjoint splitter
      dataset.py              # torch Dataset for image sequences
    models/
      baseline.py             # logistic regression, gradient boosting
      cnn_bilstm.py           # deep model
      losses.py               # weighted BCE, focal
    training/
      train_baseline.py
      train_deep.py
      threshold.py            # TSS-maximizing threshold on validation
    evaluation/
      metrics.py              # TSS, HSS, PR/ROC, Brier, bootstrap CIs
      calibration.py
      explain.py              # Grad-CAM / SHAP
    serving/
      registry.py             # load active model + metadata
      inference.py            # predict(region_id, as_of)
      replay.py               # historical "as of" engine
      api.py                  # FastAPI app
    ui/
      app.py                  # Streamlit dashboard
  scripts/
    build_dataset.py
    train_baseline.py
    train_deep.py
    evaluate.py
    make_demo_data.py         # small sample for quick start
  tests/
    test_labels.py
    test_splits_no_leakage.py
    test_metrics.py
    test_samples.py
    test_api.py
```

---

## 3. Environment Setup

- Python 3.10+. Create a virtual environment.
- Core dependencies: `numpy pandas pyarrow scikit-learn xgboost (or lightgbm) torch torchvision sunpy drms astropy fastapi uvicorn pydantic streamlit plotly pyyaml tqdm captum shap mlflow pytest ruff`.
- Provide `make` targets (or a `justfile`):

```
make setup        # create venv, install deps
make data         # python scripts/build_dataset.py --config configs/data.yaml
make baseline     # python scripts/train_baseline.py --config configs/baseline.yaml
make deep         # python scripts/train_deep.py --config configs/deep.yaml
make eval         # python scripts/evaluate.py --model <id>
make api          # uvicorn solarflare.serving.api:app --reload
make ui           # streamlit run src/solarflare/ui/app.py
make test         # pytest -q
make lint         # ruff check .
```

---

## 4. Configuration

All tunables live in YAML, never hardcoded. Starting `configs/data.yaml`:

```yaml
seed: 42
date_range:
  start: "2012-01-01"      # pilot: use a short range first, e.g. 3 months
  end: "2016-12-31"
cadence_minutes: 60          # sampling step inside the window
window_hours: 24             # input history
horizon_hours: 24            # prediction horizon
flare_threshold: "M1.0"      # M- and X-class count as positive
sharp_series: "hmi.sharp_cea_720s"   # VERIFY against JSOC
image_size: 128
channels: ["Br"]             # later: add AIA e.g. ["Br", "aia193", "aia304"]
sharp_params: ["USFLUX","TOTUSJH","TOTUSJZ","SAVNCPP","TOTPOT","MEANSHR","SHRGT45","R_VALUE","AREA_ACR","MEANGAM","MEANGBT","MEANGBZ","MEANGBH","MEANJZD","MEANALP","MEANJZH","ABSNJZH","MEANPOT"]  # VERIFY names
splits:
  method: "chronological_ar_disjoint"
  train_frac: 0.7
  val_frac: 0.15
  test_frac: 0.15
  gap_hours: 48              # buffer between splits to prevent window overlap
filters:
  max_central_meridian_deg: 70   # drop samples too close to the limb
paths:
  raw: data/raw
  processed: data/processed
```

Use typed config loading (`pydantic` or dataclasses). Fail with a clear error on unknown or missing keys.

---

## 5. Data Contracts

### 5.1 `data/processed/samples.parquet` (one row per sample)

| Column | Type | Meaning |
|---|---|---|
| `sample_id` | str | `{harpnum}_{t_end_iso}` |
| `harpnum` | int | SHARP region id |
| `noaa_ar` | int or null | NOAA AR number (from the SHARP `NOAA_ARS` keyword, verify) |
| `t_end` | datetime (UTC) | last timestamp of the input window (the prediction time) |
| `label` | int {0,1} | M/X flare from this region within `horizon_hours` after `t_end` |
| `max_flare_class` | str or null | strongest flare in the horizon, for analysis |
| `split` | str | `train` / `val` / `test` |
| `params_t{k}_{name}` or a separate long table | float | SHARP parameters per timestep (choose one layout, document it) |
| `tensor_path` | str | path to the cached image sequence `.npy`/`.pt` of shape `[T, C, H, W]` |

Also write `data/processed/dataset_stats.json`: counts per split, positive rate per split, number of ARs per split, date range, number of dropped samples with reasons.

### 5.2 Label rule (document in `labels.py` docstring)
- Positive if any GOES flare of class >= `flare_threshold` is attributed to the same AR with start time in `(t_end, t_end + horizon_hours]`.
- Flares with no AR attribution are logged and excluded from positives (never assigned to a guessed region). Count them in the stats.
- Negative otherwise.
- Unit-test this rule with hand-made synthetic cases (flare just inside/outside the horizon, wrong AR, unattributed flare).

### 5.3 Sample filtering
- Drop windows with more than `X%` missing frames (default 25%). Interpolate short gaps (default max 2 consecutive frames). Log counts.
- Drop samples beyond the central-meridian limit.
- Keep the natural class imbalance in val/test.

---

## 6. Task Plan (execute in order)

For every task: implement, add tests, run `make test` and `make lint`, update `PROGRESS.md`, commit.

### T0. Scaffold
Create the layout, `pyproject.toml`, `Makefile`, `.env.example`, `.gitignore` (data/, artifacts/, .env), `PROGRESS.md`, config loader.
**Done when:** `make setup && make test` runs (even with trivial tests).

### T1. Data access smoke test
Implement `jsoc.py` and `goes.py` minimal clients. Fetch **one week** of SHARP parameters for the configured series, plus the GOES flare list for the same week.
- Verify the actual series name, keyword names and AR mapping against live responses.
- Cache raw responses to `data/raw/`. Re-running must not re-download.
- Handle JSOC export/registration requirements via env vars. If image export needs registration the agent cannot do, **stop and record exactly what the human must do** in `PROGRESS.md`, then continue with parameter-only work.
**Done when:** a script prints row counts, time range and the flares found, and writes the cache. Document any name corrections.

### T2. Labels and AR matching
Implement `labels.py` and `test_labels.py`.
**Done when:** unit tests pass on synthetic edge cases, and a manual check on 3 known flare events shows the correct region labelled positive in the preceding 24 hours.

### T3. Sample builder (parameters first, images second)
Implement `samples.py` so parameters-only samples are built first (needed for the baseline). Image tensors are added in T8.
**Done when:** `make data` on the pilot range writes `samples.parquet` and `dataset_stats.json`.

### T4. Splits and leakage tests
Implement `splits.py`: chronological ordering, AR-disjoint assignment, `gap_hours` buffer.
`test_splits_no_leakage.py` must assert:
- no `harpnum` appears in more than one split,
- all train `t_end` < all val `t_end` < all test `t_end` (accounting for the gap),
- windows from different splits do not overlap in time for the same region,
- the positive rate is reported per split.
**Done when:** tests pass on real pilot data.

### T5. Metrics
Implement `metrics.py` with unit tests against hand-computed cases:
- `tss = TP/(TP+FN) + TN/(TN+FP) - 1`
- `hss = 2*(TP*TN - FP*FN) / ((TP+FN)*(FN+TN) + (TP+FP)*(FP+TN))`
- precision, recall, F1, ROC-AUC, PR-AUC, Brier score
- bootstrap confidence intervals (default 1000 resamples), handling degenerate cases (no positives in a resample) explicitly.
- `threshold.py`: pick the threshold maximizing validation TSS.
**Done when:** tests pass, including edge cases with zero positives.

### T6. Baseline models
Implement `baseline.py` and `train_baseline.py`:
- Features: current SHARP values plus trend features (change over 12 h and 24 h).
- Models: logistic regression and gradient boosting. Standardize with a scaler fit on train only.
- Also compute a **climatology baseline** (always predict the training base rate) as the reference.
- Save to `artifacts/<model_id>/`: model file, scaler, `config.yaml`, `metrics_val.json`, `threshold.json`, git hash.
**Done when:** `make baseline` runs end to end and prints validation TSS/HSS with CIs for all three (climatology, LR, GBM).

### T7. API and replay engine (baseline-backed)
Implement `registry.py`, `inference.py`, `replay.py`, `api.py` per Section 8.
**Done when:** `make api` serves `GET /regions?as_of=...` using the baseline, and `test_api.py` passes.

### T8. Dashboard (first demo)
Implement the Streamlit UI per Section 9, backed by the API, in replay mode.
**Done when:** `make ui` shows ranked regions for a chosen historical time, with disclaimer and model version. **This is the first demo milestone. Update README with a screenshot or run instructions.**

### T9. Image pipeline
Extend `jsoc.py`/`samples.py` to fetch SHARP image cutouts (Br, and optionally AIA channels), crop/resize to `image_size`, normalize per channel (statistics from train only), cache `[T,C,H,W]` tensors. Implement `dataset.py`.
**Done when:** a DataLoader yields batches of shape `[B,T,C,H,W]` plus parameters and labels, with a unit test on shapes and on missing-frame handling.

### T10. Deep model
Implement `cnn_bilstm.py`, `losses.py`, `train_deep.py` per Section 7.
- Early stopping on validation TSS. Save the best checkpoint and metrics.
- Run at least 3 seeds. Aggregate mean and std.
- First overfit a tiny subset (sanity check: training loss goes near zero), and log it.
**Done when:** `make deep` trains, and `artifacts/` contains per-seed metrics plus an aggregate table.

### T11. Compare and evaluate
`scripts/evaluate.py` runs the final test evaluation **once** per chosen model and writes `artifacts/<model_id>/metrics_test.json` and a `results.md` table: climatology vs LR vs GBM vs CNN-BiLSTM (and fusion), with confidence intervals.
**Done when:** `results.md` exists and is generated, not hand-written. State honestly if the deep model does not beat the baseline.

### T12. Explainability
Implement `explain.py`: Grad-CAM (or Captum integrated gradients) over the image branch; SHAP (or permutation importance) for SHARP parameters. Add `GET /regions/{id}/explain`.
**Done when:** overlays render for a true positive, a false positive and a false negative example, saved under `artifacts/figures/`.

### T13. Dashboard completion
Region detail page, model comparison panel, replay presets, saliency toggle.
**Done when:** all P0/P1 UI items in Section 9 work in replay mode.

### T14. Calibration (optional)
Reliability diagram and Brier score, plus optional isotonic or Platt calibration fit on validation only.

### T15. Live mode (optional, only if everything above is done)
Scheduled ingestion of recent data (verify the near-real-time SHARP series and NOAA feeds), inference on a timer, `GET /health` freshness indicator, graceful fallback to replay when data is stale.

### T16. Packaging and docs
`docker-compose.yml` (api + ui), README with quick start using the small sample from `scripts/make_demo_data.py`, and a "Known limitations" section.
**Done when:** a fresh clone runs the demo with documented commands.

---

## 7. Model Specifications

### 7.1 Baselines
- Logistic regression: L2, `class_weight="balanced"`.
- Gradient boosting (XGBoost/LightGBM): tune on validation only, with early stopping.

### 7.2 CNN-BiLSTM (starting config in `configs/deep.yaml`)

```yaml
model:
  cnn:
    blocks: 3            # conv-bn-relu-pool; channels 32 -> 64 -> 128
    embed_dim: 128       # after global average pooling
  bilstm:
    hidden: 96
    layers: 1
    dropout: 0.3
  tabular:
    use: true            # fusion with SHARP params
    hidden: [64, 32]
  head:
    dropout: 0.3
train:
  batch_size: 32
  lr: 1.0e-3
  weight_decay: 1.0e-4
  epochs: 40
  early_stopping_patience: 8
  loss: "weighted_bce"   # or "focal"
  mixed_precision: true
  seeds: [1, 2, 3]
```

Input shape `[B, T, C, H, W]`; the CNN is applied per frame (fold T into the batch), then BiLSTM over `[B, T, embed_dim]`, concatenate the final representation (forward and backward) with the tabular embedding, then a linear layer producing a logit.

Support these switches for ablations without code changes: `channels` list, `tabular.use`, `loss`, and a `temporal` flag (BiLSTM vs last frame only).

### 7.3 Ablation experiments to run and tabulate
| ID | Setup |
|---|---|
| E1 | SHARP params, LR/GBM |
| E2 | HMI last frame, CNN only |
| E3 | HMI sequence, CNN-BiLSTM |
| E4 | HMI + AIA sequence, CNN-BiLSTM (if AIA fetched) |
| E5 | Full fusion (images + SHARP) |
| E6 | E5 with each imbalance strategy (weighted BCE, focal, resampling) |

---

## 8. API Specification

Base: FastAPI. All responses are JSON. `as_of` is an ISO-8601 UTC timestamp. If omitted, use live mode (or the latest available data if live is not implemented).

| Endpoint | Response summary |
|---|---|
| `GET /health` | `{status, model_id, data_latest_utc, mode}` |
| `GET /models` | list of `{model_id, type, test_metrics, val_metrics, created_utc}` |
| `GET /regions?as_of=&model_id=` | list of `{harpnum, noaa_ar, probability, risk_band, t_end, model_id}` sorted by probability desc |
| `GET /regions/{harpnum}?as_of=&model_id=` | detail: probability history (last 24 h), SHARP parameter series, image URLs |
| `GET /regions/{harpnum}/explain?as_of=&model_id=` | `{saliency_png_url, top_features:[{name, contribution}]}` |
| `GET /outcomes?from=&to=` | predicted vs actual (label) for evaluated samples |

Risk bands: derive from the calibrated probability and the validation-chosen threshold. Define the band edges in config, for example `low < threshold/2 <= elevated < threshold <= high`. Return the band and the raw probability, never the band alone.

Every response that carries a prediction includes `model_id`, `t_end`, and a `disclaimer` string.

Validation errors return 4xx with a clear message. Unknown region/time returns 404 with the nearest available time in the message.

---

## 9. Dashboard Specification (Streamlit)

1. **Sidebar:** mode (Replay / Live if available), date-time picker, model selector, preset dates (add 5 chosen from the test period: 3 flaring cases, 2 quiet cases, from real test data, not invented).
2. **Overview:** table of active regions sorted by probability, colour-coded risk band, last data timestamp, model version.
3. **Region detail:** magnetogram image (toggle saliency), 24-hour trend plots for 4 to 6 key SHARP parameters, probability over time, top feature contributions.
4. **Model comparison:** baseline vs deep model probabilities for the selected region/time, plus a test-metrics table from `results.md`/`metrics_test.json`.
5. **Footer/status:** model id, data age, and the persistent disclaimer: *"Prototype for demonstration. Not for operational use."*

The UI must work on the small demo dataset with no network access.

---

## 10. Testing Requirements

Minimum tests (add more as needed):
- `test_labels.py`: label rule edge cases.
- `test_splits_no_leakage.py`: the four leakage assertions in T4.
- `test_metrics.py`: TSS/HSS/CI against hand-computed values; zero-positive cases.
- `test_samples.py`: window length, cadence, missing-frame handling, tensor shapes.
- `test_api.py`: each endpoint with the demo data via FastAPI `TestClient`.
- A smoke test that trains the baseline and deep model for 1 epoch on a tiny synthetic dataset.

CI-style command: `make lint && make test` must pass before every commit.

---

## 11. Definition of Done (whole prototype)

- [ ] `make data`, `make baseline`, `make deep`, `make eval`, `make api`, `make ui` all work from a clean setup.
- [ ] Leakage tests pass on the real dataset.
- [ ] `results.md` is generated and includes climatology, baselines and deep models with confidence intervals across seeds.
- [ ] Dashboard runs in replay mode with explanations and the disclaimer.
- [ ] README explains setup, the quick-start demo data, and known limitations.
- [ ] `PROGRESS.md` documents every decision, verified or corrected interface name, and any step needing human action.

---

## 12. Open Decisions and Defaults

| Decision | Default if undecided |
|---|---|
| Date range | Pilot: 3 months, then expand as compute allows |
| AIA channels | Skip at first; add 193 and 304 after the HMI-only model works |
| Frontend | Streamlit |
| Live mode | Skip unless T1 to T14 are complete |
| Imbalance strategy | Weighted BCE first; compare focal and resampling in E6 |
| Hosting | Local Docker Compose only |
| Framework | PyTorch |

---

## 13. Pitfalls Checklist

- Random train/test splits leak adjacent windows from the same region. Never use them.
- Fitting scalers or normalization statistics on the full dataset leaks test information.
- Choosing the decision threshold on the test set is leakage. Use validation.
- Accuracy on imbalanced data looks high for a model that never predicts a flare.
- Samples near the solar limb have distorted magnetic field measurements. Filter them (see `max_central_meridian_deg`).
- Duplicate or overlapping windows inflate sample counts. De-duplicate and respect `gap_hours`.
- Re-downloading large files wastes time. Cache and check for existing files first.
- Large result claims with no confidence intervals are not acceptable. Report mean and std across seeds.

---

## 14. Progress Log Format (`PROGRESS.md`)

Append an entry after every task:

```
## T<id>: <title>   (<date>)
- What was done:
- Commands run and outcomes:
- Verified/corrected external names (series, keywords, endpoints):
- Decisions taken (and defaults used):
- Blockers needing human action:
- Next task:
```
