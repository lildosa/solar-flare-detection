# PRD: Solar Flare Forecast Prototype

| Field | Detail |
|---|---|
| Working title | Solar Flare Forecast Prototype |
| Version | 1.0 (draft) |
| Type | Working prototype / proof of concept |
| Core idea | A web app that shows, for each solar active region, the probability of a major (M/X-class) flare in the next 24 hours, with an explanation of why |

---

## 1. Vision

Solar flares can disrupt satellites, radio, GPS and power grids. Public forecasts exist, but they are hard to explore and rarely explain themselves. This prototype shows that a deep-learning model on SDO imagery and magnetic data can give a per-region, 24-hour flare probability in a clear dashboard, with a visual explanation of what drove each prediction.

The prototype is a **demonstrator**, not an operational forecasting service.

---

## 2. Prototype Goals

1. End-to-end working system: data in, model prediction out, visible on a dashboard.
2. A trained model that clearly beats a naive baseline on skill scores (TSS), measured honestly on held-out data.
3. A believable demo that works even if live data is unavailable (replay mode).
4. Explanations: for any prediction, show which region/parts of the image and which magnetic parameters mattered.
5. Clean enough architecture to extend toward a real product later.

### Non-goals (for the prototype)
- Operational reliability, uptime guarantees or alerting to real customers.
- Full-disk or multi-day forecasting.
- Predicting flare intensity or exact timing.
- Mobile apps, user accounts, billing.

---

## 3. Users and Use Cases

| User | Need |
|---|---|
| Demo viewer / evaluator | Open the app and immediately see which regions are risky and why |
| Space-weather enthusiast / student | Explore regions, history and model reasoning |
| Developer (you) | Reproducible pipeline to retrain and improve the model |

### User stories
- As a viewer, I want to see all current active regions ranked by flare probability so I can spot the risky ones.
- As a viewer, I want to click a region and see its recent magnetic evolution so I understand the prediction.
- As a viewer, I want a saliency overlay on the magnetogram so I can see what the model focused on.
- As a viewer, I want to replay a past date (e.g., just before a known big flare) so I can see how the model behaved.
- As a developer, I want to retrain and re-evaluate with one command so I can iterate.

---

## 4. Scope and Phasing

Build in phases so something works early.

### Phase A: Baseline MVP (must ship first)
- Historical dataset of active-region samples with SHARP parameters and flare labels.
- Gradient-boosted or logistic-regression baseline on SHARP parameters.
- Simple API and dashboard showing probabilities per region in **replay mode**.

### Phase B: Deep model
- CNN-BiLSTM on HMI (and optionally AIA) image sequences, fused with SHARP parameters.
- Side-by-side comparison with the baseline in the dashboard.
- Saliency maps.

### Phase C: Live mode and polish
- Near-real-time ingestion and scheduled predictions.
- Calibration, status panel, documentation.

---

## 5. Features

| ID | Feature | Priority | Phase |
|---|---|---|---|
| F1 | Historical data builder (images, SHARP parameters, GOES labels) | P0 | A |
| F2 | Baseline model and evaluation (TSS, HSS, PR-AUC) | P0 | A |
| F3 | REST API: regions, predictions, history | P0 | A |
| F4 | Dashboard: ranked region list with probability and risk band | P0 | A |
| F5 | Replay mode: choose a past date/time and see forecasts as of then | P0 | A |
| F6 | CNN-BiLSTM + SHARP fusion model | P0 | B |
| F7 | Model comparison view (baseline vs deep model) | P1 | B |
| F8 | Region detail page: magnetogram, 24-hour parameter trends, probability over time | P1 | B |
| F9 | Saliency / attention overlay on magnetogram | P1 | B |
| F10 | Live ingestion with scheduled refresh | P1 | C |
| F11 | Probability calibration and reliability view | P2 | C |
| F12 | Verified-outcome tracker: predicted vs actual flares after the fact | P2 | C |
| F13 | Simple alert (email/Telegram) when a region exceeds a threshold | P2 | C |

---

## 6. Data

| Source | Use |
|---|---|
| SDO/HMI via JSOC | Magnetograms and SHARP active-region patches and parameters |
| SDO/AIA via JSOC | EUV images (optional second image modality, e.g., 193 and 304 Å) |
| GOES X-ray flare catalog | Flare class and time, used to create labels |
| NOAA SWPC public data | Context and a reference forecast to compare against; possible live feed for region lists and X-ray flux |

Verify current endpoints, series names and any registration or rate limits before building. These change over time.

### Labels
- Positive: M- or X-class flare from the region within 24 hours after the prediction time.
- Negative: otherwise. Use one labelling rule everywhere and document how unattributed flares are handled.

### Samples
- One sample = one active region at one time, with the previous 24 hours of frames (default 1-hour cadence) and parameters.
- Image crops fixed at about 128 x 128 per frame, normalized per channel.

### Splits (non-negotiable)
- Chronological train/validation/test split, with no active region shared between splits.
- Natural class imbalance kept in the test set. Weighting or resampling only on the training set.

---

## 7. Model Requirements

### 7.1 Baseline (Phase A)
- Input: SHARP parameters (current values, plus simple trend features such as 12- and 24-hour changes).
- Model: logistic regression and gradient boosting. Keep whichever scores better on validation.

### 7.2 Deep model (Phase B)
- Per-frame CNN, then BiLSTM over the 24-hour sequence, then fusion with a dense branch for SHARP parameters, then a sigmoid output.
- Loss: class-weighted cross-entropy (focal loss as an alternative).
- Decision threshold chosen on validation data to maximize TSS, then frozen.

### 7.3 Explainability
- Image branch: Grad-CAM or integrated gradients overlaid on the magnetogram.
- Tabular branch: feature importance (e.g., SHAP) for SHARP parameters.

### 7.4 Model acceptance criteria
- Beats a "climatology" baseline (always predicting the base rate) and the SHARP baseline on validation and test TSS.
- Metrics reported with confidence intervals across several seeds.
- No performance claims based on accuracy.

Do not promise a specific TSS in advance. Flare forecasting is hard, and results depend heavily on the split and the labelling rule.

---

## 8. System Architecture

```
 JSOC / GOES / NOAA SWPC
          |
    Ingestion jobs  --->  Raw cache (files)
          |
   Preprocessing  --->  Feature store (Parquet + image tensors)
          |
   Training pipeline  --->  Model registry (versioned checkpoints)
          |
   Inference service  <---  Scheduler (live) / Replay engine (historical)
          |
        REST API  ---->  Database (predictions, regions, outcomes)
          |
      Web dashboard
```

### Components
| Component | Responsibility |
|---|---|
| Ingestion | Download and cache HMI, AIA, SHARP and GOES data with retries and logging |
| Preprocessing | Build labelled sequences, normalization, missing-frame handling |
| Training | Reproducible training and evaluation from config files |
| Model registry | Versioned checkpoints plus the metrics and config that produced them |
| Inference service | Loads the active model, produces probabilities and saliency for a region/time |
| Replay engine | Serves stored data as if it were live for a chosen date |
| API | Exposes regions, predictions, history and model info |
| Dashboard | Visualizes everything |

---

## 9. API (draft)

| Endpoint | Purpose |
|---|---|
| `GET /regions?as_of=<time>` | Active regions with latest probability and risk band |
| `GET /regions/{id}?as_of=<time>` | Region detail: parameters, probability history, image links |
| `GET /regions/{id}/explain?as_of=<time>` | Saliency overlay and top contributing parameters |
| `GET /models` | Available models and their evaluation metrics |
| `GET /outcomes?from=&to=` | Predicted vs actual flare outcomes |
| `GET /health` | Data freshness and model status |

`as_of` is how replay mode works: omit it for live data, supply it to replay a past moment.

---

## 10. UI Requirements

1. **Overview page:** table or card list of active regions sorted by probability, with colour-coded risk bands (e.g., low / elevated / high), data timestamp, and model name.
2. **Region detail page:** magnetogram with saliency toggle, 24-hour trends of key SHARP parameters, probability over time, and a prediction explanation panel.
3. **Replay control:** date and time picker, with a few preset interesting dates (e.g., just before known M/X flares).
4. **Model comparison panel:** baseline vs deep model probability and test metrics.
5. **Status bar:** last data update, model version, and an always-visible disclaimer: *"Prototype for demonstration. Not for operational use."*

Design guidance: simple, dark-theme friendly, readable on a laptop projector, and usable without explanation.

---

## 11. Technology Stack (suggested)

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| Data access | SunPy, `drms`, Astropy |
| Data handling | pandas, NumPy, Parquet |
| ML | PyTorch, scikit-learn, XGBoost/LightGBM |
| Explainability | Captum or pytorch-grad-cam, SHAP |
| Experiment tracking | MLflow or Weights & Biases |
| API | FastAPI |
| Storage | SQLite or PostgreSQL, local file storage for tensors |
| Frontend | Streamlit for the fastest prototype, or React with a charting library for a more polished UI |
| Scheduling | cron or APScheduler |
| Packaging | Docker Compose |
| Compute | Local GPU, Colab or Kaggle for training |

Recommendation: start with Streamlit + FastAPI to reach a working demo quickly, and move to a custom frontend only if time allows.

---

## 12. Non-Functional Requirements

- **Reproducibility:** one command to rebuild the dataset, train and evaluate, with seeded runs and saved configs.
- **Latency:** region list loads in a few seconds. Inference for one region takes about a second.
- **Resilience:** if live data fails, the app falls back to replay mode and clearly shows the data age.
- **Transparency:** every prediction shows the model version, data timestamp and a calibrated probability, not just a label.
- **Portability:** runs on a laptop via Docker Compose, with a small sample dataset included for quick start.
- **Security basics:** no secrets in the repository, rate-limited and cached external requests.

---

## 13. Milestones (about 8 weeks)

| Sprint | Weeks | Outcome |
|---|---|---|
| 1 | 1 to 2 | Data access working; pilot dataset of a few months; labelling script validated |
| 2 | 3 | Full dataset and splits; baseline model trained and evaluated |
| 3 | 4 | FastAPI plus Streamlit dashboard with replay mode on the baseline (**first demo**) |
| 4 | 5 to 6 | CNN-BiLSTM fusion model trained, compared with baseline |
| 5 | 7 | Explainability overlays, region detail page, model comparison view |
| 6 | 8 | Live ingestion or scheduled refresh, calibration view, documentation, final demo |

If time is short, cut live mode (F10, F13) first. Replay mode is enough to demonstrate the prototype.

---

## 14. Success Metrics

**Technical**
- Deep model TSS exceeds the climatology and SHARP baselines on the held-out test set, with confidence intervals.
- Calibration checked via Brier score and a reliability plot.
- No data leakage, confirmed by automated split checks.

**Product / demo**
- A new viewer can find the highest-risk region and see why within one minute, unaided.
- Replay works for at least 5 preset historical dates, including cases the model gets right and cases it gets wrong.
- Full stack starts with one command.

---

## 15. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Data download volume and speed | Use SHARP cutouts, start with a short date range, cache everything |
| Extreme class imbalance | Weighted/focal loss, TSS-based threshold, PR curves |
| Leakage inflating results | Chronological and region-disjoint splits with automated checks |
| Live data feeds unavailable or changed | Replay mode as the default demo path, health endpoint showing freshness |
| Deep model fails to beat baseline | Ship the baseline honestly and show the comparison. A candid result is still a valid prototype |
| Limited compute | Small CNN, smaller crops, mixed precision, shorter sequences |
| Users over-trusting a prototype | Persistent disclaimer and visible uncertainty and model limits |

---

## 16. Open Questions

1. Historical date range and number of active regions that fit your compute and storage budget?
2. Use AIA from the start or add it after HMI works?
3. Is live mode needed for the demo, or is replay sufficient?
4. Streamlit or a custom React frontend?
5. Where will it be hosted for the demo (local only, or a cloud/free tier)?
6. Will you compare against the NOAA SWPC forecast as an external reference?

---

## 17. Immediate Next Steps

1. Confirm JSOC and GOES access with a one-week pilot download.
2. Write the labelling and sample-builder script, and verify it by hand on a few known flare events.
3. Train the SHARP baseline and get the first TSS number.
4. Build the replay-mode API and dashboard around that baseline.
5. Only then start the CNN-BiLSTM model.
