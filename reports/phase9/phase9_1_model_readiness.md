# Phase 9.1 — Pre-Training Model Architecture and Configuration Audit

**Audit Date:** 2026-11-19 11:30 IST  
**Auditor:** Senior Solar Physics & Deep Learning Research Engineer  
**Classification:** READY WITH PRE-TRAINING CODEBASE ALIGNMENTS IDENTIFIED  

---

## 1. Architecture Specification Audit (`flare/models.py`)

| Component | Design Requirement (PRD 4.2 / 4.3) | Existing Implementation | Audit Finding & Recommendation |
| :--- | :--- | :--- | :--- |
| **Input Channels** | 1 Channel ($B_r$) or 2 Channels ($B_r$ + Validity Mask) | `FrameCNN(in_channels=1)` | **NEEDS ALIGNMENT:** Currently configured for 1 channel ($B_r$). If 2-channel ($B_r$ + mask) mode is used, `in_channels` must be set to 2. Recommended: Keep 1 channel with boundary masking ($B_r$ invalid pixels zeroed) for Variant B baseline, or parameterize `in_channels` in config. |
| **CNN Backbone** | 4 ConvBlocks (32 -> 64 -> 128 -> 128), BatchNorm, ReLU, MaxPool | Matches specification | **PASS** ✅ |
| **PIL Attention** | Soft spatial weighting: $F 	imes (1 + 	ext{Sigmoid}(	ext{Conv}(	ext{PIL})))$ | `PILSpatialAttention` on Block 4 feature maps | **PASS** ✅ |
| **BiLSTM Sequence Aggregator** | Bidirectional LSTM over frame embeddings | `nn.LSTM(bidirectional=True)` | **CRITICAL FINDING:** `seq_feat = lstm_out[:, -1, :]` currently slices only the final sequence index. In PyTorch bidirectional LSTM, `lstm_out[:, -1, :hidden]` is the terminal forward state, but `lstm_out[:, -1, hidden:]` is the initial backward state. The true terminal backward state is `lstm_out[:, 0, hidden:]` (or `torch.cat([h_n[-2], h_n[-1]], dim=1)`). **Must be updated to concatenate terminal forward and terminal backward hidden states.** |
| **SHARP Feature Branch** | 18 scalar features -> Linear(18, 32) -> ReLU -> Concat | `sharp_fc = nn.Sequential(nn.Linear(18, 32), nn.ReLU())` | **PASS** ✅ |
| **Fusion Layer Dimensions** | $128 	ext{ (BiLSTM)} + 32 	ext{ (SHARP)} = 160$ | `nn.Linear(fusion_dim, 1)` | **PASS** ✅ |

---

## 2. Training and Evaluation Protocol Audit (`flare/train.py`)

| Protocol Step | Requirement | Implementation Status | Verdict |
| :--- | :--- | :--- | :--- |
| **Class Weighting (`pos_weight`)** | $w_{\text{pos}} = N_{\text{neg}} / N_{\text{pos}}$ from training set | `pos_weight = torch.tensor([neg_count / max(1.0, pos_count)])` | **PASS** ✅ ($w_{\text{pos}} = 400 / 37 = 10.8108$) |
| **Validation Threshold Tuning** | Sweep $[0.05, 0.95]$ on validation set to maximize TSS | `find_optimal_threshold(y_true, y_probs)` | **PASS** ✅ |
| **Threshold Freezing** | Saved to `runs/<variant>_<window>h/seed<k>/threshold.json` | Frozen and evaluated unchanged on test | **PASS** ✅ |
| **Test Set Isolation** | Zero test sample usage during training or threshold tuning | Fully isolated | **PASS** ✅ |
| **Random Seeds** | 5 seeds: `[0, 1, 2, 3, 4]` | Configured in `configs/*.yaml` and set via `set_seed()` | **PASS** ✅ |

---

## 3. Dataset Ingestion Path Alignment (`flare/data.py`)

| Issue | Finding | Required Fix Before Phase 10 Execution |
| :--- | :--- | :--- |
| **Image Ingestion Source** | In `flare/data.py:536`, `SolarFlareDataset` currently loads from `self.raw_dir / f_row['image_path']` (which references `data/raw/images/ar_*.npy` synthetic dipoles from Milestone 1). | Update `SolarFlareDataset` to load from `data/processed/real_hmi/real_ar_{ar_id}_{t_clean}_Br.npy` (genuine JSOC SDO/HMI SHARP magnetograms). |

---

## 4. Phase 10 Readiness Verdict

> **VERDICT: READY WITH 2 PRE-TRAINING CODEBASE ADJUSTMENTS**
> 1. Update `flare/models.py` line 164 to use both terminal directional hidden states:
>    `seq_feat = torch.cat([lstm_out[:, -1, :self.lstm_hidden_dim], lstm_out[:, 0, self.lstm_hidden_dim:]], dim=1)`
> 2. Update `flare/data.py` `SolarFlareDataset` to load genuine real arrays from `data/processed/real_hmi/`.
