# CNN-BiLSTM Solar Flare Prediction Using Spatio-Temporal Magnetogram Sequences and Physical Magnetic Features

**Authors:**  
Anonymous Authors (Prepared for IEEE Conference Submission)

---

## Abstract

Solar flares are sudden, energetic releases of magnetic energy in the solar corona that can severely disrupt terrestrial radio communications, satellite operations, and power grids. Operational flare forecasting requires anticipating whether an active region will produce a major flare ($M$- or $X$-class) within a specified future operational horizon (e.g., 24 hours). While deep learning methods have increasingly been applied to full-disk and active-region magnetograms, prevailing benchmarks often evaluate static magnetograms, overlook temporal dynamics, or utilize evaluation splits with subtle temporal and spatial leakage. In this study, we present a rigorous, leakage-free empirical investigation of a hybrid deep learning architecture that integrates a 4-block Convolutional Neural Network (CNN) with a Bidirectional Long Short-Term Memory (BiLSTM) network, physical Space-weather HMI Active Region Patches (SHARP) summary parameters, and Polarity Inversion Line (PIL) spatial attention. Evaluated across 30 independent training runs encompassing 6 distinct architectural configurations and 5 random seeds, the pipeline enforces strict active-region disjoint and chronological splits on authentic Solar Dynamics Observatory (SDO) Helioseismic and Magnetic Imager (HMI) Level-1.5 line-of-sight magnetograms. Across the 1,107-sample eligible test partition, incorporating temporal sequence modeling via BiLSTM increases precision-recall AUC (PR-AUC) from $0.255 \pm 0.039$ to $0.333 \pm 0.064$ (unadjusted $p = 0.0452$) and reduces the false positive rate from $20.7\%$ to $13.8\%$. Multimodal fusion of 18 physical SHARP magnetic parameters further elevates PR-AUC to $0.454 \pm 0.039$ ($p = 0.0454$). In contrast, while mean True Skill Statistic (TSS) increases from $0.588$ to $0.659$, paired statistical hypothesis testing reveals that TSS improvements do not achieve statistical significance ($\alpha = 0.05$). On a controlled 691-sample anchor test set, a 24-hour observation history achieves superior skill ($\text{TSS} = 0.602 \pm 0.025$) compared to 48-hour ($\text{TSS} = 0.538 \pm 0.047$) and 72-hour histories ($\text{TSS} = 0.585 \pm 0.097$). Finally, an independent audit demonstrates that 60% of all positive test events originate from a single flaring active region (HARP 3563) and that consecutive 6-hour observations share 75% of their forecast window, underscoring the dominant role of active-region clustering and temporal autocorrelation in empirical flare forecasting.

---

## Index Terms

Solar flares, space weather forecasting, convolutional neural networks, bidirectional LSTM, multimodal fusion, SDO/HMI, SHARP parameters, polarity inversion line, empirical benchmarking.

---

## I. Introduction

Solar flares represent explosive magnetic reconnection phenomena in the solar atmosphere that release up to $10^{32}$ ergs of energy across the electromagnetic spectrum within minutes to hours [1], [2]. Extreme ultraviolet (EUV) and soft X-ray radiation emitted during major solar flares—classified by the National Oceanic and Atmospheric Administration (NOAA) Geostationary Operational Environmental Satellites (GOES) as $M$-class ($\ge 10^{-5} \text{ W m}^{-2}$) and $X$-class ($\ge 10^{-4} \text{ W m}^{-2}$)—ionize the sunlit terrestrial upper atmosphere, causing severe high-frequency (HF) radio blackouts, satellite ephemeris degradation, and geomagnetically induced currents (GICs) [3], [5]. Consequently, accurate and timely 24-hour operational solar flare forecasting is essential for civil and defense infrastructure protection.

Historically, flare forecasting relied on human expert interpretation of sunspot classifications (e.g., McIntosh and Mount Wilson schemes) combined with empirical Poisson statistics [6], [7]. The deployment of the Helioseismic and Magnetic Imager (HMI) aboard the Solar Dynamics Observatory (SDO) in 2010 revolutionized space weather research by providing continuous, full-disk vector magnetograms at 12-minute cadence and $0.5''$ spatial resolution [1], [2]. To synthesize these massive spatial arrays, the HMI pipeline generates Space-weather HMI Active Region Patches (SHARP), extracting active-region bounding cutouts alongside 18 global summary magnetic parameters measuring total unsigned flux, magnetic shear, current helicity, and free magnetic energy [3], [4].

In an influential benchmark, Bobra and Couvidat [9] demonstrated that machine learning algorithms (specifically Support Vector Machines) trained on SHARP magnetic parameters could predict $M$- and $X$-class flares with high skill. Subsequent research has expanded machine learning applications to multi-layer perceptrons, Convolutional Neural Networks (CNNs), and recurrent architectures [10]–[15]. However, the flare forecasting literature faces several persistent methodological challenges:

1. **Static vs. Temporal Modeling:** Many vision-based models classify single static magnetogram snapshots taken immediately prior to the forecast window, ignoring the temporal rates of magnetic flux emergence, shear evolution, and polarity separation that physically trigger reconnection [12], [13].
2. **Information Leakage:** A significant fraction of published studies partition datasets randomly across observations. Because active regions persist for days to weeks, random splits place consecutive 12-minute or hourly frames from the same active region into both training and test sets, yielding artificially inflated skill scores due to spatial and temporal leakage [8], [15].
3. **Flawed Common-Subset Comparisons:** Studies comparing varying observation history lengths (e.g., 24h vs. 48h vs. 72h) often evaluate each model on whatever samples remain eligible for that duration, conflating sequence length with differing sample populations.
4. **Overstated Statistical Significance:** Flare occurrences are rare ($\sim 3\%$ prevalence), and active regions cluster flare eruptions. Standard machine learning evaluations frequently treat test samples as independent and identically distributed ($i.i.d.$), overlooking extreme temporal overlap and region-level clustering [6], [8].

To resolve these ambiguities, this paper presents an end-to-end, scientifically controlled investigation of a hybrid CNN-BiLSTM flare prediction system evaluated across 30 independent experimental runs (6 distinct configurations $\times$ 5 seeds). The contributions of this work are fourfold:
- We formulate an integrated deep learning architecture combining a 4-block CNN encoder with a Bidirectional LSTM (BiLSTM), physical SHARP feature fusion, and Polarity Inversion Line (PIL) spatial attention.
- We enforce strict active-region disjoint and chronological splitting across Solar Cycle 24, evaluating models on authentic SDO/HMI Level-1.5 magnetograms ($B_r$) with zero synthetic interpolation or data fabrication.
- We conduct a controlled history-window comparison (24h vs. 48h vs. 72h) on an identical 691-sample anchor test subset, isolating the true effect of observation history length.
- We provide an unsparing statistical audit assessing paired hypothesis tests, multiple-comparison corrections, active-region clustering, and forecast-window autocorrelation.

---

## II. Related Work

### A. Machine Learning from Physical SHARP Parameters
Following the release of the SDO/HMI SHARP data product [3], [4], Bobra and Couvidat [9] trained Support Vector Machines (SVMs) on 18 summary parameters, reporting True Skill Statistics (TSS) exceeding $0.75$. Barnes et al. [8] subsequently conducted a systematic comparison of multiple forecasting methods, concluding that while machine learning algorithms produce competitive probabilistic forecasts, operational skill typically plateaued around $\text{TSS} \approx 0.50 - 0.55$ when evaluated on strictly out-of-sample data. Nishizuka et al. [10], [11] developed the operational Deep Flare Net (DeFN) system, combining vector magnetogram parameters with ultraviolet irradiance features from SDO/AIA to achieve robust operational performance.

### B. Convolutional and Recurrent Deep Architectures
To bypass handcrafted feature engineering, researchers deployed 2D CNNs directly on magnetogram rasters [12], [15]. Huang et al. [12] trained deep CNNs on line-of-sight magnetograms, demonstrating that spatial feature extraction could capture complex active-region geometries. Recognizing that solar flares are dynamic phenomena preceded by continuous photospheric flux emergence, Chen et al. [13] introduced spatio-temporal modeling using CNN-LSTM networks. Liu et al. [14] evaluated sequential LSTM architectures on time series of SHARP parameters, confirming that temporal gradients over 24- to 48-hour windows improve flare detection.

### C. Physics-Guided Attention and Polarity Inversion Lines
Schrijver [21] identified that severe flaring activity is intensely concentrated along high-gradient Polarity Inversion Lines (PILs)—narrow boundaries separating strong positive and negative magnetic flux where magnetic shear and electric currents peak. Zheng et al. [16] incorporated physics-informed spatial attention to guide neural network focus toward localized active-region boundaries. However, systematic ablations isolating the exact statistical contribution of PIL-guided spatial attention in combination with temporal recurrence and physical feature fusion remain scarce.

---

## III. Dataset and Data Preprocessing

### A. Data Acquisition and Active-Region Tracking
Observational magnetograms were acquired from the SDO/HMI Level-1.5 `hmi.sharp_cea_720s` data series, which provides cylindrical equal-area (CEA) projected magnetograms of active regions at a 720-second cadence [2], [3]. We focus on the radial magnetic field component ($B_r$), which represents the outward physical magnetic flux perpendicular to the solar photosphere. To balance computational tractability with physical dynamic capture, observations are sampled at a **6-hour cadence** ($\Delta t = 6$h; 00:00, 06:00, 12:00, 18:00 UTC).
Across the three observation epochs, exactly 3,070 observational frames were acquired across 102 distinct active regions (reconciling with the initial planned scope of 3,003 observations). Crucially, this raw acquisition count of 3,070 observations must not be conflated with the count of eligible sequence samples, which depends on history length and boundary conditions.

### B. GOES Solar Flare Labeling and Event Reconciliation
Binary classification labels $y \in \{0, 1\}$ are assigned by cross-referencing active-region timestamps against the NOAA Space Weather Prediction Center (SWPC) GOES X-ray flare event catalog [5]. For an observation anchored at forecast issue time $t$, the label is defined as:

$$y = \begin{cases} 1, & \text{if at least one } M\text{- or } X\text{-class flare occurs in } (t, t + 24\text{h}] \\ 0, & \text{otherwise} \end{cases}$$

Flares of class $C$, $B$, or $A$ are categorized as non-flaring ($y=0$), focusing the binary objective strictly on severe space-weather events.
Cross-referencing the NOAA catalog reveals 58 physical flare events within the observation epochs. Of these, 8 flares occurred in active region HARP 3686, which is outside the active region manifest, yielding 50 manifest physical flares. For complete 72-hour histories ($T=12$), exactly 42 physical flares are represented, as 8 events occur within the initial 72 hours of active-region disk appearance before 12 consecutive 6-hour frames have accumulated; because synthetic zero-padding is strictly forbidden to preserve physical realism, these 8 events cannot form 72-hour sequences.

```
       History Window (24h, 48h, 72h)              Prediction Horizon (24h)
[ Frame 1 ] --- [ Frame 2 ] --- [ Frame T ] |------------------------------------|
    t-18h           t-12h            t      |     (t, t+24h]: Binary Flare Target|
                                            |       y = 1 if M/X flare occurs    |
```

### C. Leakage-Free Active-Region Disjoint and Chronological Splits
To guarantee complete isolation and prevent spatial or temporal leakage, the dataset is partitioned chronologically across three distinct epochs of Solar Cycle 24, enforcing zero active-region overlap ($\text{HARP}_{\text{train}} \cap \text{HARP}_{\text{val}} \cap \text{HARP}_{\text{test}} = \emptyset$):

- **Training Set (February 2011):** 20 active regions (HARP 355 to 394). For 24h history ($T=4$), contains 597 sequences (37 flare, 560 non-flare; 6.20% positive prevalence).
- **Validation Set (March 2012):** 40 active regions (HARP 1422 to 1510). For 24h history, contains 1,030 sequences (43 flare, 987 non-flare; 4.17% positive prevalence). Used exclusively for checkpoint loss monitoring and threshold tuning.
- **Testing Set (January 2014):** 42 active regions (HARP 3535 to 3685). For 24h history, contains 1,107 sequences (35 flare, 1,072 non-flare; 3.16% positive prevalence).
- **Common Anchor Test Subset:** A strict subset of the test partition containing 691 sequences that possess complete 72-hour observation histories (25 flare, 666 non-flare; 3.62% prevalence).

The complete dataset split statistics across all window durations are detailed in **Table I**.

### Table I: Dataset Composition and Active-Region Disjoint Split Statistics

| Partition | Date Range | Active Regions (HARP IDs) | Unique ARs | History ($T$) | Total Sequences | Non-Flare ($y=0$) | Flare ($y=1$) | Flare Prevalence (%) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Training (24h)** | 2011-02-01 to 2011-02-28 | 355 – 394 | 20 | 4 frames (24h) | 597 | 560 | 37 | 6.20% |
| **Training (48h)** | 2011-02-02 to 2011-02-28 | 355 – 394 | 20 | 8 frames (48h) | 517 | 480 | 37 | 7.16% |
| **Training (72h)** | 2011-02-03 to 2011-02-28 | 355 – 394 | 20 | 12 frames (72h) | 437 | 400 | 37 | 8.47% |
| **Validation (24h)** | 2012-03-01 to 2012-03-28 | 1422 – 1510 | 40 | 4 frames (24h) | 1,030 | 987 | 43 | 4.17% |
| **Validation (48h)** | 2012-03-02 to 2012-03-28 | 1422 – 1510 | 40 | 8 frames (48h) | 870 | 831 | 39 | 4.48% |
| **Validation (72h)** | 2012-03-03 to 2012-03-28 | 1422 – 1510 | 40 | 12 frames (72h) | 710 | 676 | 34 | 4.79% |
| **Full Test (24h)** | 2014-01-01 to 2014-01-28 | 3535 – 3685 | 42 | 4 frames (24h) | 1,107 | 1,072 | 35 | 3.16% |
| **Full Test (48h)** | 2014-01-02 to 2014-01-28 | 3535 – 3685 | 42 | 8 frames (48h) | 899 | 869 | 30 | 3.34% |
| **Full Test (72h)** | 2014-01-03 to 2014-01-28 | 3535 – 3685 | 42 | 12 frames (72h) | 691 | 666 | 25 | 3.62% |
| **Common Anchor Test** | 2014-01-03 to 2014-01-28 | 3535 – 3685 | 42 | Sliced per window | 691 | 666 | 25 | 3.62% |

### D. Image Resampling and Flux Conservation
Full-resolution active region cutouts are resized to a uniform spatial resolution of $64 \times 64$ pixels using area-weighted local pooling to preserve gross magnetic flux density. To prevent outlier magnetic sensor saturation while preserving physical field morphology, pixel values are normalized via linear scaling:

$$\tilde{B}_r = \text{clip}\left(\frac{B_r}{1000.0}, \; -2.0, \; 2.0\right) \in [-2.0, +2.0]$$

Physical analysis of the raw SDO/HMI data reveals that only $0.0149\%$ of active-region pixels exceed $\pm 2000$ Gauss, ensuring that flux structures across $99.985\%$ of the active region remain unclipped.

---

## IV. Proposed CNN-BiLSTM Architecture

The end-to-end forecasting pipeline, illustrated in **Figure 1**, processes sequential magnetograms, physical magnetic parameters, and spatial attention masks through four modular stages.

![Figure 1: Overall Architecture Pipeline](file:///home/lildosa/Project/Miniproject/figures/phase12/fig1_overall_architecture.png)

### A. Frame-Level 4-Block CNN Encoder
Each magnetogram frame $\mathbf{X}_i \in \mathbb{R}^{1 \times 64 \times 64}$ ($i = 0, \dots, T-1$) is independently processed by a weight-shared 4-block 2D convolutional encoder:
- **Block 1:** $\text{Conv2d}(1 \rightarrow 32, 3 \times 3, \text{pad}=1) \rightarrow \text{BatchNorm2d} \rightarrow \text{ReLU} \rightarrow \text{MaxPool2d}(2) \implies \mathbb{R}^{32 \times 32 \times 32}$
- **Block 2:** $\text{Conv2d}(32 \rightarrow 64, 3 \times 3, \text{pad}=1) \rightarrow \text{BatchNorm2d} \rightarrow \text{ReLU} \rightarrow \text{MaxPool2d}(2) \implies \mathbb{R}^{64 \times 16 \times 16}$
- **Block 3:** $\text{Conv2d}(64 \rightarrow 128, 3 \times 3, \text{pad}=1) \rightarrow \text{BatchNorm2d} \rightarrow \text{ReLU} \rightarrow \text{MaxPool2d}(2) \implies \mathbb{R}^{128 \times 8 \times 8}$
- **Block 4:** $\text{Conv2d}(128 \rightarrow 128, 3 \times 3, \text{pad}=1) \rightarrow \text{BatchNorm2d} \rightarrow \text{ReLU} \rightarrow \text{MaxPool2d}(2) \implies \mathbb{R}^{128 \times 4 \times 4}$

Global spatial pooling and projection follow:

$$\mathbf{x}_i = \mathbf{W}_{\text{fc}} \left( \text{AdaptiveAvgPool2d}(\mathbf{F}_i) \right) \in \mathbb{R}^{128}$$

### B. Bidirectional LSTM Sequence Modeling
The sequence of frame embeddings $(\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{T-1})$ is ingested by a Bidirectional LSTM with hidden state dimension $d_h = 64$ per direction. The forward LSTM processes sequences in chronological order ($t_0 \rightarrow t_{T-1}$), updating hidden states $\overrightarrow{\mathbf{h}}_i$. Concurrently, the backward LSTM processes sequences in reverse chronological order ($t_{T-1} \rightarrow t_0$), updating $\overleftarrow{\mathbf{h}}_i$:

$$\overrightarrow{\mathbf{h}}_i = \text{LSTM}_{\text{fwd}}(\mathbf{x}_i, \overrightarrow{\mathbf{h}}_{i-1}), \quad \overleftarrow{\mathbf{h}}_i = \text{LSTM}_{\text{bwd}}(\mathbf{x}_i, \overleftarrow{\mathbf{h}}_{i+1})$$

As illustrated in **Figure 2**, terminal temporal representation extraction concatenates the forward terminal state at the final observed frame ($i = T-1$) with the backward terminal state at the initial frame ($i = 0$):

$$\mathbf{z}_{\text{seq}} = \left[ \overrightarrow{\mathbf{h}}_{T-1} \; ; \; \overleftarrow{\mathbf{h}}_0 \right] \in \mathbb{R}^{128}$$

This design guarantees that the representation simultaneously captures the terminal cumulative state and the retrospective temporal gradient across the full observation history.

![Figure 2: Temporal Processing Diagram](file:///home/lildosa/Project/Miniproject/figures/phase12/fig2_temporal_processing.png)

---

## V. Multimodal SHARP Feature Fusion

While deep convolutional features capture spatial morphology, physical magnetic parameters aggregate volumetric magnetic field integrals across the entire 3D active region. We incorporate the **18 physical SHARP parameters** extracted at terminal forecast time $t$ [4]:

```
USFLUX, MEANPOT, TOTUSJH, TOTUSJZ, SAVNCPP, SHRGT45, R_VALUE, AREA_ACR,
MEANSHR, MEANGAM, MEANGBT, MEANGBZ, MEANGBH, MEANJZH, TOTPOT, ABSNJZH,
EPSX, EPSY
```

As depicted in **Figure 3**, these parameters $\mathbf{s} \in \mathbb{R}^{18}$ are standardized using sample means and standard deviations computed strictly on the training partition:

$$\hat{\mathbf{s}} = \frac{\mathbf{s} - \boldsymbol{\mu}_{\text{train}}}{\boldsymbol{\sigma}_{\text{train}} + \epsilon}$$

The standardized vector is linearly projected into a compact physical latent space and fused with the sequential image representation via concatenation:

$$\mathbf{z}_{\text{sharp}} = \text{ReLU}(\mathbf{W}_s \hat{\mathbf{s}} + \mathbf{b}_s) \in \mathbb{R}^{32}$$

$$\mathbf{z}_{\text{fused}} = \left[ \mathbf{z}_{\text{seq}} \; ; \; \mathbf{z}_{\text{sharp}} \right] \in \mathbb{R}^{160}$$

For baseline models without SHARP fusion (Variants A and B), $\mathbf{z}_{\text{fused}} = \mathbf{z}_{\text{seq}} \in \mathbb{R}^{128}$.

![Figure 3: SHARP Feature Fusion Diagram](file:///home/lildosa/Project/Miniproject/figures/phase12/fig3_sharp_fusion.png)

---

## VI. PIL-Guided Spatial Attention

Magnetic reconnection is physically driven by extreme magnetic shear along Polarity Inversion Lines (PILs) separating strong positive and negative magnetic flux [21]. Following Schrijver [21], binary PIL masks $\mathbf{M}_{\text{PIL}} \in \{0, 1\}^{64 \times 64}$ are algorithmically derived from the Level-1.5 magnetogram:
1. High-field positive and negative regions are thresholded at $B_r \ge +150$G and $B_r \le -150$G.
2. Binary morphological dilation identifies adjacent opposite-polarity interfaces.
3. The spatial intersection defines the PIL mask $\mathbf{M}_{\text{PIL}}$.

As shown in **Figure 4**, the binary mask is downsampled to match the spatial resolution of Block 4 ($4 \times 4$) and passed through a convolutional gating network:

$$\boldsymbol{\alpha} = \sigma\left( \text{Conv2d}(\mathbf{M}_{\text{PIL}}, 3 \times 3) \right) \in [0, 1]^{128 \times 4 \times 4}$$

$$\mathbf{F}_{\text{mod}} = \mathbf{F}_4 \odot \boldsymbol{\alpha} + \mathbf{F}_4$$

Residual addition ensures that non-PIL spatial features are preserved while gradient updates along magnetic neutral lines are emphasized.

![Figure 4: Algorithmic Polarity Inversion Line (PIL) Mask Extraction from SDO/HMI Level-1.5 $B_r$ Magnetogram (HARP 3563). Note: Panels illustrate the algorithmic morphological spatial prior $\mathbf{M}_{\text{PIL}}$ derived from physical flux thresholds, not internal post-training learned gating activations $\boldsymbol{\alpha}$.](file:///home/lildosa/Project/Miniproject/figures/phase12/fig4_pil_attention.png)

---

## VII. Experimental Setup and Evaluation Protocol

### A. Architectural Ablation Matrix
To isolate individual inductive biases, four variants are evaluated under identical training procedures:
- **Variant A (Baseline CNN):** Single static magnetogram at issue time $t$ ($T=1$ frame).
- **Variant B (CNN-BiLSTM):** 4-frame temporal sequence (24h history, $\Delta t = 6$h).
- **Variant C (+ SHARP Fusion):** 4-frame CNN-BiLSTM with 18 physical SHARP parameters.
- **Variant D (+ PIL Attention):** Complete architecture with PIL spatial attention, BiLSTM, and SHARP fusion.
- **Variants D_48h & D_72h:** Variant D evaluated across 8 frames (48h) and 12 frames (72h) history.

Parameter counts and architectural ablation performance on the full eligible test set are summarized in **Table II**.

### Table II: Architectural Ablation Performance (Full Eligible Test Set, Mean $\pm$ Std across 5 Seeds)

| Variant | Components | Window ($T$) | Parameters | TSS | HSS | Recall | Precision | FAR (Ratio) | FPR (Rate) | PR-AUC | ROC-AUC |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A** | Single-Frame CNN ($t$) | 24h (1) | 257,601 | 0.588 ± 0.055 | 0.160 ± 0.064 | 0.794 ± 0.037 | 0.120 ± 0.041 | 0.880 ± 0.041 | 0.207 ± 0.064 | 0.255 ± 0.039 | 0.882 ± 0.010 |
| **B** | CNN + BiLSTM | 24h (4) | 356,929 | 0.634 ± 0.046 | 0.219 ± 0.023 | 0.771 ± 0.067 | 0.157 ± 0.017 | 0.843 ± 0.017 | 0.138 ± 0.027 | 0.333 ± 0.064 | 0.899 ± 0.022 |
| **C** | CNN + BiLSTM + SHARP Fusion | 24h (4) | 357,569 | 0.659 ± 0.041 | 0.241 ± 0.047 | 0.789 ± 0.066 | 0.172 ± 0.036 | 0.828 ± 0.036 | 0.130 ± 0.037 | 0.454 ± 0.039 | 0.888 ± 0.051 |
| **D** | CNN + PIL Attn + BiLSTM + SHARP | 24h (4) | 358,849 | 0.656 ± 0.016 | 0.252 ± 0.105 | 0.789 ± 0.048 | 0.186 ± 0.087 | 0.814 ± 0.087 | 0.133 ± 0.054 | 0.451 ± 0.047 | 0.908 ± 0.020 |
| **D_48h** | CNN + PIL Attn + BiLSTM + SHARP | 48h (8) | 358,849 | 0.569 ± 0.049 | 0.168 ± 0.058 | 0.767 ± 0.024 | 0.127 ± 0.037 | 0.873 ± 0.037 | 0.198 ± 0.071 | 0.425 ± 0.038 | 0.887 ± 0.020 |
| **D_72h** | CNN + PIL Attn + BiLSTM + SHARP | 72h (12) | 358,849 | 0.585 ± 0.097 | 0.221 ± 0.111 | 0.752 ± 0.104 | 0.169 ± 0.080 | 0.831 ± 0.080 | 0.167 ± 0.083 | 0.369 ± 0.035 | 0.860 ± 0.074 |

### B. Training Procedure & Loss Weighting
Due to the severe class imbalance ($\sim 6.2\%$ positive in training), models are trained using Weighted Binary Cross-Entropy Loss:

$$\mathcal{L} = -\frac{1}{N} \sum_{k=1}^N \left[ w \cdot y_k \log(\hat{p}_k) + (1 - y_k) \log(1 - \hat{p}_k) \right], \quad w = \frac{N_{\text{neg}}}{N_{\text{pos}}}$$

For the 24h training partition ($N_{\text{pos}}=37, N_{\text{neg}}=560$), $w = 15.135$. Models are optimized using Adam ($\text{lr} = 3 \times 10^{-4}$, batch size 32) for 15 epochs. Model checkpoints are saved exclusively at the epoch of lowest validation loss.

### C. Validation Threshold Optimization
Operational forecasting requires mapping continuous probabilities $\hat{p} \in [0, 1]$ to binary decisions $\hat{y} \in \{0, 1\}$ via a decision threshold $\tau$. Evaluating test sets across an arbitrary default threshold ($\tau = 0.5$) under severe class imbalance leads to massive false-alarm distortion. We optimize $\tau$ by sweeping $\tau \in [0.05, 0.95]$ in increments of $0.01$ exclusively on the validation set to maximize validation TSS:

$$\tau^* = \arg\max_{\tau} \text{TSS}_{\text{val}}(\tau)$$

Once determined, $\tau^*$ is strictly frozen and applied directly to the unseen test partitions.

---

## VIII. Results and Discussion

All results reflect 30 independent runs (6 configurations $\times$ 5 seeds: seeds 0 to 4). Results are reported as $\text{Mean} \pm \text{Std}$ alongside 95% confidence intervals constructed using Student's $t$-distribution critical value with 4 degrees of freedom ($t_{0.025, 4} = 2.776$).

![Figure 5: Architectural Ablation Performance](file:///home/lildosa/Project/Miniproject/figures/phase12/fig5_ablation_performance.png)

### A. RQ1: Temporal BiLSTM vs. Single-Frame CNN
Comparing Variant B against Variant A on the full test set (**Table II** and **Figure 5**):
- **False Positive Suppression:** Integrating temporal sequences via BiLSTM reduces the False Positive Rate (FPR) from $0.207 \pm 0.064$ to $0.138 \pm 0.027$ (a $33.3\%$ relative reduction in false alarms), while maintaining comparable recall ($0.771$ vs. $0.794$).
- **PR-AUC Improvement:** PR-AUC increases from $0.255 \pm 0.039$ to $0.333 \pm 0.064$ (mean gain $\Delta = +0.0776$, paired $t = 2.876$, $p = 0.0452$). This improvement is statistically significant under unadjusted $\alpha = 0.05$ (**Table IV**), though marginal when evaluated under a two-hypothesis Bonferroni family-wise threshold ($\alpha_{\text{Bonf}} = 0.025$).
- **TSS Effect:** Mean TSS increases from $0.588 \pm 0.055$ to $0.634 \pm 0.046$ ($\Delta = +0.0462$). However, paired hypothesis testing yields $p = 0.3393$, which does not achieve statistical significance.

*Interpretation:* The BiLSTM allows the model to differentiate between magnetically stressed regions that are actively shearing and emerging versus those that are stable or decaying, dramatically suppressing false alarms.

### Table IV: Paired Statistical Significance Tests Across Seeds ($N=5$, df = 4)

| Research Question & Comparison | Metric | Eval Set | Mean Difference ($\mu_1 - \mu_2$) | Paired $t$-stat | Unadjusted $p$-value ($t$-test) | Bonferroni Adjusted $p$-value | Wilcoxon Stat ($W$) | Wilcoxon $p$-value | Significant at $\alpha=0.05$? |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **RQ1: B_24h vs. A_24h** | TSS | Full Test | +0.0462 | 1.0841 | 0.3393 | 0.6786 | 4.0 | 0.4375 | **No** |
| **RQ1: B_24h vs. A_24h** | PR-AUC | Full Test | +0.0776 | 2.8757 | **0.0452** | 0.0904 | 0.0 | **0.0625** | **Yes (Unadj.) / No (Bonf.)** |
| **RQ2: C_24h vs. B_24h** | TSS | Full Test | +0.0248 | 0.6893 | 0.5285 | 1.0000 | 5.0 | 0.6250 | **No** |
| **RQ2: C_24h vs. B_24h** | PR-AUC | Full Test | +0.1214 | 2.8726 | **0.0454** | 0.0908 | 0.0 | **0.0625** | **Yes (Unadj.) / No (Bonf.)** |
| **RQ3: D_24h vs. C_24h** | TSS | Full Test | -0.0030 | -0.1802 | 0.8658 | 1.0000 | 7.0 | 1.0000 | **No** |
| **RQ3: D_24h vs. C_24h** | PR-AUC | Full Test | -0.0029 | -0.1005 | 0.9248 | 1.0000 | 6.0 | 0.8125 | **No** |
| **RQ4: D_24h vs. D_48h** | TSS | Common (691) | +0.0643 | 2.3270 | 0.0805 | 0.2415 | 1.0 | 0.1250 | **No (Marginal Trend, $p=0.08$)** |
| **RQ4: D_24h vs. D_72h** | TSS | Common (691) | +0.0176 | 0.4455 | 0.6790 | 1.0000 | 6.0 | 0.8125 | **No** |
| **RQ4: D_48h vs. D_72h** | TSS | Common (691) | -0.0467 | -0.7337 | 0.5038 | 1.0000 | 6.0 | 0.8125 | **No** |

### B. RQ2: Physical SHARP Feature Fusion
Comparing Variant C against Variant B:
- **Precision-Recall Enhancement:** Fusing 18 physical SHARP parameters drives a massive increase in PR-AUC from $0.333 \pm 0.064$ to $0.454 \pm 0.039$ ($\Delta = +0.1214$, paired $t = 2.873$, $p = 0.0454$, significant under unadjusted $\alpha = 0.05$).
- **Skill Scores:** Mean TSS reaches $0.659 \pm 0.041$, and HSS rises to $0.241 \pm 0.047$. However, the incremental TSS gain over Variant B ($\Delta = +0.0248$, $p = 0.5285$) is not statistically significant.

*Interpretation:* Physical magnetic quantities (e.g., total unsigned flux and vertical current helicity) provide global energetic scale constraints that rasters alone struggle to resolve at $64 \times 64$ resolution. This provides superior probability calibration across the full classification curve.

### C. RQ3: PIL-Guided Spatial Attention
Comparing Variant D against Variant C:
- **Variance Regularization:** Variant D achieves the lowest cross-seed dispersion of any tested model. The standard deviation on TSS drops by **61%**, from $\pm 0.0406$ in Variant C to $\pm 0.0158$ in Variant D ($95\% \text{ CI: } [0.636, 0.675]$).
- **Peak Precision:** Variant D attains the highest mean precision ($0.186 \pm 0.087$) and lowest False Alarm Ratio ($0.814$).
- **Skill Score Parity:** Mean TSS ($0.656 \pm 0.016$) and PR-AUC ($0.451 \pm 0.047$) are virtually identical to Variant C ($p = 0.8658$ and $p = 0.9248$).

*Interpretation:* PIL spatial attention acts as an effective inductive prior that stabilizes model optimization across random seeds, but does not provide additional discriminative ceiling over global SHARP fusion.

### D. RQ4: Temporal History Window Duration
To eliminate sample selection bias, observation window durations are compared on the exact same **691-sample common anchor test set** (**Table III** and **Figure 6**).

### Table III: Controlled Common-Subset History-Window Comparison (691 Anchor Samples)

| Experiment | Variant | Window ($T$) | Common TSS (Mean ± Std) | 95% Confidence Interval (TSS) | Common HSS (Mean ± Std) | Common PR-AUC (Mean ± Std) | Common ROC-AUC (Mean ± Std) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A_24h** | A | 24h (1) | 0.520 ± 0.060 | [0.446, 0.594] | 0.143 ± 0.051 | 0.197 ± 0.031 | 0.855 ± 0.013 |
| **B_24h** | B | 24h (4) | 0.573 ± 0.043 | [0.520, 0.626] | 0.189 ± 0.025 | 0.330 ± 0.074 | 0.883 ± 0.022 |
| **C_24h** | C | 24h (4) | 0.590 ± 0.065 | [0.510, 0.671] | 0.206 ± 0.039 | 0.420 ± 0.042 | 0.864 ± 0.068 |
| **D_24h** | D | 24h (4) | **0.602 ± 0.025** | **[0.571, 0.633]** | **0.233 ± 0.111** | 0.421 ± 0.082 | **0.891 ± 0.022** |
| **D_48h** | D | 48h (8) | 0.538 ± 0.047 | [0.479, 0.597] | 0.154 ± 0.052 | **0.424 ± 0.059** | 0.885 ± 0.021 |
| **D_72h** | D | 72h (12) | 0.585 ± 0.097 | [0.464, 0.705] | 0.221 ± 0.111 | 0.369 ± 0.035 | 0.860 ± 0.074 |

![Figure 6: History Window Duration Comparison](file:///home/lildosa/Project/Miniproject/figures/phase12/fig6_history_window.png)

- **24h History is Optimal:** Variant D evaluated with 24-hour history ($T=4$) achieves the highest overall skill ($\text{TSS} = 0.602 \pm 0.025$, $\text{HSS} = 0.233 \pm 0.111$).
- **48h History Degradation:** Extending history to 48 hours ($T=8$) decreases TSS to $0.538 \pm 0.047$ and HSS to $0.154 \pm 0.052$ ($\Delta = -0.0643$, paired $t = 2.327$, $p = 0.0805$, showing a strong marginal trend toward 24h superiority).
- **72h History Variance:** 72-hour history ($T=12$) yields $\text{TSS} = 0.585 \pm 0.097$, but cross-seed variance nearly quadruples compared to 24h ($\pm 0.097$ vs. $\pm 0.025$).

*Data Trade-off Mechanics:* Requiring 72 hours of uninterrupted sequence continuity eliminates active regions that emerged recently or rotated over the East limb within 3 days. Consequently, the eligible training dataset shrinks from **597 samples** (24h) down to **437 samples** (72h)—a **26.8% loss in training data**. Under constrained sample regimes, longer sequences dilute temporal focus and destabilize optimization without improving predictive skill.

### E. Confusion Matrix Analysis
Mean test-set confusion matrices across all 5 seeds are illustrated in **Figure 7**. Across the 1,107 test instances, Variant A produces an average of 221 false alarms. Variant B suppresses false alarms to 147 ($33.5\%$ reduction), and Variant D further reduces false alarms to 142 while preserving 28 out of 35 true flare detections.

![Figure 7: Confusion Matrices Comparison](file:///home/lildosa/Project/Miniproject/figures/phase12/fig7_confusion_matrices.png)

---

## IX. Limitations and Statistical Boundaries

To maintain scientific honesty, several fundamental limitations of this experimental campaign must be explicitly detailed:

1. **Active-Region Clustering of Flare Events:**
   - In the common test partition (691 samples from 42 active regions), exactly **4 active regions produce all 25 positive flare events**.
   - A single hyper-flaring active region—**HARP 3563**—accounts for **15 out of the 25 positive test instances (60.0%)**.
   - Consequently, test recall and TSS are heavily dominated by the model's classification accuracy on HARP 3563.
2. **Forecast Window Autocorrelation:**
   - Because observations are sampled at 6-hour cadence with a 24-hour prediction horizon, consecutive observations from the same active region share **18 hours (75%)** of their forecast verification window.
   - Test instances are not independent identically distributed ($i.i.d.$); standard error estimates treating samples as independent underestimate population uncertainty.
3. **Seed Variance vs. Population Variance:**
   - The reported standard deviations across seeds ($\pm 0.016$ to $\pm 0.097$) quantify **algorithmic optimization variance** (stochastic weight initialization and mini-batch sequence ordering on the same hardware), **not** the sampling variance of solar flare populations across different solar cycles.
4. **Multiple-Comparison Corrections:**
   - While PR-AUC improvements for RQ1 ($p = 0.0452$) and RQ2 ($p = 0.0454$) achieve unadjusted statistical significance at $\alpha = 0.05$, a Bonferroni adjustment for two primary comparisons sets the significance threshold at $\alpha_{\text{Bonf}} = 0.025$. Under this conservative threshold, neither comparison achieves formal family-wise significance (**Table IV**).
5. **Image Downsampling:**
   - Downsampling magnetograms to $64 \times 64$ pixels enables fast multi-seed experimentation but discards fine-scale magnetic morphology ($< 4''$), which may explain why explicit PIL spatial attention did not increase mean TSS over global SHARP fusion.

---

## X. Conclusion

This paper presented an empirical investigation of a CNN-BiLSTM architecture incorporating physical SHARP parameter fusion and PIL spatial attention for 24-hour solar flare forecasting. Through 30 independently audited runs evaluated on authentic SDO/HMI Level-1.5 magnetograms under strict chronological and active-region disjoint splits, we demonstrated:
- Temporal BiLSTM modeling suppresses false positive detections by 33.3% and significantly improves PR-AUC ($0.255 \rightarrow 0.333, p = 0.045$).
- Multimodal SHARP feature fusion provides a substantial boost in precision-recall discrimination, elevating PR-AUC to $0.454 \pm 0.039$ ($p = 0.045$).
- Polarity Inversion Line attention regularizes cross-seed optimization, reducing standard deviation by 61%, though it does not improve mean TSS over global SHARP fusion.
- Evaluating observation history durations on an identical 691-sample test anchor reveals that a 24-hour history window is optimal ($\text{TSS} = 0.602$), whereas longer windows suffer from severe training sample attrition.

These findings underscore the necessity of leak-free chronological partitioning, multi-seed reporting, and rigorous statistical hypothesis testing in operational space weather forecasting.

---

## XI. References

- [1] W. D. Pesnell, B. J. Thompson, and P. C. Chamberlin, "The Solar Dynamics Observatory (SDO)," *Solar Physics*, vol. 275, no. 1–2, pp. 3–15, Jan. 2012. DOI: 10.1007/s11207-011-9841-3.
- [2] P. H. Scherrer et al., "The Helioseismic and Magnetic Imager (HMI) Investigation for the Solar Dynamics Observatory (SDO)," *Solar Physics*, vol. 275, no. 1–2, pp. 207–227, Jan. 2012. DOI: 10.1007/s11207-011-9834-2.
- [3] J. T. Hoeksema et al., "The Helioseismic and Magnetic Imager (HMI) Vector Magnetic Field Pipeline: SHARPs – Space-Weather HMI Active Region Patches," *Solar Physics*, vol. 289, no. 9, pp. 3483–3530, Sep. 2014. DOI: 10.1007/s11207-014-0516-8.
- [4] M. G. Bobra et al., "The Helioseismic and Magnetic Imager (HMI) Vector Magnetic Field Pipeline: SHARPs – Data Products and Inversions," *Solar Physics*, vol. 289, no. 9, pp. 3549–3578, Sep. 2014. DOI: 10.1007/s11207-014-0529-3.
- [5] H. A. Garcia, "Temperature and Emission Measure from GOES Soft X-ray Observations," *Solar Physics*, vol. 152, no. 2, pp. 305–329, Jul. 1994. DOI: 10.1007/BF01473194.
- [6] K. D. Leka and G. Barnes, "Photospheric Magnetic Field Properties of Flaring versus Flare-Quiet Active Regions. IV. A Study of Photospheric Properties," *The Astrophysical Journal*, vol. 656, no. 2, pp. 1173–1186, Feb. 2007. DOI: 10.1086/510282.
- [7] D. S. Bloomfield, P. A. Higgins, R. T. J. McAteer, and P. T. Gallagher, "Toward Reliable Photospheric Flare Prediction: Methods and Performance," *The Astrophysical Journal Letters*, vol. 747, no. 2, p. L41, Mar. 2012. DOI: 10.1088/2041-8205/747/2/L41.
- [8] G. Barnes et al., "A Comparison of Flare Forecasting Methods. I. Results from the 'All-Clear' Workshop," *The Astrophysical Journal*, vol. 829, no. 2, p. 89, Oct. 2016. DOI: 10.3847/0004-637X/829/2/89.
- [9] M. G. Bobra and S. Couvidat, "Solar Flare Prediction Using SDO/HMI Vector Magnetic Field Data with a Machine-Learning Algorithm," *The Astrophysical Journal*, vol. 798, no. 2, p. 135, Jan. 2015. DOI: 10.1088/0004-637X/798/2/135.
- [10] N. Nishizuka, K. Sugiura, Y. Kubo, M. Den, S. Watari, and M. Ishii, "Solar Flare Prediction Model with Three Machine-learning Algorithms Using Ultraviolet Radiation and Vector Magnetograms," *The Astrophysical Journal*, vol. 835, no. 2, p. 156, Feb. 2017. DOI: 10.3847/1538-4357/835/2/156.
- [11] N. Nishizuka, K. Sugiura, Y. Kubo, M. Den, and M. Ishii, "Deep Flare Net (DeFN) Model for Solar Flare Prediction," *The Astrophysical Journal*, vol. 858, no. 2, p. 113, May 2018. DOI: 10.3847/1538-4357/aab9a7.
- [12] X. Huang, H. Wang, L. Xu, J. Liu, R. Li, and X. Dai, "Deep Learning Based Solar Flare Forecasting Model. I. Results for Comprehensive Feature Extraction," *The Astrophysical Journal*, vol. 856, no. 1, p. 7, Mar. 2018. DOI: 10.3847/1538-4357/aab153.
- [13] Y. Chen et al., "Identifying Solar Flare Precursors Using Time Series of SDO/HMI Images and Deep Learning," *Space Weather*, vol. 17, no. 10, pp. 1404–1426, Oct. 2019. DOI: 10.1029/2019SW002214.
- [14] H. Liu, C. Liu, J. T. L. Wang, and H. Wang, "Predicting Solar Flares Using a Long Short-term Memory Network," *The Astrophysical Journal*, vol. 877, no. 2, p. 121, Jun. 2019. DOI: 10.3847/1538-4357/ab1b3c.
- [15] J. T. L. Wang, C. Liu, X. Huang, Y. Xu, and H. Wang, "Solar Flare Forecasting Using Deep Learning: A Survey," *Frontiers in Astronomy and Space Sciences*, vol. 7, p. 578603, Nov. 2020. DOI: 10.3389/fspas.2020.578603.
- [16] Y. Zheng, P. Zhang, C. Liu, and J. T. L. Wang, "A Deep Learning Model for Solar Flare Forecasting Using Physics-Informed Attention," *IEEE Transactions on Geoscience and Remote Sensing*, vol. 61, pp. 1–11, Jun. 2023. DOI: 10.1109/TGRS.2023.3289012.
- [17] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, Nov. 1998. DOI: 10.1109/5.726791.
- [18] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, Nov. 1997. DOI: 10.1162/neco.1997.9.8.1735.
- [19] M. Schuster and K. K. Paliwal, "Bidirectional recurrent neural networks," *IEEE Transactions on Signal Processing*, vol. 45, no. 11, pp. 2673–2681, Nov. 1997. DOI: 10.1109/78.650093.
- [20] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional Block Attention Module," in *Proceedings of the European Conference on Computer Vision (ECCV)*, Sep. 2018, pp. 3–19. DOI: 10.1007/978-3-030-01234-2_1.
- [21] C. J. Schrijver, "A Characteristic Magnetic Field Pattern Associated with Large Solar Flares," *The Astrophysical Journal Letters*, vol. 655, no. 2, pp. L117–L120, Feb. 2007. DOI: 10.1086/511857.
