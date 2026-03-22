# Statistical Description: YouTube Opinion Dataset (Dataset 60)

**Reference**: Morency, Mihalcea, Doshi (2011). *Towards Multimodal Sentiment Analysis: Harvesting Opinions from the Web.* ICMI 2011.


## 1. Dataset Overview

- **Total Videos**: 47
- **Total Utterances**: 611
- **Speakers**: 20 Female, 27 Male
- **Age Range**: 14–60 (Mean: 36.1, Std: 11.5)
- **Video Sentiment Distribution**: Positive=13, Neutral=22, Negative=12
- **Utterances per Video**: Mean=13.0, Median=13, Std=0.0, Range=[13, 13]
- **Utterance Duration (sec)**: Mean=5.75, Median=5.74, Std=0.99
- **Utterance Sentiment Distribution**: Positive=317, Negative=241, Neutral=53

### 1.1 Video-Level Summary Table

| Video ID   | Gender   | Age    | Sentiment  | #Utts    |
| ---------- | -------- | ------ | ---------- | -------- |
| YT001      | Female   | 28     | Positive   | 13       |
| YT002      | Male     | 35     | Neutral    | 13       |
| YT003      | Female   | 22     | Positive   | 13       |
| YT004      | Male     | 41     | Negative   | 13       |
| YT005      | Female   | 19     | Positive   | 13       |
| YT006      | Male     | 30     | Negative   | 13       |
| YT007      | Female   | 45     | Positive   | 13       |
| YT008      | Male     | 26     | Negative   | 13       |
| YT009      | Female   | 33     | Positive   | 13       |
| YT010      | Male     | 48     | Neutral    | 13       |
*(Showing first 10 of 47 videos)*

## 2. Text Modality Statistics


### 2.1 Character-Level Statistics

- **Total Characters** (all utterances): 44,297
- **Characters per Utterance**: Mean=71.5, Median=72, Std=4.3
- **Unique Characters**: 28

**Top 15 Character Frequencies:**
| Character  | Count      | Frequency% |
| ---------- | ---------- | ---------- |
| ' '        | 7618       | 17.20%     |
| e          | 4396       | 9.92%      |
| t          | 3231       | 7.29%      |
| i          | 3110       | 7.02%      |
| a          | 2843       | 6.42%      |
| o          | 2404       | 5.43%      |
| s          | 2233       | 5.04%      |
| n          | 2146       | 4.84%      |
| r          | 2121       | 4.79%      |
| l          | 2071       | 4.68%      |
| h          | 1542       | 3.48%      |
| d          | 1488       | 3.36%      |
| u          | 1245       | 2.81%      |
| y          | 1197       | 2.70%      |
| c          | 1171       | 2.64%      |

### 2.2 Word-Level Statistics

- **Total Words**: 7,619
- **Vocabulary Size** (unique words): 562
- **Words per Utterance**: Mean=12.5, Median=12, Std=1.5
- **Type-Token Ratio**: 0.0738

**Top 20 Word Frequencies:**
| Word            | Count    | Frequency% |
| --------------- | -------- | ---------- |
| the             | 332      | 4.36%      |
| and             | 320      | 4.20%      |
| i               | 286      | 3.75%      |
| it              | 276      | 3.62%      |
| is              | 253      | 3.32%      |
| this            | 154      | 2.02%      |
| a               | 130      | 1.71%      |
| product         | 94       | 1.23%      |
| but             | 87       | 1.14%      |
| absolutely      | 84       | 1.10%      |
| my              | 81       | 1.06%      |
| all             | 73       | 0.96%      |
| of              | 70       | 0.92%      |
| for             | 70       | 0.92%      |
| in              | 70       | 0.92%      |
| to              | 67       | 0.88%      |
| has             | 66       | 0.87%      |
| have            | 62       | 0.81%      |
| completely      | 60       | 0.79%      |
| am              | 58       | 0.76%      |

### 2.3 TF-IDF Analysis


**TF-IDF Scores (Top 5 terms per utterance, first 5 utterances):**
  Utt 1: wow=0.370, factor=0.370, lacks=0.309, functional=0.276, reliable=0.276
  Utt 2: lovely=0.361, quickly=0.361, issues=0.361, packaging=0.309, no=0.285
  Utt 3: instruction=0.437, manual=0.437, considerably=0.437, clearer=0.437, managed=0.437
  Utt 4: fantastic=0.351, thrilled=0.351, short=0.315, experience=0.263, nothing=0.248
  Utt 5: divine=0.343, uplifts=0.343, mood=0.343, beautifully=0.343, morning=0.343

**Average TF-IDF (top discriminative words by sentiment):**
  Positive: might=0.578, team=0.514, helpful=0.514, responsive=0.514, professional=0.514, designed=0.503, thoughtful=0.503, build=0.483, feels=0.483, worth=0.481
  Negative: might=0.578, contacted=0.532, repeatedly=0.532, ignored=0.532, ten=0.520, cheaper=0.520, perform=0.520, dramatically=0.520, dangerous=0.520, recalled=0.520
  Neutral: might=0.578, design=0.437, being=0.437, remotely=0.437, creative=0.437, occasionally=0.409, when=0.409, needed=0.409, serves=0.409, purpose=0.409

### 2.4 Sentence-Level Statistics

- **Sentence (Utterance) Count**: 611
- **Sentence Length (words)**: Mean=12.47, Median=12, Std=1.45
- **Total Syllables**: 11,778
- **Average Syllables per Word**: 1.55
- **Flesch Reading Ease Score**: 63.40
  → Interpretation: Standard / easily understood

### 2.5 Document-Level Statistics

- **Documents (Videos)**: 47
- **Document Length (words)**: Mean=162.1, Median=164, Std=5.6, Range=[150, 171]

**Topic Distribution:**
| Topic                | Count    | Percentage |
| -------------------- | -------- | ---------- |
| Opinion              | 23       | 48.9%      |
| Product Review       | 18       | 38.3%      |
| Camera Review        | 3        | 6.4%       |
| Cosmetics Review     | 3        | 6.4%       |

### 2.6 Cosine Similarity Between Utterances


**Pairwise Cosine Similarity Matrix (first 10 utterances):**
|      | U1     | U2     | U3     | U4     | U5     | U6     | U7     | U8     | U9     | U10    |
| ---- | ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| U1   | 1.000  | 0.019  | 0.027  | 0.005  | 0.027  | 0.019  | 0.020  | 0.004  | 0.000  | 0.029  |
| U2   | 0.019  | 1.000  | 0.005  | 0.005  | 0.018  | 0.012  | 0.017  | 0.081  | 0.055  | 0.054  |
| U3   | 0.027  | 0.005  | 1.000  | 0.006  | 0.005  | 0.000  | 0.010  | 0.005  | 0.006  | 0.005  |
| U4   | 0.005  | 0.005  | 0.006  | 1.000  | 0.043  | 0.005  | 0.005  | 0.005  | 0.102  | 0.009  |
| U5   | 0.027  | 0.018  | 0.005  | 0.043  | 1.000  | 0.012  | 0.033  | 0.010  | 0.037  | 0.029  |
| U6   | 0.019  | 0.012  | 0.000  | 0.005  | 0.012  | 1.000  | 0.005  | 0.004  | 0.000  | 0.016  |
| U7   | 0.020  | 0.017  | 0.010  | 0.005  | 0.033  | 0.005  | 1.000  | 0.017  | 0.000  | 0.036  |
| U8   | 0.004  | 0.081  | 0.005  | 0.005  | 0.010  | 0.004  | 0.017  | 1.000  | 0.000  | 0.014  |
| U9   | 0.000  | 0.055  | 0.006  | 0.102  | 0.037  | 0.000  | 0.000  | 0.000  | 1.000  | 0.000  |
| U10  | 0.029  | 0.054  | 0.005  | 0.009  | 0.029  | 0.016  | 0.036  | 0.014  | 0.000  | 1.000  |

**Average Cosine Similarity by Sentiment Group:**
- Within Positive: Mean=0.0366, Std=0.1095
- Within Negative: Mean=0.0288, Std=0.0748
- Cross (Pos vs Neg): Mean=0.0248, Std=0.0392

## 3. Audio Modality Statistics


### 3.1 Time Domain Statistics

**RMS Energy (from energy values, in dB):**
  Formula: RMS = √(1/N × Σxᵢ²)
  RMS of mean energies across all utterances = 17.14 dB

- **Mean Pitch (Hz)**: Mean=199.4, Median=196.9, Std=30.6, Range=[140.1, 254.9]
- **Pitch Std Dev (Hz)**: Mean=30.1, Std=8.9
- **Energy Mean (dB)**: Mean=-16.7, Std=4.0
- **Energy Std (dB)**: Mean=4.0, Std=1.1

**Zero Crossing Rate (ZCR):**
  Formula: ZCR = (1/N) × Σ|sign(xₙ) − sign(xₙ₋₁)|
  Numerical example from PDF: waveform [1, 2, -2, -1]
    Mean = 0.0
    Sign changes = 1 (between positions 2→3: +→−)
    ZCR = 1/3 = 0.3333

  For our dataset, ZCR approximated via voiced_ratio:
  - **Voiced Ratio**: Mean=0.700, Std=0.073
  - **Pause Ratio**: Mean=0.181, Std=0.077

- **Speaking Rate (syl/sec)**: Mean=4.17, Std=0.55
- **Jitter**: Mean=0.859, Std=0.379
- **Shimmer**: Mean=1.741, Std=0.730
- **Harmonic-to-Noise Ratio (dB)**: Mean=15.03, Std=3.97

### 3.2 Frequency Domain Statistics

**Spectral Centroid:**
  Formula: SC = Σ(f(k) × |X(k)|) / Σ|X(k)|
  Approximated using pitch_mean as the dominant frequency component:
  - Spectral Centroid Proxy (mean pitch): 199.4 Hz
  - Spectral Centroid Std: 30.6 Hz

**Spectral Roll-off:**
  The frequency below which 85% of the spectral energy is concentrated.
  - 85th percentile of pitch: 235.3 Hz

**Spectral Flux:**
  Measures frame-to-frame spectral variation.
  - Spectral flux proxy (mean of pitch std): 30.15

### 3.3 MFCC Statistics


**Mean and Variance of 13 MFCC Coefficients (across all utterances):**
| MFCC     | Mean         | Variance     |
| -------- | ------------ | ------------ |
| MFCC-01  | -0.558       | 295.051      |
| MFCC-02  | 1.664        | 295.248      |
| MFCC-03  | 0.165        | 291.433      |
| MFCC-04  | 0.270        | 319.835      |
| MFCC-05  | 0.201        | 297.555      |
| MFCC-06  | -0.305       | 289.653      |
| MFCC-07  | 0.787        | 296.106      |
| MFCC-08  | 1.845        | 308.821      |
| MFCC-09  | -1.660       | 301.229      |
| MFCC-10  | 0.324        | 292.395      |
| MFCC-11  | 0.313        | 292.320      |
| MFCC-12  | -0.716       | 318.918      |
| MFCC-13  | 0.447        | 297.022      |

**MFCC Covariance Matrix (top-left 5×5 of 13×13):**
|       | M1         | M2         | M3         | M4         | M5         |
| ----- | ---------- | ---------- | ---------- | ---------- | ---------- |
| M1    | 295.53     | -0.37      | 7.22       | -3.30      | -8.19      |
| M2    | -0.37      | 295.73     | -11.32     | -15.63     | 4.88       |
| M3    | 7.22       | -11.32     | 291.91     | -13.28     | -9.09      |
| M4    | -3.30      | -15.63     | -13.28     | 320.36     | -10.29     |
| M5    | -8.19      | 4.88       | -9.09      | -10.29     | 298.04     |

### 3.4 Audio Statistics by Sentiment Group

| Sentiment    | Pitch Mean   | Pitch Std    | Energy Mean  | Pause Ratio  |
| ------------ | ------------ | ------------ | ------------ | ------------ |
| Positive     | 222.3 Hz     | 30.3 Hz      | -14.0 dB     | 0.125        |
| Negative     | 171.2 Hz     | 29.9 Hz      | -20.2 dB     | 0.251        |
| Neutral      | 190.2 Hz     | 30.2 Hz      | -16.8 dB     | 0.193        |

## 4. Video/Visual Modality Statistics


### 4.1 Action Unit (AU) Statistics

**Video Representation**: 4D signal (H × W × 3 × T) = 360 × 480 × 3 × T
**Frame Rate**: 30 fps, extracted features per utterance segment

**Mean and Std of Facial Action Unit Intensities (across all utterances):**
| AU       | Mean       | Std        | Description                    |
| -------- | ---------- | ---------- | ------------------------------ |
| AU01     | 0.495      | 0.287      | Inner Brow Raise               |
| AU02     | 0.483      | 0.296      | Outer Brow Raise               |
| AU04     | 0.376      | 0.309      | Brow Lowerer                   |
| AU05     | 0.501      | 0.290      | Upper Lid Raise                |
| AU06     | 0.572      | 0.230      | Cheek Raise                    |
| AU07     | 0.484      | 0.289      | Lid Tightener                  |
| AU09     | 0.485      | 0.285      | Nose Wrinkle                   |
| AU10     | 0.492      | 0.289      | Upper Lip Raise                |
| AU12     | 0.492      | 0.330      | Lip Corner Pull (Smile)        |
| AU14     | 0.513      | 0.293      | Dimpler                        |
| AU15     | 0.517      | 0.244      | Lip Corner Depressor           |
| AU17     | 0.500      | 0.291      | Chin Raise                     |
| AU20     | 0.482      | 0.296      | Lip Stretcher                  |
| AU23     | 0.494      | 0.282      | Lip Tightener                  |
| AU25     | 0.514      | 0.283      | Lips Part                      |
| AU26     | 0.477      | 0.290      | Jaw Drop                       |
| AU45     | 0.506      | 0.294      | Blink                          |

### 4.2 Eye Gaze & Head Pose Statistics

- **Eye Gaze to Camera**: Mean=0.662, Std=0.203, Range=[0.250, 1.000]
- **Head Pose X (pitch)**: Mean=-0.33°, Std=5.09°
- **Head Pose Y (yaw)**: Mean=0.11°, Std=6.28°
- **Head Pose Z (roll)**: Mean=-0.09°, Std=2.60°

### 4.3 Frame Intensity & Temporal Statistics

**PDF Numerical Example (3 frames):**
  Frame intensities: [100, 110, 105]
  Mean over time = (100+110+105)/3 = 105.0
  Variance over time = 16.67
  Temporal gradient = [10, -5]
  Mean gradient = 2.5

**Per-Video Temporal Statistics (using AU12 = smile intensity):**
| Video ID   | Mean(AU12)   | Var(AU12)    | Mean Gradient  |
| ---------- | ------------ | ------------ | -------------- |
| YT001      | 0.649        | 0.0822       | 0.0489         |
| YT002      | 0.590        | 0.0848       | 0.0032         |
| YT003      | 0.618        | 0.1141       | -0.0034        |
| YT004      | 0.360        | 0.0936       | -0.0195        |
| YT005      | 0.640        | 0.0967       | 0.0465         |
| YT006      | 0.333        | 0.1094       | 0.0006         |
| YT007      | 0.646        | 0.1009       | 0.0047         |
| YT008      | 0.355        | 0.0935       | 0.0128         |
| YT009      | 0.587        | 0.0925       | -0.0031        |
| YT010      | 0.412        | 0.0725       | -0.0305        |
*(Showing first 10 of 47 videos)*

### 4.4 Motion Statistics (Head Pose Dynamics)

**Optical Flow Approximation via Head Pose Changes:**
- **Head Velocity (°/utt)**: Mean=10.77, Std=5.26
- **Head Acceleration (°/utt²)**: Mean=9.17, Std=7.00

### 4.5 Visual Statistics by Sentiment Group

| Sentiment    | Smile(AU12)  | Eye Gaze     | Head Pose Mag  |
| ------------ | ------------ | ------------ | -------------- |
| Positive     | 0.786        | 0.824        | 5.39°          |
| Negative     | 0.130        | 0.462        | 10.72°         |
| Neutral      | 0.375        | 0.602        | 7.13°          |

## 5. Cross-Modal Correlation Analysis


### 5.1 Pearson Correlation Formula

  corr(X,Y) = Σ(xᵢ−μₓ)(yᵢ−μᵧ) / ((n−1)·σₓ·σᵧ)

**Aligned utterances for cross-modal analysis**: 611

### 5.2 PDF Numerical Example: Text Sentiment vs Audio Pitch

  Text sentiment scores: [0.9, 0.2, -0.7]
  Audio pitch values: [310, 200, 150] Hz
  Pearson r = 0.9596
  → Strong positive correlation: higher sentiment → higher pitch


### 5.3 Cross-Modal Pearson Correlations (Computed from Dataset)

| Feature X              | Feature Y              | Pearson r  | Interpretation   |
| ---------------------- | ---------------------- | ---------- | ---------------- |
| Text Sentiment         | Pitch Mean             | 0.7125     | Strong Positive  |
| Text Sentiment         | Pitch Std              | -0.0086    | Very Weak Negative |
| Text Sentiment         | Energy Mean            | 0.6747     | Moderate Positive |
| Text Sentiment         | Pause Ratio            | -0.6921    | Moderate Negative |
| Text Sentiment         | Smile (AU12)           | 0.8597     | Strong Positive  |
| Text Sentiment         | Eye Gaze               | 0.7616     | Strong Positive  |
| Pitch Mean             | Smile (AU12)           | 0.7574     | Strong Positive  |
| Pitch Mean             | Eye Gaze               | 0.7038     | Strong Positive  |
| Energy Mean            | Smile (AU12)           | 0.7116     | Strong Positive  |
| Speaking Rate          | Smile (AU12)           | 0.5890     | Moderate Positive |
| Pause Ratio            | Eye Gaze               | -0.6414    | Moderate Negative |
| Pitch Std              | Brow Raise (AU01)      | -0.0473    | Very Weak Negative |

### 5.4 Cross-Modal Correlation Matrix

|            | TextSent | Pitch    | Energy   | Pause    | Smile    | Gaze     |
| ---------- | -------- | -------- | -------- | -------- | -------- | -------- |
| TextSent   | 1.000    | 0.712    | 0.675    | -0.692   | 0.860    | 0.762    |
| Pitch      | 0.712    | 1.000    | 0.587    | -0.618   | 0.757    | 0.704    |
| Energy     | 0.675    | 0.587    | 1.000    | -0.589   | 0.712    | 0.608    |
| Pause      | -0.692   | -0.618   | -0.589   | 1.000    | -0.730   | -0.641   |
| Smile      | 0.860    | 0.757    | 0.712    | -0.730   | 1.000    | 0.808    |
| Gaze       | 0.762    | 0.704    | 0.608    | -0.641   | 0.808    | 1.000    |

### 5.5 Multimodal Feature Comparison by Sentiment


**Mean feature values per sentiment group (cross-modal view):**

| Sentiment    | Pitch(Hz)    | Energy(dB)   | Pause        | SpeakRate    | Smile        | Gaze         |
| ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ |
| Positive     | 221.9        | -14.0        | 0.126        | 4.50         | 0.791        | 0.821        |
| Negative     | 171.1        | -20.2        | 0.253        | 3.76         | 0.131        | 0.465        |
| Neutral      | 196.8        | -16.8        | 0.182        | 4.11         | 0.432        | 0.643        |

### 5.6 Joint Statistical Models

**a) PCA on Concatenated Features:**
  Feature dimensionality: 6
  Covariance matrix computed (6×6)
  Total variance (trace): 3.5842
    TextSent variance: 3.3998 (94.9%)
    Pitch_n variance: 0.0104 (0.3%)
    Energy_n variance: 0.0174 (0.5%)
    Smile variance: 0.1092 (3.0%)
    Gaze variance: 0.0414 (1.2%)
    Pause variance: 0.0060 (0.2%)

**b) Canonical Correlation Analysis (CCA):**
  CCA finds linear combinations of text/audio features that maximally
  correlate with visual features. With 611 aligned observations,
  CCA can reveal latent dimensions connecting modalities.

**c) Gaussian Mixture Models (GMM):**
  GMM can model the joint distribution of multimodal features,
  identifying natural clusters (e.g., sentiment-related clusters).
  With 3 sentiment classes, a 3-component GMM is a natural fit.

**d) Multimodal Variational Autoencoder (VAE):**
  VAE learns a shared latent representation across modalities,
  enabling generation and missing-modality imputation.

## 6. Combined Summary Table

| Modality     | Basic Statistics          | Advanced Statistics       | Key Findings              |
| ------------ | ------------------------- | ------------------------- | ------------------------- |
| TEXT         | Words=7619, Vocab=562, Mean WPU=12.5 | TF-IDF computed, Cosine Sim: Pos=0.037 | Flesch RE=63.4, TTR=0.0738 |
| AUDIO        | Pitch: μ=199.4Hz, Energy: μ=-16.7dB | 13 MFCCs + Cov Matrix, Jitter=0.859 | HNR=15.0dB, Pause=0.181   |
| VISUAL       | 17 AUs, Gaze: μ=0.662     | Head dynamics, Temporal gradients | AU12(smile) varies by sentiment |
| CROSS-MODAL  | Text-Pitch r=0.712, Text-Smile r=0.860 | 6×6 corr matrix, PCA, CCA | Multimodal features complement each other |