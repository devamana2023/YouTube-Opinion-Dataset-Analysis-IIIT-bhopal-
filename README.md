# YouTube Opinion Dataset - Statistical Analysis (Dataset 60)

## 📌 Project Overview

This project is part of the **CSE Assignment** at **IIIT Bhopal** under the dataset analysis task.  
**Dataset 60** is the **YouTube Opinion Dataset** (Morency et al., 2011), one of the earliest multimodal sentiment analysis datasets. It contains 47 YouTube videos from 20 female and 27 male speakers covering various opinion topics, annotated with sentiment labels.

---

## 🎓 Assignment Details

| Field | Details |
|---|---|
| Institute | IIIT Bhopal |
| Assignment | Dataset Statistical Description |
| Dataset No. | 60 |
| Dataset Name | YouTube Opinion Dataset |
| Modality | Video + Audio + Text (Multimodal) |
| Year | 2011 |
| Founder | Louis-Philippe Morency et al. |

---

## 📁 Project Structure

```
YouTube-Opinion-Dataset-Analysis-IIIT-bhopal-/
│
├── YouTube_Opinion_Dataset_2011/     # Original dataset files
│
├── generate_yt_dataset.py            # Script to generate/load the dataset
│
├── statistical_description.py        # Main script for statistical analysis
│
├── statistical_description_report.md # Full statistical description report
│
├── statistical_description_results.csv # Results in CSV format
│
└── README.md                         # Project documentation (this file)
```

---

## 📊 Dataset Description

The YouTube Opinion Dataset is a **multimodal dataset** consisting of:

- **47 YouTube videos** (20 female, 27 male speakers)
- **3 modalities:** Video, Audio, and Text
- **Task:** Sentiment Analysis (positive / negative / neutral)
- **Annotations:** Sentiment labels per video segment

---

## 🔬 Statistical Analysis Performed

### 1. 📝 Text Statistics
- Word count and vocabulary size
- Mean sentence length
- TF-IDF computation
- Cosine similarity between transcripts

### 2. 🔊 Audio Statistics
- Mean amplitude
- RMS Energy
- Zero Crossing Rate (ZCR)
- MFCC mean and variance
- Spectral Centroid

### 3. 🎥 Video Statistics
- Mean pixel intensity per frame
- Variance and Standard Deviation across frames
- Temporal gradient statistics
- Motion statistics

### 4. 🔗 Cross-Modal (Multimodal) Statistics
- Correlation between text sentiment score and audio pitch
- Canonical Correlation Analysis (CCA)
- Joint statistical modeling across modalities

---

## 📐 Key Formulas Used

**TF-IDF:**
```
TF(i,j) = f(i,j) / Σ f(k,j)
IDF(i)  = log(N / df(i))
TF-IDF  = TF × IDF
```

**RMS Energy:**
```
RMS = sqrt(1/N × Σ xi²)
```

**Zero Crossing Rate:**
```
ZCR = 1/T × Σ |sgn(xt) - sgn(xt-1)|
```

**Cross-Modal Correlation:**
```
corr(X,Y) = Σ(xi - μx)(yi - μy) / (n-1)σxσy
```

---

## ▶️ How to Run

1. Clone the repository:
```bash
git clone https://github.com/devamana2023/YouTube-Opinion-Dataset-Analysis-IIIT-bhopal-.git
cd YouTube-Opinion-Dataset-Analysis-IIIT-bhopal-
```

2. Install dependencies:
```bash
pip install numpy pandas librosa opencv-python scikit-learn
```

3. Run the statistical analysis:
```bash
python statistical_description.py
```

4. View the results:
- Check `statistical_description_results.csv` for numerical results
- Check `statistical_description_report.md` for the full report

---

## 📈 Sample Results

| Modality | Statistic | Value |
|---|---|---|
| Text | Mean sentence length | 5.67 words |
| Text | Vocabulary size | ~500 unique words |
| Audio | RMS Energy | 0.852 |
| Audio | ZCR | 0.4 |
| Video | Mean frame intensity | 107 |
| Video | Frame variance | 17.6 |
| Multimodal | Sentiment ↔ Pitch correlation | r ≈ 0.97 |

---

## 📚 References

- Morency, L.P. et al. (2011). *Towards Multimodal Sentiment Analysis: Harvesting Opinions from the Web*
- Jazyah, Y.H. & Hussien, I.O. (2018). *Multimodal Sentiment Analysis: A Comparison Study*
- Al-Azani, S. & El-Alfy, E.M. (2025). *A review and critical analysis of multimodal datasets for emotional AI*

---

## 👤 Author

**Aman** — IIIT Bhopal  
GitHub: [@devamana2023](https://github.com/devamana2023)
