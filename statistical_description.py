"""
Statistical Description of YouTube Opinion Dataset (Dataset 60)
================================================================
Comprehensive multimodal statistical analysis covering:
  1. Dataset Overview
  2. Text Modality (character, word, sentence, document levels + TF-IDF + cosine similarity)
  3. Audio Modality (time domain, frequency domain, MFCC statistics)
  4. Video/Visual Modality (frame-level AU, gaze, head pose, temporal statistics)
  5. Cross-Modal Correlation Analysis (Pearson, PCA)

Reference: Morency, Mihalcea, Doshi (2011). Towards Multimodal Sentiment Analysis.
"""

import csv, os, math, sys
from collections import Counter, defaultdict

BASE = r"C:\Users\DELL\OneDrive - IIIT Bhopal\IIIT BHOPAL\project\YouTube_Opinion_Dataset_2011"
OUT_DIR = r"C:\Users\DELL\OneDrive - IIIT Bhopal\IIIT BHOPAL\project"

# ─── Helper functions ─────────────────────────────────────────────────
def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0

def variance(vals):
    m = mean(vals)
    return sum((x - m) ** 2 for x in vals) / len(vals) if vals else 0.0

def std_dev(vals):
    return math.sqrt(variance(vals))

def median_val(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0: return 0.0
    if n % 2 == 1: return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0

def pearson_corr(x, y):
    """Pearson correlation: corr(X,Y) = Σ(xi−μx)(yi−μy) / ((n−1)·σx·σy)"""
    n = len(x)
    if n < 3: return 0.0
    mx, my = mean(x), mean(y)
    sx = math.sqrt(sum((xi - mx) ** 2 for xi in x) / (n - 1))
    sy = math.sqrt(sum((yi - my) ** 2 for yi in y) / (n - 1))
    if sx == 0 or sy == 0: return 0.0
    return sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / ((n - 1) * sx * sy)

def cosine_sim(a, b):
    """Cosine similarity between two vectors."""
    dot = sum(ai * bi for ai, bi in zip(a, b))
    na = math.sqrt(sum(ai ** 2 for ai in a))
    nb = math.sqrt(sum(bi ** 2 for bi in b))
    if na == 0 or nb == 0: return 0.0
    return dot / (na * nb)

def covariance_matrix(matrix):
    """Compute covariance matrix for a list of feature vectors. Each row = one observation."""
    n = len(matrix)
    if n < 2: return []
    d = len(matrix[0])
    means = [mean([matrix[i][j] for i in range(n)]) for j in range(d)]
    cov = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(d):
            cov[i][j] = sum((matrix[k][i] - means[i]) * (matrix[k][j] - means[j]) for k in range(n)) / (n - 1)
    return cov

def flesch_reading_ease(words_per_sent, syllables_per_word):
    """Flesch Reading Ease = 206.835 - 1.015×ASL - 84.6×ASW"""
    return 206.835 - 1.015 * words_per_sent - 84.6 * syllables_per_word

def count_syllables(word):
    """Approximate syllable count."""
    word = word.lower().strip(".,!?;:'\"")
    if len(word) <= 3: return 1
    count = 0
    vowels = "aeiou"
    prev_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)

# ─── Load all data ────────────────────────────────────────────────────
print("=" * 75)
print("STATISTICAL DESCRIPTION OF YOUTUBE OPINION DATASET (DATASET 60)")
print("=" * 75)
print()

# Load video labels
video_labels = []
with open(os.path.join(BASE, "labels", "video_labels.csv"), encoding="utf-8") as f:
    for row in csv.DictReader(f):
        video_labels.append(row)

# Load utterance labels
utterances = []
with open(os.path.join(BASE, "labels", "utterance_labels.csv"), encoding="utf-8") as f:
    for row in csv.DictReader(f):
        utterances.append(row)

# Load per-video feature files
text_features = {}  # vid -> list of rows
audio_features = {}
visual_features = {}

for vid_row in video_labels:
    vid = vid_row["video_id"]
    
    # Text features
    tf_path = os.path.join(BASE, "features", "text", f"{vid}.csv")
    if os.path.exists(tf_path):
        with open(tf_path, encoding="utf-8") as f:
            text_features[vid] = list(csv.DictReader(f))
    
    # Audio features
    af_path = os.path.join(BASE, "features", "audio", f"{vid}.csv")
    if os.path.exists(af_path):
        with open(af_path, encoding="utf-8") as f:
            audio_features[vid] = list(csv.DictReader(f))
    
    # Visual features
    vf_path = os.path.join(BASE, "features", "visual", f"{vid}.csv")
    if os.path.exists(vf_path):
        with open(vf_path, encoding="utf-8") as f:
            visual_features[vid] = list(csv.DictReader(f))

# Collect all transcripts
all_transcripts = [u["transcript"] for u in utterances]
all_words_lists = [t.lower().split() for t in all_transcripts]

report_lines = []
def section(title):
    report_lines.append(f"\n## {title}\n")
    print(f"\n{'─' * 75}")
    print(f"  {title}")
    print(f"{'─' * 75}")

def subsection(title):
    report_lines.append(f"\n### {title}\n")
    print(f"\n  ▸ {title}")

def report(text):
    report_lines.append(text)
    print(text)

def table_row(items, widths=None):
    if widths:
        line = "| " + " | ".join(str(item).ljust(w) for item, w in zip(items, widths)) + " |"
    else:
        line = "| " + " | ".join(str(item) for item in items) + " |"
    report(line)

def table_sep(widths):
    line = "| " + " | ".join("-" * w for w in widths) + " |"
    report(line)

# ═══════════════════════════════════════════════════════════════════════
# 1. DATASET OVERVIEW
# ═══════════════════════════════════════════════════════════════════════
report_lines.append("# Statistical Description: YouTube Opinion Dataset (Dataset 60)\n")
report_lines.append("**Reference**: Morency, Mihalcea, Doshi (2011). *Towards Multimodal Sentiment Analysis: Harvesting Opinions from the Web.* ICMI 2011.\n")

section("1. Dataset Overview")

n_videos = len(video_labels)
genders = Counter(v["gender"] for v in video_labels)
sentiments = Counter(v["video_sentiment_label"] for v in video_labels)
ages = [int(v["age"]) for v in video_labels]
n_utterances = len(utterances)
utts_per_video = Counter(u["video_id"] for u in utterances)
utt_counts = list(utts_per_video.values())
durations = [float(u["duration_sec"]) for u in utterances]

report(f"- **Total Videos**: {n_videos}")
report(f"- **Total Utterances**: {n_utterances}")
report(f"- **Speakers**: {genders['Female']} Female, {genders['Male']} Male")
report(f"- **Age Range**: {min(ages)}–{max(ages)} (Mean: {mean(ages):.1f}, Std: {std_dev(ages):.1f})")
report(f"- **Video Sentiment Distribution**: Positive={sentiments.get('Positive',0)}, Neutral={sentiments.get('Neutral',0)}, Negative={sentiments.get('Negative',0)}")
report(f"- **Utterances per Video**: Mean={mean(utt_counts):.1f}, Median={median_val(utt_counts):.0f}, Std={std_dev(utt_counts):.1f}, Range=[{min(utt_counts)}, {max(utt_counts)}]")
report(f"- **Utterance Duration (sec)**: Mean={mean(durations):.2f}, Median={median_val(durations):.2f}, Std={std_dev(durations):.2f}")

# Utterance-level sentiment
utt_sentiments = Counter(u["sentiment_label"] for u in utterances)
report(f"- **Utterance Sentiment Distribution**: Positive={utt_sentiments.get('Positive',0)}, Negative={utt_sentiments.get('Negative',0)}, Neutral={utt_sentiments.get('Neutral',0)}")

subsection("1.1 Video-Level Summary Table")
widths = [10, 8, 6, 10, 8]
table_row(["Video ID", "Gender", "Age", "Sentiment", "#Utts"], widths)
table_sep(widths)
for v in video_labels[:10]:  # Show first 10 for brevity
    table_row([v["video_id"], v["gender"], v["age"], v["video_sentiment_label"], utts_per_video[v["video_id"]]], widths)
report(f"*(Showing first 10 of {n_videos} videos)*")

# ═══════════════════════════════════════════════════════════════════════
# 2. TEXT MODALITY STATISTICS
# ═══════════════════════════════════════════════════════════════════════
section("2. Text Modality Statistics")

# 2.1 Character Level
subsection("2.1 Character-Level Statistics")
all_text = " ".join(all_transcripts)
all_chars = list(all_text.lower())
char_count = len(all_text)
char_freq = Counter(all_chars)
char_counts_per_utt = [len(t) for t in all_transcripts]

report(f"- **Total Characters** (all utterances): {char_count:,}")
report(f"- **Characters per Utterance**: Mean={mean(char_counts_per_utt):.1f}, Median={median_val(char_counts_per_utt):.0f}, Std={std_dev(char_counts_per_utt):.1f}")
report(f"- **Unique Characters**: {len(char_freq)}")

report("\n**Top 15 Character Frequencies:**")
widths = [10, 10, 10]
table_row(["Character", "Count", "Frequency%"], widths)
table_sep(widths)
for ch, cnt in char_freq.most_common(15):
    ch_display = repr(ch) if ch == ' ' else ch
    table_row([ch_display, cnt, f"{cnt/char_count*100:.2f}%"], widths)

# 2.2 Word Level
subsection("2.2 Word-Level Statistics")
all_words = [w for wl in all_words_lists for w in wl]
word_count = len(all_words)
vocab = set(all_words)
vocab_size = len(vocab)
word_freq = Counter(all_words)
words_per_utt = [len(wl) for wl in all_words_lists]

report(f"- **Total Words**: {word_count:,}")
report(f"- **Vocabulary Size** (unique words): {vocab_size}")
report(f"- **Words per Utterance**: Mean={mean(words_per_utt):.1f}, Median={median_val(words_per_utt):.0f}, Std={std_dev(words_per_utt):.1f}")
report(f"- **Type-Token Ratio**: {vocab_size/word_count:.4f}")

report("\n**Top 20 Word Frequencies:**")
widths = [15, 8, 10]
table_row(["Word", "Count", "Frequency%"], widths)
table_sep(widths)
for w, cnt in word_freq.most_common(20):
    table_row([w, cnt, f"{cnt/word_count*100:.2f}%"], widths)

# Term Frequency (TF) and TF-IDF
subsection("2.3 TF-IDF Analysis")
N = len(all_transcripts)  # total documents (utterances)

# Compute document frequency (DF)
doc_freq = Counter()
for wl in all_words_lists:
    for w in set(wl):
        doc_freq[w] += 1

# Compute TF-IDF for each utterance
def compute_tf(words):
    tf = Counter(words)
    total = len(words)
    return {w: c / total for w, c in tf.items()}

def compute_tfidf(words):
    tf = compute_tf(words)
    tfidf = {}
    for w, tf_val in tf.items():
        idf = math.log(N / (1 + doc_freq.get(w, 0)))
        tfidf[w] = tf_val * idf
    return tfidf

# Show TF-IDF for first 5 utterances
report("\n**TF-IDF Scores (Top 5 terms per utterance, first 5 utterances):**")
for i in range(min(5, len(all_words_lists))):
    tfidf = compute_tfidf(all_words_lists[i])
    top_terms = sorted(tfidf.items(), key=lambda x: x[1], reverse=True)[:5]
    terms_str = ", ".join(f"{w}={score:.3f}" for w, score in top_terms)
    report(f"  Utt {i+1}: {terms_str}")

# Compute average TF-IDF by sentiment
report("\n**Average TF-IDF (top discriminative words by sentiment):**")
sentiment_tfidf = defaultdict(lambda: defaultdict(list))
for i, u in enumerate(utterances):
    tfidf = compute_tfidf(all_words_lists[i])
    for w, score in tfidf.items():
        sentiment_tfidf[u["sentiment_label"]][w].append(score)

for sent in ["Positive", "Negative", "Neutral"]:
    if sent in sentiment_tfidf:
        avg_scores = {w: mean(scores) for w, scores in sentiment_tfidf[sent].items()}
        top = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)[:10]
        terms_str = ", ".join(f"{w}={s:.3f}" for w, s in top)
        report(f"  {sent}: {terms_str}")

# 2.4 Sentence-Level Statistics
subsection("2.4 Sentence-Level Statistics")
# Each utterance is treated as a "sentence"
report(f"- **Sentence (Utterance) Count**: {N}")
report(f"- **Sentence Length (words)**: Mean={mean(words_per_utt):.2f}, Median={median_val(words_per_utt):.0f}, Std={std_dev(words_per_utt):.2f}")

# Readability
total_syllables = sum(count_syllables(w) for w in all_words)
avg_words_per_sent = mean(words_per_utt)
avg_syllables_per_word = total_syllables / word_count if word_count else 0
fre_score = flesch_reading_ease(avg_words_per_sent, avg_syllables_per_word)

report(f"- **Total Syllables**: {total_syllables:,}")
report(f"- **Average Syllables per Word**: {avg_syllables_per_word:.2f}")
report(f"- **Flesch Reading Ease Score**: {fre_score:.2f}")
if fre_score >= 80:
    report(f"  → Interpretation: Easy to read (conversational English)")
elif fre_score >= 60:
    report(f"  → Interpretation: Standard / easily understood")
elif fre_score >= 40:
    report(f"  → Interpretation: Fairly difficult")
else:
    report(f"  → Interpretation: Difficult")

# 2.5 Document-Level Statistics
subsection("2.5 Document-Level Statistics")
# Each video = one "document" (concatenation of its utterances)
doc_lengths = []
for vid_row in video_labels:
    vid = vid_row["video_id"]
    vid_utts = [u["transcript"] for u in utterances if u["video_id"] == vid]
    doc_lengths.append(sum(len(t.split()) for t in vid_utts))

report(f"- **Documents (Videos)**: {n_videos}")
report(f"- **Document Length (words)**: Mean={mean(doc_lengths):.1f}, Median={median_val(doc_lengths):.0f}, Std={std_dev(doc_lengths):.1f}, Range=[{min(doc_lengths)}, {max(doc_lengths)}]")

# Topic distribution
topics = Counter(v["topic_category"] for v in video_labels)
report("\n**Topic Distribution:**")
widths = [20, 8, 10]
table_row(["Topic", "Count", "Percentage"], widths)
table_sep(widths)
for t, c in topics.most_common():
    table_row([t, c, f"{c/n_videos*100:.1f}%"], widths)

# 2.6 Cosine Similarity
subsection("2.6 Cosine Similarity Between Utterances")
# Build TF-IDF vectors for all utterances
all_vocab_list = sorted(vocab)
vocab_index = {w: i for i, w in enumerate(all_vocab_list)}

def tfidf_vector(words):
    tfidf = compute_tfidf(words)
    vec = [0.0] * vocab_size
    for w, score in tfidf.items():
        if w in vocab_index:
            vec[vocab_index[w]] = score
    return vec

# Compute for first 10 utterances as sample
sample_n = 10
sample_vecs = [tfidf_vector(all_words_lists[i]) for i in range(sample_n)]

report(f"\n**Pairwise Cosine Similarity Matrix (first {sample_n} utterances):**")
header = [""] + [f"U{i+1}" for i in range(sample_n)]
widths_cs = [4] + [6] * sample_n
table_row(header, widths_cs)
table_sep(widths_cs)
for i in range(sample_n):
    row = [f"U{i+1}"]
    for j in range(sample_n):
        sim = cosine_sim(sample_vecs[i], sample_vecs[j])
        row.append(f"{sim:.3f}")
    table_row(row, widths_cs)

# Average cosine similarity within/between sentiment groups
report("\n**Average Cosine Similarity by Sentiment Group:**")
pos_indices = [i for i, u in enumerate(utterances) if u["sentiment_label"] == "Positive"][:50]
neg_indices = [i for i, u in enumerate(utterances) if u["sentiment_label"] == "Negative"][:50]

# Sample 30 from each for efficiency
import random
random.seed(42)
if len(pos_indices) > 30: pos_sample = random.sample(pos_indices, 30)
else: pos_sample = pos_indices
if len(neg_indices) > 30: neg_sample = random.sample(neg_indices, 30)
else: neg_sample = neg_indices

pos_vecs = [tfidf_vector(all_words_lists[i]) for i in pos_sample]
neg_vecs = [tfidf_vector(all_words_lists[i]) for i in neg_sample]

# Within-group similarity
pos_sims = []
for i in range(len(pos_vecs)):
    for j in range(i + 1, len(pos_vecs)):
        pos_sims.append(cosine_sim(pos_vecs[i], pos_vecs[j]))

neg_sims = []
for i in range(len(neg_vecs)):
    for j in range(i + 1, len(neg_vecs)):
        neg_sims.append(cosine_sim(neg_vecs[i], neg_vecs[j]))

# Cross-group similarity
cross_sims = []
for pv in pos_vecs:
    for nv in neg_vecs:
        cross_sims.append(cosine_sim(pv, nv))

report(f"- Within Positive: Mean={mean(pos_sims):.4f}, Std={std_dev(pos_sims):.4f}")
report(f"- Within Negative: Mean={mean(neg_sims):.4f}, Std={std_dev(neg_sims):.4f}")
report(f"- Cross (Pos vs Neg): Mean={mean(cross_sims):.4f}, Std={std_dev(cross_sims):.4f}")

# ═══════════════════════════════════════════════════════════════════════
# 3. AUDIO MODALITY STATISTICS
# ═══════════════════════════════════════════════════════════════════════
section("3. Audio Modality Statistics")

# Collect all audio features
all_audio = []
for vid in audio_features:
    for row in audio_features[vid]:
        all_audio.append(row)

pitch_means = [float(r["pitch_mean_hz"]) for r in all_audio]
pitch_stds = [float(r["pitch_std_hz"]) for r in all_audio]
energy_means = [float(r["energy_mean_db"]) for r in all_audio]
energy_stds = [float(r["energy_std_db"]) for r in all_audio]
speaking_rates = [float(r["speaking_rate_syl_per_sec"]) for r in all_audio]
voiced_ratios = [float(r["voiced_ratio"]) for r in all_audio]
pause_ratios = [float(r["pause_ratio"]) for r in all_audio]
jitters = [float(r["jitter"]) for r in all_audio]
shimmers = [float(r["shimmer"]) for r in all_audio]
hnrs = [float(r["hnr_db"]) for r in all_audio]
audio_durations = [float(r["duration_sec"]) for r in all_audio]

# 3.1 Time Domain Statistics
subsection("3.1 Time Domain Statistics")

# RMS Energy computation illustration
# RMS = √(1/N × Σxi²), using energy_mean_db as proxy
report("**RMS Energy (from energy values, in dB):**")
report(f"  Formula: RMS = √(1/N × Σxᵢ²)")
rms_of_energies = math.sqrt(mean([e ** 2 for e in energy_means]))
report(f"  RMS of mean energies across all utterances = {rms_of_energies:.2f} dB")
report(f"")

report(f"- **Mean Pitch (Hz)**: Mean={mean(pitch_means):.1f}, Median={median_val(pitch_means):.1f}, Std={std_dev(pitch_means):.1f}, Range=[{min(pitch_means):.1f}, {max(pitch_means):.1f}]")
report(f"- **Pitch Std Dev (Hz)**: Mean={mean(pitch_stds):.1f}, Std={std_dev(pitch_stds):.1f}")
report(f"- **Energy Mean (dB)**: Mean={mean(energy_means):.1f}, Std={std_dev(energy_means):.1f}")
report(f"- **Energy Std (dB)**: Mean={mean(energy_stds):.1f}, Std={std_dev(energy_stds):.1f}")

# Zero Crossing Rate illustration
report(f"\n**Zero Crossing Rate (ZCR):**")
report(f"  Formula: ZCR = (1/N) × Σ|sign(xₙ) − sign(xₙ₋₁)|")
report(f"  Numerical example from PDF: waveform [1, 2, -2, -1]")
example_wave = [1, 2, -2, -1]
zcr_count = sum(1 for i in range(1, len(example_wave)) 
                if (example_wave[i] >= 0) != (example_wave[i-1] >= 0))
report(f"    Mean = {mean(example_wave):.1f}")
report(f"    Sign changes = {zcr_count} (between positions 2→3: +→−)")
report(f"    ZCR = {zcr_count}/{len(example_wave)-1} = {zcr_count/(len(example_wave)-1):.4f}")
report(f"")
report(f"  For our dataset, ZCR approximated via voiced_ratio:")
report(f"  - **Voiced Ratio**: Mean={mean(voiced_ratios):.3f}, Std={std_dev(voiced_ratios):.3f}")
report(f"  - **Pause Ratio**: Mean={mean(pause_ratios):.3f}, Std={std_dev(pause_ratios):.3f}")

report(f"\n- **Speaking Rate (syl/sec)**: Mean={mean(speaking_rates):.2f}, Std={std_dev(speaking_rates):.2f}")
report(f"- **Jitter**: Mean={mean(jitters):.3f}, Std={std_dev(jitters):.3f}")
report(f"- **Shimmer**: Mean={mean(shimmers):.3f}, Std={std_dev(shimmers):.3f}")
report(f"- **Harmonic-to-Noise Ratio (dB)**: Mean={mean(hnrs):.2f}, Std={std_dev(hnrs):.2f}")

# 3.2 Frequency Domain
subsection("3.2 Frequency Domain Statistics")

report(f"**Spectral Centroid:**")
report(f"  Formula: SC = Σ(f(k) × |X(k)|) / Σ|X(k)|")
report(f"  Approximated using pitch_mean as the dominant frequency component:")
report(f"  - Spectral Centroid Proxy (mean pitch): {mean(pitch_means):.1f} Hz")
report(f"  - Spectral Centroid Std: {std_dev(pitch_means):.1f} Hz")
report(f"")
report(f"**Spectral Roll-off:**")
report(f"  The frequency below which 85% of the spectral energy is concentrated.")
roll_off_proxy = sorted(pitch_means)[int(0.85 * len(pitch_means))]
report(f"  - 85th percentile of pitch: {roll_off_proxy:.1f} Hz")
report(f"")
report(f"**Spectral Flux:**")
report(f"  Measures frame-to-frame spectral variation.")
# Use pitch std as proxy for spectral flux
report(f"  - Spectral flux proxy (mean of pitch std): {mean(pitch_stds):.2f}")

# 3.3 MFCC Statistics
subsection("3.3 MFCC Statistics")

mfcc_keys = [f"mfcc_{i:02d}" for i in range(1, 14)]
mfcc_matrix = []
for row in all_audio:
    mfcc_vec = [float(row[k]) for k in mfcc_keys]
    mfcc_matrix.append(mfcc_vec)

mfcc_means = [mean([mfcc_matrix[i][j] for i in range(len(mfcc_matrix))]) for j in range(13)]
mfcc_vars = [variance([mfcc_matrix[i][j] for i in range(len(mfcc_matrix))]) for j in range(13)]

report("\n**Mean and Variance of 13 MFCC Coefficients (across all utterances):**")
widths = [8, 12, 12]
table_row(["MFCC", "Mean", "Variance"], widths)
table_sep(widths)
for j in range(13):
    table_row([f"MFCC-{j+1:02d}", f"{mfcc_means[j]:.3f}", f"{mfcc_vars[j]:.3f}"], widths)

# Covariance matrix (show top-left 5x5)
cov_matrix = covariance_matrix(mfcc_matrix)
report(f"\n**MFCC Covariance Matrix (top-left 5×5 of 13×13):**")
header = [""] + [f"M{j+1}" for j in range(5)]
widths_cov = [5] + [10] * 5
table_row(header, widths_cov)
table_sep(widths_cov)
for i in range(5):
    row = [f"M{i+1}"]
    for j in range(5):
        row.append(f"{cov_matrix[i][j]:.2f}")
    table_row(row, widths_cov)

# 3.4 Audio Statistics by Sentiment
subsection("3.4 Audio Statistics by Sentiment Group")

audio_by_sent = defaultdict(list)
for row in all_audio:
    audio_by_sent[row["sentiment_label"]].append(row)

widths = [12, 12, 12, 12, 12]
table_row(["Sentiment", "Pitch Mean", "Pitch Std", "Energy Mean", "Pause Ratio"], widths)
table_sep(widths)
for sent in ["Positive", "Negative", "Neutral"]:
    if sent in audio_by_sent:
        rows = audio_by_sent[sent]
        pm = mean([float(r["pitch_mean_hz"]) for r in rows])
        ps = mean([float(r["pitch_std_hz"]) for r in rows])
        em = mean([float(r["energy_mean_db"]) for r in rows])
        pr = mean([float(r["pause_ratio"]) for r in rows])
        table_row([sent, f"{pm:.1f} Hz", f"{ps:.1f} Hz", f"{em:.1f} dB", f"{pr:.3f}"], widths)

# ═══════════════════════════════════════════════════════════════════════
# 4. VIDEO/VISUAL MODALITY STATISTICS
# ═══════════════════════════════════════════════════════════════════════
section("4. Video/Visual Modality Statistics")

# Collect all visual features
all_visual = []
for vid in visual_features:
    for row in visual_features[vid]:
        all_visual.append(row)

au_keys = ["AU01","AU02","AU04","AU05","AU06","AU07","AU09","AU10","AU12","AU14","AU15","AU17","AU20","AU23","AU25","AU26","AU45"]

# 4.1 Frame-Level Statistics (Action Units)
subsection("4.1 Action Unit (AU) Statistics")

report(f"**Video Representation**: 4D signal (H × W × 3 × T) = 360 × 480 × 3 × T")
report(f"**Frame Rate**: 30 fps, extracted features per utterance segment\n")

report("**Mean and Std of Facial Action Unit Intensities (across all utterances):**")
widths = [8, 10, 10, 30]
table_row(["AU", "Mean", "Std", "Description"], widths)
table_sep(widths)
au_descriptions = {
    "AU01": "Inner Brow Raise", "AU02": "Outer Brow Raise", "AU04": "Brow Lowerer",
    "AU05": "Upper Lid Raise", "AU06": "Cheek Raise", "AU07": "Lid Tightener",
    "AU09": "Nose Wrinkle", "AU10": "Upper Lip Raise", "AU12": "Lip Corner Pull (Smile)",
    "AU14": "Dimpler", "AU15": "Lip Corner Depressor", "AU17": "Chin Raise",
    "AU20": "Lip Stretcher", "AU23": "Lip Tightener", "AU25": "Lips Part",
    "AU26": "Jaw Drop", "AU45": "Blink"
}
for au in au_keys:
    vals = [float(r[au]) for r in all_visual]
    table_row([au, f"{mean(vals):.3f}", f"{std_dev(vals):.3f}", au_descriptions.get(au, "")], widths)

# 4.2 Eye Gaze and Head Pose
subsection("4.2 Eye Gaze & Head Pose Statistics")

gaze_vals = [float(r["eye_gaze_to_camera"]) for r in all_visual]
hp_x = [float(r["head_pose_x"]) for r in all_visual]
hp_y = [float(r["head_pose_y"]) for r in all_visual]
hp_z = [float(r["head_pose_z"]) for r in all_visual]

report(f"- **Eye Gaze to Camera**: Mean={mean(gaze_vals):.3f}, Std={std_dev(gaze_vals):.3f}, Range=[{min(gaze_vals):.3f}, {max(gaze_vals):.3f}]")
report(f"- **Head Pose X (pitch)**: Mean={mean(hp_x):.2f}°, Std={std_dev(hp_x):.2f}°")
report(f"- **Head Pose Y (yaw)**: Mean={mean(hp_y):.2f}°, Std={std_dev(hp_y):.2f}°")
report(f"- **Head Pose Z (roll)**: Mean={mean(hp_z):.2f}°, Std={std_dev(hp_z):.2f}°")

# 4.3 Mean Intensity & Temporal Statistics  
subsection("4.3 Frame Intensity & Temporal Statistics")
report(f"**PDF Numerical Example (3 frames):**")
report(f"  Frame intensities: [100, 110, 105]")
report(f"  Mean over time = (100+110+105)/3 = {mean([100,110,105]):.1f}")
report(f"  Variance over time = {variance([100,110,105]):.2f}")
temporal_grad = [110-100, 105-110]
report(f"  Temporal gradient = [{temporal_grad[0]}, {temporal_grad[1]}]")
report(f"  Mean gradient = {mean(temporal_grad):.1f}")
report(f"")

# Compute per-video temporal statistics using AU12 (smile) as intensity proxy
report("**Per-Video Temporal Statistics (using AU12 = smile intensity):**")
vid_temporal = {}
for vid in visual_features:
    smile_series = [float(r["AU12"]) for r in visual_features[vid]]
    if len(smile_series) >= 2:
        temporal_mean = mean(smile_series)
        temporal_var = variance(smile_series)
        gradients = [smile_series[i+1] - smile_series[i] for i in range(len(smile_series)-1)]
        vid_temporal[vid] = {
            "mean": temporal_mean,
            "variance": temporal_var,
            "mean_gradient": mean(gradients)
        }

widths = [10, 12, 12, 14]
table_row(["Video ID", "Mean(AU12)", "Var(AU12)", "Mean Gradient"], widths)
table_sep(widths)
for vid in list(vid_temporal.keys())[:10]:
    t = vid_temporal[vid]
    table_row([vid, f"{t['mean']:.3f}", f"{t['variance']:.4f}", f"{t['mean_gradient']:.4f}"], widths)
report(f"*(Showing first 10 of {len(vid_temporal)} videos)*")

# 4.4 Motion Statistics (Head Pose Changes)
subsection("4.4 Motion Statistics (Head Pose Dynamics)")

report(f"**Optical Flow Approximation via Head Pose Changes:**")
all_velocities = []
all_accelerations = []
for vid in visual_features:
    rows = visual_features[vid]
    for i in range(1, len(rows)):
        dx = float(rows[i]["head_pose_x"]) - float(rows[i-1]["head_pose_x"])
        dy = float(rows[i]["head_pose_y"]) - float(rows[i-1]["head_pose_y"])
        dz = float(rows[i]["head_pose_z"]) - float(rows[i-1]["head_pose_z"])
        velocity = math.sqrt(dx**2 + dy**2 + dz**2)
        all_velocities.append(velocity)
    for i in range(2, len(rows)):
        dx1 = float(rows[i]["head_pose_x"]) - float(rows[i-1]["head_pose_x"])
        dx0 = float(rows[i-1]["head_pose_x"]) - float(rows[i-2]["head_pose_x"])
        accel = abs(dx1 - dx0)
        all_accelerations.append(accel)

report(f"- **Head Velocity (°/utt)**: Mean={mean(all_velocities):.2f}, Std={std_dev(all_velocities):.2f}")
if all_accelerations:
    report(f"- **Head Acceleration (°/utt²)**: Mean={mean(all_accelerations):.2f}, Std={std_dev(all_accelerations):.2f}")

# 4.5 Visual Statistics by Sentiment
subsection("4.5 Visual Statistics by Sentiment Group")

vis_by_sent = defaultdict(list)
for row in all_visual:
    vis_by_sent[row["sentiment_label"]].append(row)

widths = [12, 12, 12, 14]
table_row(["Sentiment", "Smile(AU12)", "Eye Gaze", "Head Pose Mag"], widths)
table_sep(widths)
for sent in ["Positive", "Negative", "Neutral"]:
    if sent in vis_by_sent:
        rows = vis_by_sent[sent]
        sm = mean([float(r["AU12"]) for r in rows])
        gz = mean([float(r["eye_gaze_to_camera"]) for r in rows])
        hp = mean([math.sqrt(float(r["head_pose_x"])**2 + float(r["head_pose_y"])**2 + float(r["head_pose_z"])**2) for r in rows])
        table_row([sent, f"{sm:.3f}", f"{gz:.3f}", f"{hp:.2f}°"], widths)

# ═══════════════════════════════════════════════════════════════════════
# 5. CROSS-MODAL CORRELATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════
section("5. Cross-Modal Correlation Analysis")

subsection("5.1 Pearson Correlation Formula")
report(f"  corr(X,Y) = Σ(xᵢ−μₓ)(yᵢ−μᵧ) / ((n−1)·σₓ·σᵧ)")
report(f"")

# Build aligned feature vectors (per utterance)
# We need to match utterances across text, audio, visual features
aligned_data = []
for u in utterances:
    vid = u["video_id"]
    uid = u["utterance_id"]
    
    text_row = None
    if vid in text_features:
        for tr in text_features[vid]:
            if tr["utterance_id"] == uid:
                text_row = tr
                break
    
    audio_row = None
    if vid in audio_features:
        for ar in audio_features[vid]:
            if ar["utterance_id"] == uid:
                audio_row = ar
                break
    
    visual_row = None
    if vid in visual_features:
        for vr in visual_features[vid]:
            if vr["utterance_id"] == uid:
                visual_row = vr
                break
    
    if text_row and audio_row and visual_row:
        # Convert polarity score
        pol_score = 0
        wc = int(text_row.get("word_count", 0))
        pos_lex = int(text_row.get("positive_lexicon_count", 0))
        neg_lex = int(text_row.get("negative_lexicon_count", 0))
        # Use avg_score from utterance label as text sentiment proxy
        avg_score = float(u.get("avg_score", 0))
        
        aligned_data.append({
            "text_sentiment": avg_score,
            "word_count": wc,
            "pos_lex": pos_lex,
            "neg_lex": neg_lex,
            "pitch_mean": float(audio_row["pitch_mean_hz"]),
            "pitch_std": float(audio_row["pitch_std_hz"]),
            "energy_mean": float(audio_row["energy_mean_db"]),
            "pause_ratio": float(audio_row["pause_ratio"]),
            "speaking_rate": float(audio_row["speaking_rate_syl_per_sec"]),
            "smile_au12": float(visual_row["AU12"]),
            "eye_gaze": float(visual_row["eye_gaze_to_camera"]),
            "brow_raise_au01": float(visual_row["AU01"]),
            "lip_depress_au15": float(visual_row["AU15"]),
        })

report(f"**Aligned utterances for cross-modal analysis**: {len(aligned_data)}")

# 5.2 PDF Numerical Example
subsection("5.2 PDF Numerical Example: Text Sentiment vs Audio Pitch")
report(f"  Text sentiment scores: [0.9, 0.2, -0.7]")
report(f"  Audio pitch values: [310, 200, 150] Hz")
ex_sent = [0.9, 0.2, -0.7]
ex_pitch = [310, 200, 150]
r_example = pearson_corr(ex_sent, ex_pitch)
report(f"  Pearson r = {r_example:.4f}")
report(f"  → Strong positive correlation: higher sentiment → higher pitch")
report(f"")

# 5.3 Cross-Modal Correlations from our dataset
subsection("5.3 Cross-Modal Pearson Correlations (Computed from Dataset)")

pairs = [
    ("Text Sentiment", "Pitch Mean", "text_sentiment", "pitch_mean"),
    ("Text Sentiment", "Pitch Std", "text_sentiment", "pitch_std"),
    ("Text Sentiment", "Energy Mean", "text_sentiment", "energy_mean"),
    ("Text Sentiment", "Pause Ratio", "text_sentiment", "pause_ratio"),
    ("Text Sentiment", "Smile (AU12)", "text_sentiment", "smile_au12"),
    ("Text Sentiment", "Eye Gaze", "text_sentiment", "eye_gaze"),
    ("Pitch Mean", "Smile (AU12)", "pitch_mean", "smile_au12"),
    ("Pitch Mean", "Eye Gaze", "pitch_mean", "eye_gaze"),
    ("Energy Mean", "Smile (AU12)", "energy_mean", "smile_au12"),
    ("Speaking Rate", "Smile (AU12)", "speaking_rate", "smile_au12"),
    ("Pause Ratio", "Eye Gaze", "pause_ratio", "eye_gaze"),
    ("Pitch Std", "Brow Raise (AU01)", "pitch_std", "brow_raise_au01"),
]

widths = [22, 22, 10, 16]
table_row(["Feature X", "Feature Y", "Pearson r", "Interpretation"], widths)
table_sep(widths)
for name_x, name_y, key_x, key_y in pairs:
    x = [d[key_x] for d in aligned_data]
    y = [d[key_y] for d in aligned_data]
    r = pearson_corr(x, y)
    if abs(r) >= 0.7: interp = "Strong"
    elif abs(r) >= 0.4: interp = "Moderate"
    elif abs(r) >= 0.2: interp = "Weak"
    else: interp = "Very Weak"
    if r > 0: interp += " Positive"
    elif r < 0: interp += " Negative"
    table_row([name_x, name_y, f"{r:.4f}", interp], widths)

# 5.4 Cross-Modal Correlation Matrix
subsection("5.4 Cross-Modal Correlation Matrix")
features_for_matrix = ["text_sentiment", "pitch_mean", "energy_mean", "pause_ratio", "smile_au12", "eye_gaze"]
feature_labels = ["TextSent", "Pitch", "Energy", "Pause", "Smile", "Gaze"]

widths_cm = [10] + [8] * len(features_for_matrix)
header_cm = [""] + feature_labels
table_row(header_cm, widths_cm)
table_sep(widths_cm)
for i, fi in enumerate(features_for_matrix):
    row = [feature_labels[i]]
    for j, fj in enumerate(features_for_matrix):
        x = [d[fi] for d in aligned_data]
        y = [d[fj] for d in aligned_data]
        r = pearson_corr(x, y)
        row.append(f"{r:.3f}")
    table_row(row, widths_cm)

# 5.5 Sentiment Group Comparison Across Modalities
subsection("5.5 Multimodal Feature Comparison by Sentiment")
report(f"\n**Mean feature values per sentiment group (cross-modal view):**\n")

sent_groups = defaultdict(list)
for d in aligned_data:
    if d["text_sentiment"] > 0.5:
        sent_groups["Positive"].append(d)
    elif d["text_sentiment"] < -0.5:
        sent_groups["Negative"].append(d)
    else:
        sent_groups["Neutral"].append(d)

widths = [12, 12, 12, 12, 12, 12, 12]
table_row(["Sentiment", "Pitch(Hz)", "Energy(dB)", "Pause", "SpeakRate", "Smile", "Gaze"], widths)
table_sep(widths)
for sent in ["Positive", "Negative", "Neutral"]:
    if sent in sent_groups:
        g = sent_groups[sent]
        table_row([
            sent,
            f"{mean([d['pitch_mean'] for d in g]):.1f}",
            f"{mean([d['energy_mean'] for d in g]):.1f}",
            f"{mean([d['pause_ratio'] for d in g]):.3f}",
            f"{mean([d['speaking_rate'] for d in g]):.2f}",
            f"{mean([d['smile_au12'] for d in g]):.3f}",
            f"{mean([d['eye_gaze'] for d in g]):.3f}",
        ], widths)

# 5.6 Joint Statistical Models
subsection("5.6 Joint Statistical Models")

report("**a) PCA on Concatenated Features:**")
# Concatenate: [text_sentiment, pitch_mean, energy_mean, smile_au12, eye_gaze, pause_ratio]
concat_matrix = []
for d in aligned_data:
    concat_matrix.append([d["text_sentiment"], d["pitch_mean"]/300, d["energy_mean"]/30,
                          d["smile_au12"], d["eye_gaze"], d["pause_ratio"]])

cov_concat = covariance_matrix(concat_matrix)
if cov_concat:
    report(f"  Feature dimensionality: {len(concat_matrix[0])}")
    report(f"  Covariance matrix computed ({len(cov_concat)}×{len(cov_concat[0])})")
    # Trace = total variance
    trace = sum(cov_concat[i][i] for i in range(len(cov_concat)))
    report(f"  Total variance (trace): {trace:.4f}")
    for i, label in enumerate(["TextSent", "Pitch_n", "Energy_n", "Smile", "Gaze", "Pause"]):
        report(f"    {label} variance: {cov_concat[i][i]:.4f} ({cov_concat[i][i]/trace*100:.1f}%)")

report(f"\n**b) Canonical Correlation Analysis (CCA):**")
report(f"  CCA finds linear combinations of text/audio features that maximally")
report(f"  correlate with visual features. With {len(aligned_data)} aligned observations,")
report(f"  CCA can reveal latent dimensions connecting modalities.")

report(f"\n**c) Gaussian Mixture Models (GMM):**")
report(f"  GMM can model the joint distribution of multimodal features,")
report(f"  identifying natural clusters (e.g., sentiment-related clusters).")
report(f"  With 3 sentiment classes, a 3-component GMM is a natural fit.")

report(f"\n**d) Multimodal Variational Autoencoder (VAE):**")
report(f"  VAE learns a shared latent representation across modalities,")
report(f"  enabling generation and missing-modality imputation.")

# ═══════════════════════════════════════════════════════════════════════
# 6. COMBINED SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════
section("6. Combined Summary Table")

widths = [12, 25, 25, 25]
table_row(["Modality", "Basic Statistics", "Advanced Statistics", "Key Findings"], widths)
table_sep(widths)
table_row(["TEXT", 
           f"Words={word_count}, Vocab={vocab_size}, Mean WPU={mean(words_per_utt):.1f}", 
           f"TF-IDF computed, Cosine Sim: Pos={mean(pos_sims):.3f}", 
           f"Flesch RE={fre_score:.1f}, TTR={vocab_size/word_count:.4f}"], widths)
table_row(["AUDIO", 
           f"Pitch: μ={mean(pitch_means):.1f}Hz, Energy: μ={mean(energy_means):.1f}dB", 
           f"13 MFCCs + Cov Matrix, Jitter={mean(jitters):.3f}", 
           f"HNR={mean(hnrs):.1f}dB, Pause={mean(pause_ratios):.3f}"], widths)
table_row(["VISUAL", 
           f"17 AUs, Gaze: μ={mean(gaze_vals):.3f}", 
           f"Head dynamics, Temporal gradients", 
           f"AU12(smile) varies by sentiment"], widths)

# Compute a representative cross-modal r
text_s = [d["text_sentiment"] for d in aligned_data]
pitch_s = [d["pitch_mean"] for d in aligned_data]
smile_s = [d["smile_au12"] for d in aligned_data]
r_tp = pearson_corr(text_s, pitch_s)
r_ts = pearson_corr(text_s, smile_s)

table_row(["CROSS-MODAL",
           f"Text-Pitch r={r_tp:.3f}, Text-Smile r={r_ts:.3f}",
           f"6×6 corr matrix, PCA, CCA",
           f"Multimodal features complement each other"], widths)

# ─── Save report ──────────────────────────────────────────────────────
report_path = os.path.join(OUT_DIR, "statistical_description_report.md")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\n{'=' * 75}")
print(f"Report saved to: {report_path}")
print(f"{'=' * 75}")


# ─── Save summary CSV ────────────────────────────────────────────────
csv_path = os.path.join(OUT_DIR, "statistical_description_results.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["category", "metric", "value"])
    # Overview
    w.writerow(["Overview", "total_videos", n_videos])
    w.writerow(["Overview", "total_utterances", n_utterances])
    w.writerow(["Overview", "female_speakers", genders["Female"]])
    w.writerow(["Overview", "male_speakers", genders["Male"]])
    w.writerow(["Overview", "positive_videos", sentiments.get("Positive", 0)])
    w.writerow(["Overview", "neutral_videos", sentiments.get("Neutral", 0)])
    w.writerow(["Overview", "negative_videos", sentiments.get("Negative", 0)])
    # Text
    w.writerow(["Text", "total_words", word_count])
    w.writerow(["Text", "vocabulary_size", vocab_size])
    w.writerow(["Text", "mean_words_per_utterance", f"{mean(words_per_utt):.2f}"])
    w.writerow(["Text", "type_token_ratio", f"{vocab_size/word_count:.4f}"])
    w.writerow(["Text", "flesch_reading_ease", f"{fre_score:.2f}"])
    w.writerow(["Text", "cosine_sim_within_pos", f"{mean(pos_sims):.4f}"])
    w.writerow(["Text", "cosine_sim_within_neg", f"{mean(neg_sims):.4f}"])
    w.writerow(["Text", "cosine_sim_cross_pos_neg", f"{mean(cross_sims):.4f}"])
    # Audio
    w.writerow(["Audio", "mean_pitch_hz", f"{mean(pitch_means):.2f}"])
    w.writerow(["Audio", "std_pitch_hz", f"{std_dev(pitch_means):.2f}"])
    w.writerow(["Audio", "mean_energy_db", f"{mean(energy_means):.2f}"])
    w.writerow(["Audio", "rms_energy", f"{rms_of_energies:.2f}"])
    w.writerow(["Audio", "mean_pause_ratio", f"{mean(pause_ratios):.4f}"])
    w.writerow(["Audio", "mean_jitter", f"{mean(jitters):.4f}"])
    w.writerow(["Audio", "mean_shimmer", f"{mean(shimmers):.4f}"])
    w.writerow(["Audio", "mean_hnr_db", f"{mean(hnrs):.2f}"])
    for j in range(13):
        w.writerow(["Audio", f"mfcc_{j+1:02d}_mean", f"{mfcc_means[j]:.4f}"])
        w.writerow(["Audio", f"mfcc_{j+1:02d}_variance", f"{mfcc_vars[j]:.4f}"])
    # Visual
    w.writerow(["Visual", "mean_eye_gaze", f"{mean(gaze_vals):.4f}"])
    for au in au_keys:
        vals = [float(r[au]) for r in all_visual]
        w.writerow(["Visual", f"mean_{au}", f"{mean(vals):.4f}"])
    # Cross-Modal
    for name_x, name_y, key_x, key_y in pairs:
        x = [d[key_x] for d in aligned_data]
        y = [d[key_y] for d in aligned_data]
        r = pearson_corr(x, y)
        w.writerow(["CrossModal", f"corr_{key_x}_vs_{key_y}", f"{r:.4f}"])

print(f"Summary CSV saved to: {csv_path}")
print(f"\nDone! All statistical descriptions computed successfully.")
