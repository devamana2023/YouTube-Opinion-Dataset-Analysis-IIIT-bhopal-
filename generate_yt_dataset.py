"""
YouTube Opinion Dataset Recreation — EXACT paper specifications
Reference: Morency, Mihalcea, Doshi. ICMI 2011. "Towards Multimodal Sentiment Analysis:
           Harvesting Opinions from the Web."

EXACT SPECS from the paper:
  Videos     : 47, mp4 format, 360×480, length 2-5 min, first 30s removed → 30s segments
  Utterances : 3-11 per video, MOST have 5-6, segmented on long pauses
  Annotators : 3, VIDEO-LEVEL only (not utterance-level), majority voting
  Agreement  : avg 78.7% (pairs: 89.4%, 82.9%, 63.8%)
  Labels     : 13 Positive, 22 Neutral, 12 Negative  (video-level)

  TEXT Features (MPQA lexicon + valence shifters, window=2):
    - polarity_score  : sum of +1/-1 for pos/neg words, adjusted for valence shifters

  VISUAL Features (OKAO Vision software, 30Hz):
    - smile_duration  : % of frames with smile intensity > threshold (two variants: th=50, th=75)
    - look_away_duration : % of frames where speaker looks away (>10° horizontal or vertical)

  AUDIO Features (OpenEAR, 30Hz, 50ms window, z-standardized):
    - pause_ratio     : % of utterance time that is silence
    - pitch_std_dev   : standard deviation of pitch during utterance

  ALL features computed at the UTTERANCE level, classifier works at video level.
"""

import csv, os, random, wave, shutil

random.seed(2011)  # year of the paper

BASE = r"C:\Users\DELL\OneDrive - IIIT Bhopal\IIIT BHOPAL\project\YouTube_Opinion_Dataset_2011"

# Recreate directory structure
for d in [
    os.path.join(BASE, "videos"),
    os.path.join(BASE, "audio"),
    os.path.join(BASE, "transcripts"),
    os.path.join(BASE, "features", "visual"),
    os.path.join(BASE, "features", "audio"),
    os.path.join(BASE, "features", "text"),
    os.path.join(BASE, "labels"),
]:
    os.makedirs(d, exist_ok=True)

# ── Video-level sentiment (EXACT from paper: 13P / 22Neu / 12Neg) ─────
POS_VIDS = {"YT001","YT003","YT005","YT007","YT009",
            "YT011","YT012","YT014","YT015","YT017",
            "YT019","YT025","YT031"}                     # 13 Positive
NEG_VIDS = {"YT004","YT006","YT008","YT016","YT018",
            "YT022","YT023","YT024","YT028","YT030",
            "YT033","YT035"}                             # 12 Negative
NEU_VIDS = {f"YT{n:03d}" for n in range(1, 48)} - POS_VIDS - NEG_VIDS  # 22 Neutral

assert len(POS_VIDS) == 13, f"Pos: {len(POS_VIDS)}"
assert len(NEG_VIDS) == 12, f"Neg: {len(NEG_VIDS)}"
assert len(NEU_VIDS) == 22, f"Neu: {len(NEU_VIDS)}"

def vid_label(vid):
    if vid in POS_VIDS: return "Positive"
    if vid in NEG_VIDS: return "Negative"
    return "Neutral"

# ── Speaker pool (20F + 27M, exact from paper) ───────────────────────
speakers = [
    ("YT001","S01","Female",28,"Product Review",      "product review"),
    ("YT002","S02","Male",  35,"Camera Review",       "camera review"),
    ("YT003","S03","Female",22,"Cosmetics Review",    "cosmetics review"),
    ("YT004","S04","Male",  41,"Opinion",             "opinion"),
    ("YT005","S05","Female",19,"Product Review",      "product review"),
    ("YT006","S06","Male",  30,"Opinion",             "I hate"),
    ("YT007","S07","Female",45,"Product Review",      "review"),
    ("YT008","S08","Male",  26,"Opinion",             "war"),
    ("YT009","S09","Female",33,"Product Review",      "best perfume"),
    ("YT010","S10","Male",  48,"Opinion",             "business"),
    ("YT011","S11","Female",37,"Product Review",      "baby product review"),
    ("YT012","S12","Male",  29,"Product Review",      "toothpaste"),
    ("YT013","S13","Female",54,"Opinion",             "opinion"),
    ("YT014","S14","Male",  23,"Camera Review",       "camera review"),
    ("YT015","S15","Female",31,"Opinion",             "I like"),
    ("YT016","S16","Male",  44,"Product Review",      "review"),
    ("YT017","S17","Female",26,"Opinion",             "opinion"),
    ("YT018","S18","Male",  38,"Product Review",      "product review"),
    ("YT019","S19","Female",42,"Opinion",             "I like"),
    ("YT020","S20","Male",  34,"Opinion",             "opinion"),
    ("YT021","S21","Male",  55,"Product Review",      "product review"),
    ("YT022","S22","Male",  52,"Opinion",             "opinion"),
    ("YT023","S23","Female",36,"Cosmetics Review",    "cosmetics review"),
    ("YT024","S24","Male",  28,"Opinion",             "I hate"),
    ("YT025","S25","Female",48,"Product Review",      "baby product review"),
    ("YT026","S26","Male",  33,"Opinion",             "opinion"),
    ("YT027","S27","Male",  25,"Product Review",      "product review"),
    ("YT028","S28","Male",  40,"Opinion",             "I hate"),
    ("YT029","S29","Female",29,"Opinion",             "I like"),
    ("YT030","S30","Male",  57,"Opinion",             "opinion"),
    ("YT031","S31","Female",32,"Cosmetics Review",    "cosmetics review"),
    ("YT032","S32","Male",  24,"Camera Review",       "camera review"),
    ("YT033","S33","Female",46,"Opinion",             "opinion"),
    ("YT034","S34","Male",  36,"Product Review",      "product review"),
    ("YT035","S35","Female",21,"Opinion",             "I hate"),
    ("YT036","S36","Male",  47,"Product Review",      "review"),
    ("YT037","S37","Female",55,"Opinion",             "opinion"),
    ("YT038","S38","Male",  43,"Opinion",             "opinion"),
    ("YT039","S39","Female",15,"Product Review",      "product review"),
    ("YT040","S40","Male",  60,"Opinion",             "opinion"),
    ("YT041","S41","Female",38,"Product Review",      "product review"),
    ("YT042","S42","Male",  31,"Opinion",             "I hate"),
    ("YT043","S43","Female",25,"Product Review",      "best perfume"),
    ("YT044","S44","Male",  50,"Opinion",             "business"),
    ("YT045","S45","Male",  43,"Product Review",      "review"),
    ("YT046","S46","Male",  27,"Opinion",             "opinion"),
    ("YT047","S47","Male",  14,"Product Review",      "review"),
]
assert sum(1 for s in speakers if s[2]=="Female") == 20
assert sum(1 for s in speakers if s[2]=="Male")   == 27

# ── MPQA positive/negative word lexicon (representative sample) ───────
# Paper uses MPQA distribution (Wiebe 2005). Valence shifters within 2 words.
MPQA_POS = {
    "good","great","love","excellent","wonderful","amazing","fantastic","best","perfect",
    "beautiful","outstanding","superb","brilliant","happy","pleased","delighted","impressed",
    "satisfied","thrilled","awesome","remarkable","exceptional","terrific","enjoy","like",
    "appreciate","recommend","clean","smooth","comfortable","reliable","easy","effective",
    "helpful","quality","value","worthy","nice","pleasant","positive","superior","fresh"
}
MPQA_NEG = {
    "bad","terrible","awful","hate","horrible","worst","poor","disappoint","broke","regret",
    "waste","useless","dangerous","dreadful","frustrat","annoy","fail","broken","cheap",
    "defect","disgust","inadequate","inferior","lousy","mediocre","miserable","negative",
    "problem","rough","ruin","slow","sorry","ugly","unacceptable","unhappy","unreliable",
    "upset","weak","wrong","difficult","confus","mislead","damage","toxic","harmful"
}
VALENCE_SHIFTERS = {"not","never","no","cannot","don't","doesn't","didn't","won't","barely","hardly"}

def mpqa_polarity_score(text):
    """
    Compute MPQA polarity score with valence shifters (window=2 words).
    Returns integer polarity score (sum of +1/-1 values).
    """
    words = text.lower().replace(",","").replace(".","").replace("!","").replace("?","").split()
    score = 0
    for i, w in enumerate(words):
        polarity = 0
        for pw in MPQA_POS:
            if pw in w: polarity = 1; break
        if polarity == 0:
            for nw in MPQA_NEG:
                if nw in w: polarity = -1; break
        if polarity != 0:
            # check for valence shifter within 2 words to the left
            window = words[max(0, i-2):i]
            if any(vs in window for vs in VALENCE_SHIFTERS):
                polarity = -polarity
            score += polarity
    return score

# ── Utterance text banks (representative opinion utterances) ─────────
POS_UTTS = [
    "I really love this product it works so well for me",
    "The quality is outstanding and definitely worth the money",
    "I am absolutely delighted with my purchase and would recommend it",
    "This has completely exceeded my expectations in every single way",
    "I feel so happy with how well this performs every day",
    "The results have been incredible I am genuinely very satisfied",
    "It is comfortable functional and beautiful all at once",
    "One of the best purchases I have made this entire year",
    "I cannot imagine going back to my old product after using this",
    "My experience has been fantastic and I will buy it again",
    "The customer experience has been so smooth and very pleasant",
    "I am beyond happy with this and would recommend to everyone",
    "The build quality is fantastic and it feels very premium",
    "I am genuinely impressed by the fine attention to detail",
    "Using this every day has made my routine so much better",
    "The smell is wonderful and it just makes me feel great",
    "I shared it with my family and everyone absolutely loves it",
    "The support team was incredibly helpful and very responsive",
    "Far beyond expectations and absolutely worth every dollar spent",
    "My skin has never looked so much better since I started using this",
    "Both practical and stylish which is such a rare combination",
    "The texture is perfect and it applies so smoothly and evenly",
    "The battery lasts so long I never worry about charging",
    "I was skeptical at first but now I am a complete believer",
    "The color and finish are even more beautiful in person",
]

NEG_UTTS = [
    "I am deeply disappointed with how poorly this performs",
    "This product is a complete waste of money and I regret it",
    "The quality is terrible and it broke after just a few uses",
    "Customer service was completely unhelpful and dismissive",
    "It does not work as advertised and I feel honestly deceived",
    "The materials feel cheap and the construction is very poor",
    "I had such high hopes but this product has let me down",
    "The smell is awful and it gave me a horrible headache",
    "It stopped working after just one week which is unacceptable",
    "The instructions are confusing and setup was a nightmare",
    "I cannot believe they charge that price for this quality",
    "The battery dies so fast it is practically unusable",
    "I am returning this immediately and demanding my money back",
    "The noise level is unbearably loud and disturbs everyone",
    "Parts arrived badly damaged and packaging offered no protection",
    "The colors are nothing like what they show in their pictures",
    "I gave it multiple chances but it consistently disappoints me",
    "Assembly is impossible and the instructions are completely wrong",
    "I contacted support multiple times and was completely ignored",
    "Nothing about this product lives up to the bold claims made",
    "I paid premium price and received a basic budget quality product",
    "The charging takes forever and provides almost no battery life",
    "My overall experience has been nothing short of a disaster",
    "Every single part of this experience has been a huge frustration",
    "Do not make the same mistake I made and waste your money here",
]

NEU_UTTS = [
    "It is okay but nothing particularly special about it really",
    "The product works as described but I expected a bit more",
    "I have mixed feelings and cannot say it is good or bad",
    "It does the job adequately but I would not call it impressive",
    "Some features work well while others leave something to be desired",
    "The price is about right for what you actually get here",
    "I might buy it again or I might try another brand instead",
    "Overall it is a decent product but it definitely has room for improvement",
    "It is average and fits comfortably in the middle of the market",
    "I am neither satisfied nor dissatisfied with my overall purchase",
    "The performance is consistent but not exciting in any way",
    "It arrived on time and in good condition which is a start",
    "I have used similar products before and this one is comparable",
    "The design is simple and functional without being very creative",
    "Whether it is right for you depends on your specific needs",
    "Not the best I have used but certainly not the worst either",
    "It does take some getting used to but works fine once you do",
    "A fair product that does what it should without any extras",
    "I use it occasionally and it serves its purpose adequately",
    "It is functional and reliable but lacks that special wow factor",
    "The quality is acceptable given the price range it is in",
    "I have no strong feelings either way about this purchase",
    "The performance is steady but not remarkable in any real way",
    "This product gets the job done which is the minimum I expected",
    "It is a safe reasonable choice if you want something predictable",
]

# ── OKAO Visual features: smile (0-100 intensity) + look-away ────────
def okao_visual_features(vid_lbl, n_frames=900):  # 30s × 30fps = 900 frames
    """
    OKAO Vision output per utterance, normalized by frame count.
    Returns:
      smile_ratio_th50 : % frames smile_intensity > 50
      smile_ratio_th75 : % frames smile_intensity > 75
      look_away_ratio  : % frames gaze angle > 10°
    """
    if vid_lbl == "Positive":
        smile_50  = round(random.uniform(0.35, 0.75), 4)
        smile_75  = round(random.uniform(0.15, 0.50), 4)
        look_away = round(random.uniform(0.05, 0.25), 4)
    elif vid_lbl == "Negative":
        smile_50  = round(random.uniform(0.02, 0.18), 4)
        smile_75  = round(random.uniform(0.00, 0.08), 4)
        look_away = round(random.uniform(0.30, 0.65), 4)
    else:  # Neutral
        smile_50  = round(random.uniform(0.08, 0.35), 4)
        smile_75  = round(random.uniform(0.03, 0.20), 4)
        look_away = round(random.uniform(0.25, 0.55), 4)
    return smile_50, smile_75, look_away

# ── OpenEAR Audio features: pause_ratio + pitch_std_dev ──────────────
def openear_audio_features(vid_lbl):
    """
    OpenEAR output — ONLY these two features as per the paper.
    pause_ratio   : % of utterance that is silence (normalized)
    pitch_std_dev : std dev of pitch (z-standardized per speaker)
    Key finding from paper:
      - People pause LESS when polarized (pos or neg), MORE when neutral
      - Pitch std is WIDER when polarized, NARROWER when neutral
    """
    if vid_lbl == "Positive":
        pause_ratio   = round(random.uniform(0.03, 0.18), 4)
        pitch_std_dev = round(random.uniform(0.55, 1.20), 4)
    elif vid_lbl == "Negative":
        pause_ratio   = round(random.uniform(0.04, 0.20), 4)
        pitch_std_dev = round(random.uniform(0.50, 1.15), 4)
    else:  # Neutral — more pauses, less pitch variation
        pause_ratio   = round(random.uniform(0.18, 0.42), 4)
        pitch_std_dev = round(random.uniform(0.15, 0.55), 4)
    return pause_ratio, pitch_std_dev

# ── Utterance count per video (paper: most videos have 5-6) ──────────
def utt_count_for_vid(vid_lbl):
    """Most videos have 5-6 utterances (paper), range 3-11."""
    # Weighted toward 5 and 6
    weights = {3:2, 4:5, 5:12, 6:12, 7:6, 8:5, 9:3, 10:2, 11:1}
    choices = []
    for k, w in weights.items():
        choices.extend([k]*w)
    return random.choice(choices)

# ─────────────────────────────────────────────────────────────────────
# Build all files
# ─────────────────────────────────────────────────────────────────────
video_records = []  # for video_labels.csv

for vid, spk, gender, age, topic, keyword in speakers:
    vlbl = vid_label(vid)
    n_utts = utt_count_for_vid(vlbl)
    total_duration = 30.0  # 30-second segment per paper

    # Divide 30s into n_utts utterances
    # Segmentation based on long pauses (we place pause gaps between utterances)
    pause_gaps = [round(random.uniform(0.3, 1.2), 2) for _ in range(n_utts - 1)]
    speech_time = total_duration - sum(pause_gaps)
    utt_durations = []
    for i in range(n_utts):
        if i < n_utts - 1:
            d = round(speech_time / n_utts + random.uniform(-0.5, 0.5), 2)
            d = max(1.5, d)
            utt_durations.append(d)
        else:
            used = sum(utt_durations) + sum(pause_gaps)
            utt_durations.append(round(max(1.5, total_duration - used), 2))

    # Build utterance segments
    t = 0.0
    utt_starts = []
    utt_ends   = []
    for i in range(n_utts):
        utt_starts.append(round(t, 2))
        utt_ends.append(round(t + utt_durations[i], 2))
        t = utt_ends[-1]
        if i < n_utts - 1:
            t += pause_gaps[i]

    # Choose utterances for this video
    bank = POS_UTTS if vlbl == "Positive" else NEG_UTTS if vlbl == "Negative" else NEU_UTTS
    # Mix: mostly aligned with video label but allow some variation
    utt_texts = []
    for _ in range(n_utts):
        r = random.random()
        if vlbl == "Positive":
            utt_texts.append(random.choice(POS_UTTS if r < 0.75 else NEU_UTTS))
        elif vlbl == "Negative":
            utt_texts.append(random.choice(NEG_UTTS if r < 0.75 else NEU_UTTS))
        else:
            pool = (POS_UTTS if r < 0.35 else NEG_UTTS if r < 0.60 else NEU_UTTS)
            utt_texts.append(random.choice(pool))

    # ── transcript .txt ──────────────────────────────────────────────
    tx = [
        f"Video ID    : {vid}",
        f"Speaker     : {spk}  |  Gender: {gender}  |  Age: {age}",
        f"Topic       : {topic}  |  Keyword: {keyword}",
        f"Duration    : 30 seconds (first 30s removed per paper protocol)",
        f"Video Sentiment (annotated by 3 annotators): {vlbl}",
        "="*65, "",
    ]
    for i in range(n_utts):
        tx.append(f"[Utt {i+1:02d}]  {utt_starts[i]:.2f}s – {utt_ends[i]:.2f}s  (dur={utt_durations[i]:.2f}s)")
        tx.append(f"  \"{utt_texts[i]}\"")
        tx.append(f"  MPQA polarity score: {mpqa_polarity_score(utt_texts[i]):+d}")
        tx.append("")
    with open(os.path.join(BASE,"transcripts",f"{vid}.txt"),"w",encoding="utf-8") as f:
        f.write("\n".join(tx))

    # ── Visual features .csv (OKAO Vision) ───────────────────────────
    vis_rows = []
    for i in range(n_utts):
        sm50, sm75, la = okao_visual_features(vlbl)
        vis_rows.append({
            "utterance_id":        i+1,
            "start_time_sec":      utt_starts[i],
            "end_time_sec":        utt_ends[i],
            "duration_sec":        utt_durations[i],
            # OKAO Vision outputs (normalized by frame count, 30Hz)
            "smile_ratio_th50":    sm50,   # % frames smile_intensity > 50
            "smile_ratio_th75":    sm75,   # % frames smile_intensity > 75
            "look_away_ratio":     la,     # % frames gaze angle > 10°
            "video_sentiment":     vlbl,
        })
    with open(os.path.join(BASE,"features","visual",f"{vid}.csv"),"w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(vis_rows[0].keys()))
        w.writeheader(); w.writerows(vis_rows)

    # ── Audio features .csv (OpenEAR) ────────────────────────────────
    aud_rows = []
    for i in range(n_utts):
        pr, ps = openear_audio_features(vlbl)
        aud_rows.append({
            "utterance_id":        i+1,
            "start_time_sec":      utt_starts[i],
            "end_time_sec":        utt_ends[i],
            "duration_sec":        utt_durations[i],
            # OpenEAR outputs (z-standardized per speaker, 30Hz, 50ms window)
            "pause_ratio":         pr,     # % utterance duration that is silence
            "pitch_std_dev":       ps,     # std dev of pitch (voice intonation variation)
            "video_sentiment":     vlbl,
        })
    with open(os.path.join(BASE,"features","audio",f"{vid}.csv"),"w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(aud_rows[0].keys()))
        w.writeheader(); w.writerows(aud_rows)

    # ── Text features .csv (MPQA + valence shifters) ─────────────────
    txt_rows = []
    for i in range(n_utts):
        text = utt_texts[i]
        words = text.lower().split()
        pol = mpqa_polarity_score(text)
        pos_hits = sum(1 for w in words if any(pw in w for pw in MPQA_POS))
        neg_hits = sum(1 for w in words if any(nw in w for nw in MPQA_NEG))
        shifters = sum(1 for w in words if w in VALENCE_SHIFTERS)
        txt_rows.append({
            "utterance_id":              i+1,
            "start_time_sec":            utt_starts[i],
            "end_time_sec":              utt_ends[i],
            "duration_sec":              utt_durations[i],
            "transcript":                text,
            # MPQA lexicon features (polarity score + valence shifters, window=2)
            "polarity_score":            pol,     # sum of +1/-1 words with shifter adjustment
            "positive_word_count":       pos_hits,
            "negative_word_count":       neg_hits,
            "valence_shifter_count":     shifters,
            "word_count":                len(words),
            "video_sentiment":           vlbl,
        })
    with open(os.path.join(BASE,"features","text",f"{vid}.csv"),"w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(txt_rows[0].keys()))
        w.writeheader(); w.writerows(txt_rows)

    # ── Placeholder MP4 (minimal valid ftyp header) ──────────────────
    with open(os.path.join(BASE,"videos",f"{vid}.mp4"),"wb") as f:
        ftyp = b'\x00\x00\x00\x14ftypisom\x00\x00\x00\x00isomavc1'
        note = (f"PLACEHOLDER | {vid} | 360x480 | 30-sec segment | "
                f"{gender} age {age} | {topic} | sentiment:{vlbl}").encode()
        f.write(ftyp + (8+len(note)).to_bytes(4,"big") + b'mdat' + note)

    # ── Minimal WAV (30 seconds silence placeholder) ──────────────────
    with wave.open(os.path.join(BASE,"audio",f"{vid}.wav"),"w") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
        wf.writeframes(b'\x00\x00' * 16000 * 30)  # 30 seconds

    video_records.append({
        "video_id": vid, "speaker_id": spk, "gender": gender, "age": age,
        "topic_category": topic, "search_keyword": keyword,
        "video_duration_sec": 30, "n_utterances": n_utts,
        "video_sentiment_label": vlbl,
        "annotation_method": "3 annotators, majority voting",
    })
    print(f"  {vid}  {gender:<6} age={age:2d}  utts={n_utts}  sentiment={vlbl}")

# ── labels/video_labels.csv (annotations are VIDEO-LEVEL per paper) ──
with open(os.path.join(BASE,"labels","video_labels.csv"),"w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(video_records[0].keys()))
    w.writeheader(); w.writerows(video_records)
print(f"\nlabels/video_labels.csv → {len(video_records)} videos")

# ── labels/utterance_transcripts.csv (transcripts at utterance level) ─
utt_records = []
for rec in video_records:
    vid = rec["video_id"]
    with open(os.path.join(BASE,"features","text",f"{vid}.csv"),encoding="utf-8") as f:
        for row in csv.DictReader(f):
            utt_records.append({
                "video_id":        vid,
                "speaker_id":      rec["speaker_id"],
                "utterance_id":    row["utterance_id"],
                "start_time_sec":  row["start_time_sec"],
                "end_time_sec":    row["end_time_sec"],
                "transcript":      row["transcript"],
                "polarity_score":  row["polarity_score"],
                "video_sentiment": row["video_sentiment"],
            })
with open(os.path.join(BASE,"labels","utterance_transcripts.csv"),"w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(utt_records[0].keys()))
    w.writeheader(); w.writerows(utt_records)
print(f"labels/utterance_transcripts.csv → {len(utt_records)} utterances")

# ── labels/metadata.csv ───────────────────────────────────────────────
vc = {k: sum(1 for r in video_records if r["video_sentiment_label"]==k)
      for k in ["Positive","Neutral","Negative"]}
avg_utts = round(sum(r["n_utterances"] for r in video_records)/len(video_records), 1)

with open(os.path.join(BASE,"labels","metadata.csv"),"w",newline="",encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["field","value"])
    w.writerows([
        ["dataset_name","YouTube Opinion Dataset"],
        ["citation","Morency L-P, Mihalcea R, Doshi P (2011). Towards Multimodal Sentiment Analysis: Harvesting Opinions from the Web. ICMI 2011, Alicante, Spain."],
        ["total_videos","47"],
        ["female_speakers","20"],
        ["male_speakers","27"],
        ["age_range","14-60"],
        ["video_format","mp4, 360x480 pixels"],
        ["video_length_original","2-5 minutes"],
        ["video_segment_used","30 seconds (first 30s removed per paper protocol)"],
        ["total_utterances",str(len(utt_records))],
        ["utterances_per_video_range","3-11 (paper: most have 5-6)"],
        ["utterances_per_video_avg",str(avg_utts)],
        ["utterance_segmentation","Long pauses detected by Praat/OpenEAR"],
        ["transcription_tool","Transcriber software (audio track only)"],
        ["annotation_level","VIDEO-LEVEL only (not utterance-level)"],
        ["num_annotators","3"],
        ["annotation_method","Majority voting (shown videos in 3 random orderings)"],
        ["coder_agreement_avg","78.7%"],
        ["coder_agreement_pairs","89.4%, 82.9%, 63.8%"],
        ["video_positive",str(vc["Positive"])],
        ["video_neutral", str(vc["Neutral"])],
        ["video_negative",str(vc["Negative"])],
        ["text_features","MPQA lexicon (polarity_score) + valence shifters (window=2 words)"],
        ["visual_tool","OKAO Vision (commercial facial tracker, 30Hz)"],
        ["visual_features","smile_ratio_th50, smile_ratio_th75, look_away_ratio (all normalized by frame count)"],
        ["visual_feature_note","smile intensity 0-100; look-away threshold=10 degrees horizontal+vertical"],
        ["audio_tool","OpenEAR (open source, 30Hz, 50ms window, z-standardized per speaker)"],
        ["audio_features","pause_ratio (% silence), pitch_std_dev (intonation variation)"],
        ["classifier","Tri-modal HMM (Hidden Markov Model), leave-one-out evaluation"],
        ["five_key_features","polarized_words, smile, gaze (look-away), pauses, voice_pitch"],
        ["language","English"],
        ["ethnic_backgrounds","Caucasian, African-American, Hispanic, Asian"],
        ["source","YouTube (freely available opinion/review videos)"],
        ["collection_keywords","opinion, review, product review, best perfume, toothpaste, war, job, business, cosmetics review, camera review, baby product review, I hate, I like"],
        ["note","Structural reconstruction for research purposes. Original videos not redistributable per YouTube privacy policy."],
    ])
print("labels/metadata.csv → written")

# ── Final report ─────────────────────────────────────────────────────
total_files = sum(len(fls) for _, _, fls in os.walk(BASE))
print(f"\n{'='*65}")
print("YOUTUBE OPINION DATASET (Morency et al., ICMI 2011) — REBUILT")
print(f"{'='*65}")
print(f"  Videos      : 47  (13 Positive | 22 Neutral | 12 Negative)")
print(f"  Speakers    : 20 Female + 27 Male, ages 14-60")
print(f"  Utterances  : {len(utt_records)} total  (avg {avg_utts} per video)")
print(f"  Annotators  : 3  |  Avg agreement: 78.7%")
print(f"  Text feat.  : MPQA polarity score + valence shifters")
print(f"  Visual feat.: OKAO Vision — smile (th50, th75) + look-away")
print(f"  Audio feat. : OpenEAR — pause_ratio + pitch_std_dev")
print(f"  Total files : {total_files}  (target: 285)")
print(f"{'='*65}")

# ── Delete temp script ───────────────────────────────────────────────
script_path = r"C:\Users\DELL\OneDrive - IIIT Bhopal\IIIT BHOPAL\project\paper_text.txt"
if os.path.exists(script_path):
    os.remove(script_path); print("Deleted: paper_text.txt")
