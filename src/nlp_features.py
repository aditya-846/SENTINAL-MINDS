"""
SentinelMind - src/nlp_features.py
NLP-based behavioural signal extractor for student forum / Discord posts.

RESEARCH BASIS:
  Coppersmith et al. (2014)           - Twitter depression detection
  Pennebaker (2011)                   - First-person pronoun use as depression marker
  Rude, Gortner & Pennebaker (2004)   - LIWC features in depressed students
  Resnik et al. (2015)                - CLPsych shared task
  Tausczik & Pennebaker (2010)        - Psychological meaning of words
  Harvey et al. (2011)               - Circadian disruption and mood
  Al-Mosaiwi & Johnstone (2018)       - Absolutist thinking and suicidal ideation

PRIVACY MODEL:
  Raw post text is NEVER stored or returned.
  Only numeric scores are extracted and passed downstream.
  All processing is local; nothing is sent to external APIs.
"""

import re
import math
from datetime import datetime
from typing import List, Optional

# ── Optional NLP libraries (fall back gracefully if not installed) ─────────────
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
    HAS_VADER = True
except ImportError:
    HAS_VADER = False

try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except ImportError:
    HAS_TEXTBLOB = False


# ── LIWC-inspired word lists ───────────────────────────────────────────────────
# Derived from open-source approximations of Pennebaker's LIWC dictionary.

FIRST_PERSON_SINGULAR = {
    "i", "im", "ive", "ill", "id",
    "i'm", "i've", "i'll", "i'd",
    "me", "my", "mine", "myself",
}

FIRST_PERSON_PLURAL = {
    "we", "we're", "we've", "we'll",
    "our", "ours", "ourselves", "us",
}

NEGATIVE_AFFECT = {
    "hate", "awful", "terrible", "horrible", "worst", "bad", "sad",
    "unhappy", "depressed", "miserable", "hopeless", "worthless",
    "useless", "failure", "failed", "failing", "impossible", "never",
    "pointless", "meaningless", "exhausted", "tired", "overwhelmed",
    "stressed", "anxious", "scared", "afraid", "lonely", "alone",
    "isolated", "empty", "numb", "broken", "can't",
}

# Absolutist words - strongly predictive of suicidal ideation
# Source: Al-Mosaiwi & Johnstone (2018)
ABSOLUTIST_WORDS = {
    "always", "never", "nothing", "everything", "completely", "totally",
    "absolutely", "everyone", "no one", "nobody", "forever", "all",
    "every", "entire", "whole", "only", "must", "impossible",
}

DISTRESS_SIGNALS = {
    "help", "please", "anyone", "somebody", "confused", "lost",
    "struggling", "stuck", "give up", "giving up", "quit", "done",
    "over it", "can't do this", "too much", "falling behind",
    "behind on", "missed", "didn't submit", "haven't submitted",
}

ACADEMIC_DISENGAGEMENT = {
    "skip", "skipped", "skipping", "didn't go", "not going", "absent",
    "late", "extension", "dropped", "no point", "why bother",
    "won't submit", "not attending",
}

FUTURE_MARKERS = {
    "will", "gonna", "going to", "plan", "planning", "tomorrow",
    "next week", "soon", "eventually", "later", "after",
}

PAST_MARKERS = {
    "was", "were", "had", "used to", "before", "previously",
    "ago", "yesterday", "last week", "back when", "remember when",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return [t for t in text.split() if t]


def _count_matches(tokens: List[str], word_set: set) -> int:
    count = sum(1 for t in tokens if t in word_set)
    # Also check bigrams for multi-word phrases
    for i in range(len(tokens) - 1):
        if tokens[i] + " " + tokens[i + 1] in word_set:
            count += 1
    return count


def _parse_timestamp(ts: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            continue
    return None


def _variance(values: list) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def _linear_trend(values: list) -> float:
    """Least-squares slope. Negative = declining over time."""
    n = len(values)
    if n < 2:
        return 0.0
    xm = (n - 1) / 2
    ym = sum(values) / n
    num = sum((i - xm) * (values[i] - ym) for i in range(n))
    den = sum((i - xm) ** 2 for i in range(n))
    return num / den if den else 0.0


def _sentiment(text: str) -> dict:
    """
    Sentiment score in [-1, 1].
    Uses VADER -> TextBlob -> keyword fallback.
    """
    if HAS_VADER:
        s = _vader.polarity_scores(text)
        return {"compound": s["compound"], "neg": s["neg"],
                "pos": s["pos"], "method": "vader"}
    if HAS_TEXTBLOB:
        p = TextBlob(text).sentiment.polarity
        return {"compound": p, "neg": abs(min(p, 0)),
                "pos": max(p, 0), "method": "textblob"}
    # Keyword fallback
    tokens = _tokenize(text)
    ratio = _count_matches(tokens, NEGATIVE_AFFECT) / max(len(tokens), 1)
    return {"compound": -min(ratio * 5, 1.0), "neg": ratio,
            "pos": 0.0, "method": "keyword"}


def _compute_nlp_risk(
    avg_sentiment, min_sentiment, sentiment_trend,
    fp_singular_ratio, neg_affect_ratio, absolutist_ratio,
    distress_ratio, disengagement_ratio, future_ratio,
    late_night_ratio, length_trend,
) -> float:
    """Weighted composite NLP risk score in [0, 1]."""
    s = 0.0
    s += max(0, -avg_sentiment) * 0.20
    s += max(0, -min_sentiment - 0.3) * 0.10
    s += max(0, -sentiment_trend * 10) * 0.10
    s += min(fp_singular_ratio / 20, 1) * 0.12
    s += min(neg_affect_ratio / 10, 1) * 0.10
    s += min(absolutist_ratio / 8, 1) * 0.12   # highest weight - crisis signal
    s += min(distress_ratio / 6, 1) * 0.10
    s += min(disengagement_ratio / 4, 1) * 0.06
    s += late_night_ratio * 0.06
    s += max(0, -length_trend / 5) * 0.04
    return min(s, 1.0)


# ── Main extractor ────────────────────────────────────────────────────────────

def extract_nlp_features(posts: List[str], timestamps: List[str] = None) -> dict:
    """
    Extract NLP mental-health risk features from a list of text posts.

    Args:
        posts:      List of raw text strings (forum posts, Discord messages).
        timestamps: Optional ISO timestamp strings, one per post.

    Returns:
        dict of numeric features only. No raw text is included.
    """
    if not posts:
        return _empty_features()

    n_posts    = len(posts)
    all_text   = " ".join(posts)
    all_tokens = _tokenize(all_text)
    n_tokens   = max(len(all_tokens), 1)

    # Per-post sentiment
    sents     = [_sentiment(p) for p in posts]
    compounds = [s["compound"] for s in sents]

    avg_sentiment      = sum(compounds) / n_posts
    min_sentiment      = min(compounds)
    sentiment_variance = _variance(compounds)
    sentiment_trend    = _linear_trend(compounds)

    # LIWC ratios (per 100 words, following LIWC convention)
    p100 = 100.0 / n_tokens
    fp_singular_ratio    = _count_matches(all_tokens, FIRST_PERSON_SINGULAR) * p100
    fp_plural_ratio      = _count_matches(all_tokens, FIRST_PERSON_PLURAL)   * p100
    neg_affect_ratio     = _count_matches(all_tokens, NEGATIVE_AFFECT)       * p100
    absolutist_ratio     = _count_matches(all_tokens, ABSOLUTIST_WORDS)      * p100
    distress_ratio       = _count_matches(all_tokens, DISTRESS_SIGNALS)      * p100
    disengagement_ratio  = _count_matches(all_tokens, ACADEMIC_DISENGAGEMENT)* p100
    future_ratio         = _count_matches(all_tokens, FUTURE_MARKERS)        * p100
    past_ratio           = _count_matches(all_tokens, PAST_MARKERS)          * p100

    # Post length patterns
    lengths      = [len(p.split()) for p in posts]
    avg_len      = sum(lengths) / n_posts
    len_variance = _variance(lengths)
    len_trend    = _linear_trend(lengths)

    # Volume drop: compare first half vs second half
    mid            = max(n_posts // 2, 1)
    first_half_avg = sum(lengths[:mid]) / mid
    second_half_avg= sum(lengths[mid:]) / max(n_posts - mid, 1)
    volume_drop    = max(0, first_half_avg - second_half_avg)

    # Posting time analysis
    late_night_ratio    = 0.0
    hour_variance       = 0.0
    parsed_hours        = []

    if timestamps:
        for ts in timestamps[:n_posts]:
            dt = _parse_timestamp(str(ts))
            if dt:
                parsed_hours.append(dt.hour)
    if parsed_hours:
        late = sum(1 for h in parsed_hours if h >= 23 or h <= 4)
        late_night_ratio = late / len(parsed_hours)
        hour_variance    = _variance(parsed_hours)

    nlp_risk_score = _compute_nlp_risk(
        avg_sentiment, min_sentiment, sentiment_trend,
        fp_singular_ratio, neg_affect_ratio, absolutist_ratio,
        distress_ratio, disengagement_ratio, future_ratio,
        late_night_ratio, len_trend,
    )

    return {
        # Sentiment
        "avg_sentiment_compound":        round(avg_sentiment, 4),
        "min_sentiment_compound":        round(min_sentiment, 4),
        "sentiment_variance":            round(sentiment_variance, 4),
        "sentiment_trend_slope":         round(sentiment_trend, 4),
        # LIWC
        "first_person_singular_per100":  round(fp_singular_ratio, 2),
        "first_person_plural_per100":    round(fp_plural_ratio, 2),
        "negative_affect_per100":        round(neg_affect_ratio, 2),
        "absolutist_words_per100":       round(absolutist_ratio, 2),
        "distress_language_per100":      round(distress_ratio, 2),
        "disengagement_language_per100": round(disengagement_ratio, 2),
        "future_orientation_per100":     round(future_ratio, 2),
        "past_rumination_per100":        round(past_ratio, 2),
        # Volume / length
        "avg_post_length_words":         round(avg_len, 1),
        "post_length_variance":          round(len_variance, 2),
        "post_length_trend_slope":       round(len_trend, 4),
        "post_volume_drop":              round(volume_drop, 2),
        "n_posts_analyzed":              n_posts,
        # Temporal
        "late_night_post_ratio":         round(late_night_ratio, 3),
        "posting_hour_variance":         round(hour_variance, 2),
        # Composite
        "nlp_risk_score":                round(nlp_risk_score, 4),
        "sentiment_method":              sents[0].get("method", "unknown"),
    }


def build_nlp_risk_summary(features: dict) -> dict:
    """
    Convert extracted NLP features into human-readable flags,
    a risk tier, and a risk_boost value (added to behavioral score).

    risk_boost is capped at 0.30 - NLP is a supplement, not primary signal.
    """
    flags = []
    boost = 0.0
    recs  = []

    if features.get("avg_sentiment_compound", 0) < -0.4:
        flags.append({
            "signal":   "Persistently negative forum tone",
            "value":    features["avg_sentiment_compound"],
            "severity": "high",
            "research": "Coppersmith et al. (2014)",
        })
        boost += 0.08

    if features.get("sentiment_trend_slope", 0) < -0.05:
        flags.append({
            "signal":   "Sentiment worsening over time",
            "value":    features["sentiment_trend_slope"],
            "severity": "high",
            "research": "Resnik et al. (2015)",
        })
        boost += 0.07

    if features.get("first_person_singular_per100", 0) > 8.0:
        flags.append({
            "signal":   "Elevated first-person singular pronoun use",
            "value":    features["first_person_singular_per100"],
            "severity": "medium",
            "research": "Pennebaker (2011) — marker of depression",
        })
        boost += 0.05

    if features.get("negative_affect_per100", 0) > 5.0:
        flags.append({
            "signal":   "High negative affect language",
            "value":    features["negative_affect_per100"],
            "severity": "medium",
            "research": "Rude, Gortner & Pennebaker (2004)",
        })
        boost += 0.05

    if features.get("absolutist_words_per100", 0) > 4.0:
        flags.append({
            "signal":   "Absolutist thinking detected (always/never/nothing)",
            "value":    features["absolutist_words_per100"],
            "severity": "high",
            "research": "Al-Mosaiwi & Johnstone (2018) — linked to suicidal ideation",
        })
        boost += 0.10
        recs.append("Counselor review recommended — absolutist language detected")

    if features.get("distress_language_per100", 0) > 3.0:
        flags.append({
            "signal":   "Active distress signals in language",
            "value":    features["distress_language_per100"],
            "severity": "high",
            "research": "CLPsych shared task (2015-2022)",
        })
        boost += 0.08
        recs.append("Peer support or counselor outreach recommended")

    if features.get("disengagement_language_per100", 0) > 2.0:
        flags.append({
            "signal":   "Academic disengagement language",
            "value":    features["disengagement_language_per100"],
            "severity": "medium",
            "research": "Tausczik & Pennebaker (2010)",
        })
        boost += 0.04

    if features.get("future_orientation_per100", 0) < 1.0:
        flags.append({
            "signal":   "Near-absent future-tense usage (hopelessness proxy)",
            "value":    features["future_orientation_per100"],
            "severity": "medium",
            "research": "Tausczik & Pennebaker (2010)",
        })
        boost += 0.05

    if features.get("late_night_post_ratio", 0) > 0.35:
        flags.append({
            "signal":   "Frequent late-night posting (sleep disruption)",
            "value":    features["late_night_post_ratio"],
            "severity": "medium",
            "research": "Harvey et al. (2011) — circadian disruption precedes mood episodes",
        })
        boost += 0.04

    if features.get("post_length_trend_slope", 0) < -2.0:
        flags.append({
            "signal":   "Declining post length (withdrawal signal)",
            "value":    features["post_length_trend_slope"],
            "severity": "low",
            "research": "Resnik et al. (2015)",
        })
        boost += 0.02

    boost = min(boost, 0.30)

    if boost >= 0.20:
        tier = "elevated"
        recs.insert(0, "Multiple NLP risk signals — recommend counselor review")
    elif boost >= 0.10:
        tier = "moderate"
        recs.append("Monitor forum engagement over coming week")
    else:
        tier = "low"

    return {
        "nlp_risk_tier":   tier,
        "risk_boost":      round(boost, 4),
        "flags":           flags,
        "recommendations": list(dict.fromkeys(recs)),
        "n_flags":         len(flags),
    }


def _empty_features() -> dict:
    return {k: 0 if k != "sentiment_method" else "none"
            for k in [
                "avg_sentiment_compound", "min_sentiment_compound",
                "sentiment_variance", "sentiment_trend_slope",
                "first_person_singular_per100", "first_person_plural_per100",
                "negative_affect_per100", "absolutist_words_per100",
                "distress_language_per100", "disengagement_language_per100",
                "future_orientation_per100", "past_rumination_per100",
                "avg_post_length_words", "post_length_variance",
                "post_length_trend_slope", "post_volume_drop",
                "n_posts_analyzed", "late_night_post_ratio",
                "posting_hour_variance", "nlp_risk_score",
                "sentiment_method",
            ]}


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    healthy = [
        "Submitted the assignment this morning, feeling good about it",
        "Study group was really helpful today, covered most of the syllabus",
        "Looking forward to the lab session tomorrow",
        "We finished the project ahead of schedule, great teamwork",
        "Planning to revise chapters 4 and 5 before the exam next week",
    ]
    at_risk = [
        "i honestly can't keep up with any of this anymore, it's too much",
        "submitted late again. i don't even know why i bother",
        "nobody ever helps me in this course, feels completely pointless",
        "i never understand anything in class, always lost and confused",
        "been up since 3am, still nothing makes sense. giving up on this",
        "i hate everything about this semester, just want it to be over",
    ]
    ts = [
        "2024-10-01T02:34:00", "2024-10-03T23:58:00",
        "2024-10-05T01:12:00", "2024-10-07T03:45:00",
        "2024-10-09T00:22:00", "2024-10-11T02:50:00",
    ]

    print("\nNLP Feature Extractor Demo")
    print("=" * 55)
    for label, posts, t in [("HEALTHY", healthy, []), ("AT-RISK", at_risk, ts)]:
        f = extract_nlp_features(posts, t)
        s = build_nlp_risk_summary(f)
        print(f"\n  [{label}]")
        print(f"    NLP risk score  : {f['nlp_risk_score']:.3f}")
        print(f"    Avg sentiment   : {f['avg_sentiment_compound']:.3f}")
        print(f"    1st person sing : {f['first_person_singular_per100']:.1f}/100")
        print(f"    Absolutist words: {f['absolutist_words_per100']:.1f}/100")
        print(f"    Late-night posts: {f['late_night_post_ratio']*100:.0f}%")
        print(f"    Risk tier       : {s['nlp_risk_tier'].upper()}")
        print(f"    Risk boost      : +{s['risk_boost']:.3f}")
