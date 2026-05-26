# SentinelMind — AI-Powered Early Detection System for Student Mental Health

> Detecting at-risk students before crisis strikes, using multi-domain behavioural anomaly detection, privacy-preserving federated learning, and research-backed NLP tone analysis.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Our Solution](#2-our-solution)
3. [System Architecture](#3-system-architecture)
4. [Complete File Structure](#4-complete-file-structure)
5. [How to Run](#5-how-to-run)
6. [Feature Set & Research Backing](#6-feature-set--research-backing)
7. [Machine Learning Model](#7-machine-learning-model)
8. [NLP Tone Analysis](#8-nlp-tone-analysis)
9. [Federated Learning Architecture](#9-federated-learning-architecture)
10. [PES SRN Integration](#10-pes-srn-integration)
11. [Risk Tier System](#11-risk-tier-system)
12. [Dashboard](#12-dashboard)
13. [API Reference](#13-api-reference)
14. [Testing](#14-testing)
15. [Ethics & Privacy](#15-ethics--privacy)
16. [Research Citations](#16-research-citations)
17. [Roadmap & Improvement Ideas](#17-roadmap--improvement-ideas)

---

## 1. Problem Statement

Mental health crises among students develop **gradually and silently**. Early behavioural indicators appear weeks or months before a crisis escalates — declining grades, attendance drops, social withdrawal, erratic sleep, digital disengagement — but no single signal is alarming on its own.

Educational institutions currently have no system to **correlate these signals across domains** and identify the compounding pattern that precedes a crisis. By the time a student reaches a counsellor, the situation is often already severe.

**The insight:** It is not one signal that matters. It is the *combination* of many weak signals that, together, form a clear pattern an Isolation Forest can detect.

---

## 2. Our Solution

SentinelMind is a **multi-domain anomaly detection system** that:

- Ingests 28 behavioural features spanning academic, digital, physical, social, and contextual domains
- Trains an **Isolation Forest** on 100,000 normal student records to learn what "typical" looks like
- Scores new student snapshots in real time and produces a **risk score (0–1)** and **risk tier**
- Explains *which* signals are driving the score with contributing factors and recommendations
- Supplements behavioural signals with **NLP tone analysis** from forum/Discord posts (privacy-safe: only numeric scores are stored, never raw text)
- Uses a **federated learning architecture** so raw data never leaves its origin system
- Integrates PES University **SRN parsing** for institutional deployment

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                             │
│  LMS (Moodle)   Campus Card   Counselling DB   Forum Posts      │
└──────┬───────────────┬──────────────┬───────────────┬──────────┘
       │               │              │               │
       ▼               ▼              ▼               ▼
┌──────────────┐ ┌──────────┐ ┌──────────┐ ┌─────────────────┐
│ local_trainer│ │local_     │ │local_    │ │ nlp_features.py │
│ --node lms   │ │trainer   │ │trainer   │ │ (VADER + LIWC)  │
│              │ │--node    │ │--node    │ │ numeric signals  │
│              │ │campus    │ │social    │ │ only — no text  │
└──────┬───────┘ └────┬─────┘ └────┬─────┘ └────────┬────────┘
       │              │             │                │
       └──────────────┴─────────────┘                │
                      │  model updates (JSON)         │
                      ▼                               │
             ┌─────────────────┐                      │
             │  aggregator.py  │◄─────────────────────┘
             │  FedAvg (global │
             │  threshold)     │
             └────────┬────────┘
                      │ global_model.json
                      ▼
             ┌─────────────────┐
             │  inference.py   │  ← predict(student_data)
             │  IsolationForest│
             └────────┬────────┘
                      │ RiskAssessment
                      ▼
             ┌─────────────────┐
             │    api.py       │  ← Flask REST API
             │  localhost:5000 │
             └────────┬────────┘
                      │ JSON
                      ▼
             ┌─────────────────┐
             │  dashboard/     │  ← index.html (Chart.js)
             │  index.html     │
             └─────────────────┘
```

---

## 4. Complete File Structure

```
sentinal_minds/
│
├── generate_data.py          ← Generate 100k normal + 5k anomalous records
├── train_model.py            ← Train Isolation Forest, save models/
├── api.py                    ← Flask REST API (bridges model ↔ dashboard)
├── requirements.txt          ← All pip dependencies
├── README.md                 ← This file
│
├── data/
│   ├── normal_students.json      (100,000 records — generated)
│   ├── anomalous_students.json   (5,000 records — generated)
│   └── all_students.json         (105,000 combined — generated)
│
├── models/
│   ├── isolation_forest.pkl      (trained model — generated)
│   ├── scaler.pkl                (StandardScaler — generated)
│   ├── features.json             (feature list — generated)
│   └── score_stats.json          (score calibration — generated)
│
├── src/
│   ├── inference.py          ← predict() → RiskAssessment dataclass
│   ├── srn_utils.py          ← parse_srn("PES1UG24AM188") → metadata
│   └── nlp_features.py       ← extract_nlp_features(posts) → numeric signals
│
├── federated/
│   ├── local_trainer.py      ← Train local node, export model update JSON
│   ├── aggregator.py         ← FedAvg: merge node updates → global model
│   └── updates/              ← Node update files (created at runtime)
│   └── global/               ← global_model.json (created at runtime)
│
├── tests/
│   ├── test_inference.py     ← 24 unit tests for predict() + SRN parser
│   └── test_nlp.py           ← 26 unit tests for NLP feature extractor
│
└── dashboard/
    └── index.html            ← Dark-themed dashboard, auto-connects to API
```

---

## 5. How to Run

### Prerequisites

```powershell
pip install -r requirements.txt
```

### Step 1 — Generate training data

```powershell
python generate_data.py
# Takes ~60 seconds
# Creates data/normal_students.json (100k records)
# Creates data/anomalous_students.json (5k records)
```

### Step 2 — Train the model

```powershell
python train_model.py
# Takes ~1–2 minutes
# Creates models/isolation_forest.pkl
# Precision: ~98.3%  |  ROC-AUC: ~0.9999
```

### Step 3 — Start the API server

```powershell
python api.py
# Starts Flask server at http://localhost:5000
# Keep this terminal open
```

### Step 4 — Open the dashboard

```powershell
start frontend/student.html
# The UI will connect to http://localhost:5000
# If you want to log in as a mentor, open frontend/mentor.html
# If you want to log in as a student, open frontend/student.html
```

### Step 5 — Run tests (optional)

```powershell
python tests/test_inference.py   # 24 tests for model pipeline
python tests/test_nlp.py         # 26 tests for NLP extractor
```

### Step 6 — Run federated learning demo (optional)

```powershell
python federated/local_trainer.py --node lms
python federated/local_trainer.py --node campus
python federated/local_trainer.py --node social
python federated/aggregator.py
```

---

## 6. Feature Set & Research Backing

### Academic Domain (7 features)

| Feature | Risk signal | Research |
|---------|-------------|----------|
| `gpa` | Current semester GPA | Failout predictor (Tinto, 1975) |
| `gpa_previous_semester` | Used to compute GPA delta | Temporal self-appraisal (Wilson & Ross, 2001) |
| `attendance_rate` | % classes attended | Highest single predictor (Credé et al., 2010) |
| `assignment_submission_rate` | % tasks submitted on time | Academic self-efficacy (Bandura, 1997) |
| `late_submission_rate` | % submissions past deadline | Procrastination-anxiety link (Steel, 2007) |
| `grade_trend_slope` | Slope of last 4 assessment scores | Declining trajectory precedes crisis |
| `exam_scores_avg` | Average across assessments | Direct academic performance |

### Digital / LMS Domain (4 features)

| Feature | Risk signal | Research |
|---------|-------------|----------|
| `lms_logins_per_week` | Platform engagement | Digital withdrawal precedes disengagement |
| `forum_posts_per_week` | Academic social engagement | Community of inquiry (Garrison et al., 2000) |
| `avg_session_duration_min` | Depth of engagement | Superficial vs deep learning proxy |
| `login_time_variance_hours` | **Sleep disruption proxy** | Harvey et al. (2011) — circadian disruption precedes mood episodes |

### Physical / Campus Domain (5 features)

| Feature | Risk signal | Research |
|---------|-------------|----------|
| `library_visits_per_week` | Campus engagement | Physical presence indicator |
| `dining_swipes_per_week` | Meal regularity | Nutritional neglect + isolation signal |
| `gym_visits_per_week` | Physical activity | Exercise-mood correlation (Blumenthal et al., 1999) |
| `club_participation_count` | Extracurricular engagement | Sense of belonging (Strayhorn, 2012) |
| `campus_events_attended` | Community participation | Social integration (Tinto, 1975) |

### Social Domain (4 features)

| Feature | Risk signal | Research |
|---------|-------------|----------|
| `peer_interaction_score` | Quality of peer relationships | Perceived social support (Cohen & Wills, 1985) |
| `avg_email_response_hours` | Communication latency | Responsiveness drop = withdrawal signal |
| `counseling_visits_semester` | Help-seeking behaviour | Help-seeking gap (Eisenberg et al., 2011) |
| `academic_advisor_meetings` | Institutional engagement | Academic integration (Tinto, 1975) |

### Contextual / Stress Domain (2 features)

| Feature | Risk signal | Research |
|---------|-------------|----------|
| `financial_stress_flag` | Economic stressor | Allostatic load (McEwen, 1998) |
| `recent_life_event_flag` | Major life disruption | Life event stress (Holmes & Rahe, 1967) |

### Engineered Features (6 derived at inference time)

| Feature | Formula | Purpose |
|---------|---------|---------|
| `gpa_delta` | `gpa - gpa_previous_semester` | Captures sudden decline |
| `digital_engagement_score` | Composite of 3 LMS features | Unified digital presence |
| `physical_engagement_score` | Composite of 3 campus features | Unified physical presence |
| `social_engagement_score` | Composite of 3 social features | Unified social presence |
| `submission_health` | `submission_rate - late_rate` | Net academic compliance |
| `communication_score` | `1 - (email_hours / 120)` | Normalised responsiveness |

---

## 7. Machine Learning Model

### Algorithm: Isolation Forest

Isolation Forest (Liu et al., 2008) is an **unsupervised anomaly detection** algorithm that works by:
1. Randomly selecting a feature and a split value within the feature range
2. Recursively partitioning the data until each point is isolated
3. Anomalies are isolated **faster** (shorter path length) than normal points

**Why Isolation Forest for this problem:**
- Unsupervised — does not require labelled mental health data (which is scarce and sensitive)
- Scales to 100k+ records without degradation
- Inherently handles multi-domain feature combinations
- Produces a continuous anomaly score, not just binary classification
- Explainable via feature contribution analysis

### Training Configuration

```
n_estimators:   200
contamination:  0.0476  (5000 / 105000)
max_samples:    256
random_state:   42
```

### Performance

| Metric | Value |
|--------|-------|
| Precision | 98.3% |
| Recall | 98.3% |
| F1 Score | 98.3% |
| ROC-AUC | 0.9999 |

### Score Calibration

Raw Isolation Forest scores are normalised to [0, 1]:

```
risk = clip( (raw_score - SCORE_MAX) / (SCORE_MIN - SCORE_MAX), 0.0, 1.0 )

Where:
  SCORE_MAX = -0.39  (normal zone boundary → maps to 0.0)
  SCORE_MIN = -0.71  (deep anomaly zone   → maps to 1.0)
```

### Anomaly Patterns in Training Data

Five distinct at-risk profiles were generated to train the model:

| Pattern | Key signals |
|---------|-------------|
| `academic_decline` | GPA drop, low attendance, rising late submissions |
| `social_withdrawal` | Low peer score, zero clubs/events, reduced dining |
| `digital_withdrawal` | Near-zero LMS logins, no forum posts |
| `sleep_disruption` | High login time variance, late submissions, irregular meal times |
| `multi_domain_collapse` | All domains degrading simultaneously (most severe) |

---

## 8. NLP Tone Analysis

**File:** `src/nlp_features.py`

### Privacy Architecture

```
Student posts on forum/Discord
         ↓
NLP pipeline runs locally on server (NEVER sent to cloud)
         ↓
Extracts 20 numeric signals from text
         ↓
Raw text is discarded — only numbers are stored
         ↓
Numeric signals supplement behavioural features in the Isolation Forest
```

### Extracted Features (20 signals)

**Sentiment signals:**
- `avg_sentiment_compound` — mean VADER/TextBlob compound score across posts
- `min_sentiment_compound` — worst single-post sentiment
- `sentiment_variance` — mood instability indicator
- `sentiment_trend_slope` — is sentiment getting worse over time?

**LIWC-inspired linguistic features (per 100 words):**
- `first_person_singular_per100` — "I", "me", "my", "myself" frequency (depression marker)
- `first_person_plural_per100` — "we", "our", "us" frequency (low = isolation)
- `negative_affect_per100` — negative emotion word density
- `absolutist_words_per100` — "always", "never", "nothing", "everyone" (crisis signal)
- `distress_language_per100` — "can't", "give up", "too much", "falling behind"
- `disengagement_language_per100` — "skip", "absent", "no point", "won't submit"
- `future_orientation_per100` — future-tense usage (low = hopelessness)
- `past_rumination_per100` — excessive past-tense usage

**Volume & length patterns:**
- `avg_post_length_words` — verbosity baseline
- `post_length_trend_slope` — declining verbosity = withdrawal signal
- `post_volume_drop` — first-half vs second-half average length

**Temporal patterns:**
- `late_night_post_ratio` — % posts between 11pm–4am (sleep disruption proxy)
- `posting_hour_variance` — circadian irregularity

**Composite:**
- `nlp_risk_score` — weighted composite of all above signals

### Sentiment Engine

Uses **VADER** (Valence Aware Dictionary and sEntiment Reasoner) as primary engine — designed specifically for social media / informal text. Falls back to **TextBlob** if VADER is unavailable, then to keyword ratio as a final fallback.

---

## 9. Federated Learning Architecture

**Files:** `federated/local_trainer.py`, `federated/aggregator.py`

Based on: **McMahan et al. (2017) — "Communication-Efficient Learning of Deep Networks from Decentralized Data"** (the FedAvg paper)

### Core Principle

Instead of centralising student data, the model *travels to the data*:

```
LMS node          → trains locally → sends model update JSON
Campus card node  → trains locally → sends model update JSON
Counselling node  → trains locally → sends model update JSON
Forum/NLP node    → extracts signals → sends model update JSON
                                            ↓
                              aggregator.py (FedAvg)
                              Weighted average of all updates
                              Global threshold = Σ(weight_i × threshold_i)
                                            ↓
                              global_model.json
                              (used by inference.py at runtime)
```

### What travels between nodes (safe to share)

- Learned decision threshold offset
- Per-feature importance approximation (depth-based, no data revealed)
- Scaler mean/std for feature alignment
- Estimator tree structure statistics

### What NEVER leaves a node

- Any student record
- Any raw feature value
- Any identifiable information

### FedAvg Weighting

Each node's contribution is weighted by its number of training samples:

```
weight_i = samples_i / Σ(samples_all_nodes)
global_threshold = Σ(weight_i × threshold_i)
```

---

## 10. PES SRN Integration

**File:** `src/srn_utils.py`

### SRN Format

```
PES1UG24AM188
^^^^              Campus code   (PES1 = RR/Banashankari, PES2 = EC Campus)
    ^^            Level         (UG = Undergraduate, PG = Postgraduate)
      ^^          Joining year  (24 = 2024 batch)
        ^^        Branch code   (AM, CS, EC, ME, ...)
          ^^^     Roll number
```

### Branch Code Map

| Code | Branch |
|------|--------|
| AM | AI & Machine Learning |
| CS | Computer Science & Engineering |
| EC | Electronics & Communication |
| ME | Mechanical Engineering |
| CV | Civil Engineering |
| BT | Biotechnology |
| DS | Data Science |
| IS | Information Science & Engineering |
| CY | Cybersecurity |
| RO | Robotics & Automation |

### Usage

```python
from src.srn_utils import parse_srn, enrich_student_with_srn

meta = parse_srn("PES1UG24AM188")
# → { campus: "RR Campus", branch: "AI & Machine Learning",
#     joining_year: 2024, year_of_study: 2, is_final_year: False, ... }

student = enrich_student_with_srn({"srn": "PES1UG24AM188", "gpa": 2.1, ...})
# → Adds student_id, program, year_of_study, srn_meta
```

---

## 11. Risk Tier System

| Tier | Score Range | Action |
|------|-------------|--------|
| 🔴 Critical | ≥ 0.75 | Immediate counsellor referral, notify student support coordinator |
| 🟠 Elevated | 0.55 – 0.74 | Proactive wellness check-in within 48 hours |
| 🟡 Moderate | 0.40 – 0.54 | Monitor closely; advisor follow-up recommended |
| 🟢 Low | 0.00 – 0.39 | Normal range; no action needed |

---

## 12. Dashboard

**File:** `dashboard/index.html`

- Dark-themed, Chart.js powered
- **Auto-detects API:** shows `● Live Model` (green) if `api.py` is running, `● Demo Mode` (amber) otherwise
- Risk distribution donut chart
- Top contributing factors bar chart
- Risk by academic programme bar chart
- Student register table with search, tier filter, pagination
- Click any student row → detail panel with score, factors, recommendations, and referral button
- Batch-scores all students via `/predict_batch` on load (in chunks of 50)

---

## 13. API Reference

Start server: `python api.py` → `http://localhost:5000`

### GET /health

```json
{ "status": "ok", "model": "SentinelMind IsolationForest v1" }
```

### POST /predict

Single student risk assessment.

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"srn": "PES1UG24AM188", "gpa": 2.1, "attendance_rate": 0.55, ...}'
```

Response:
```json
{
  "student_id": "PES1UG24AM188",
  "risk_score": 0.8312,
  "risk_tier": "critical",
  "flagged": true,
  "contributing_factors": [
    {"factor": "Low GPA", "value": 2.1, "severity": "high"},
    {"factor": "Low attendance rate", "value": "55%", "severity": "high"}
  ],
  "recommendations": [
    "URGENT: Immediate counseling referral required",
    "Schedule academic support meeting immediately"
  ],
  "raw_features": { ... }
}
```

### POST /predict_batch

```bash
curl -X POST http://localhost:5000/predict_batch \
  -H "Content-Type: application/json" \
  -d '[{"srn": "PES1UG24AM188", ...}, {"srn": "PES2UG22CS045", ...}]'
```

### POST /nlp_analyze

```bash
curl -X POST http://localhost:5000/nlp_analyze \
  -H "Content-Type: application/json" \
  -d '{
    "srn": "PES1UG24AM188",
    "posts": [
      "i cant keep up with any of this anymore",
      "submitted late again, i dont even know why i bother"
    ],
    "timestamps": ["2024-10-01T02:34:00", "2024-10-03T23:58:00"]
  }'
```

### POST /predict_full

Combined behavioural + NLP pipeline. Include `forum_posts` and `post_timestamps` alongside standard features. NLP risk boost is added to the behavioural score (capped at +0.30).

---

## 14. Testing

```powershell
# Inference & SRN tests (24 tests)
python tests/test_inference.py

# NLP feature extractor tests (26 tests)
python tests/test_nlp.py

# Or run everything with pytest
python -m pytest tests/ -v
```

Test coverage includes:

- Risk score always in [0.0, 1.0]
- Critical students score > 0.70
- Healthy students score < 0.50
- All risk tiers are valid values
- SRN parsing correctness for all branch codes
- NLP: at-risk posts always score higher than healthy posts
- NLP: late-night timestamps correctly detected
- Empty input handling (no crashes)
- JSON serialisability of all outputs

---

## 15. Ethics & Privacy

### Data Minimisation
Only anonymised, aggregate behavioural indicators are processed. No names, photos, or direct identifiers travel through the system.

### Consent & Transparency
Students must be informed that behavioural data is used for wellbeing monitoring. Opt-out must be available.

### No Diagnosis
SentinelMind is a **screening and triage tool**, not a diagnostic system. Risk scores must be reviewed by trained counsellors before any intervention.

### Human in the Loop
All referrals require counsellor confirmation. The system generates alerts; humans make decisions.

### NLP Privacy
Forum post text is processed locally, in memory. Only numeric signals are retained. Raw text is never stored, logged, or transmitted.

### Federated Architecture
Raw student data never leaves its origin institution. Only privacy-safe model parameters travel between nodes.

### Bias Monitoring
The model should be regularly audited for differential false-positive rates across demographic groups (year of study, programme, housing type).

---

## 16. Research Citations

### Core Model Architecture

- **Liu, F.T., Ting, K.M., & Zhou, Z.H. (2008).** Isolation forest. *Proceedings of the 8th IEEE International Conference on Data Mining*, 413–422.

### Federated Learning

- **McMahan, H.B., Moore, E., Ramage, D., Hampson, S., & Arcas, B.A. (2017).** Communication-efficient learning of deep networks from decentralized data. *Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS)*.

### NLP & Mental Health

- **Coppersmith, G., Dredze, M., & Harman, C. (2014).** Quantifying mental health signals in Twitter. *Proceedings of the ACL Workshop on Computational Linguistics and Clinical Psychology (CLPsych)*.
- **Pennebaker, J.W. (2011).** *The Secret Life of Pronouns: What Our Words Say About Us.* Bloomsbury Press. — First-person singular pronoun use as depression marker.
- **Rude, S., Gortner, E.M., & Pennebaker, J.W. (2004).** Language use of depressed and depression-vulnerable college students. *Cognition & Emotion, 18*(8), 1121–1133.
- **Tausczik, Y.R., & Pennebaker, J.W. (2010).** The psychological meaning of words: LIWC and computerized text analysis methods. *Journal of Language and Social Psychology, 29*(1), 24–54.
- **Resnik, P., Armstrong, W., Claudino, L., & Nguyen, T. (2015).** The University of Maryland CLPsych 2015 Shared Task System. *Proceedings of the 2nd Workshop on Computational Linguistics and Clinical Psychology (CLPsych)*.
- **Al-Mosaiwi, M., & Johnstone, T. (2018).** In an absolute state: Elevated use of absolutist words is a marker specific to anxiety, depression, and suicidal ideation. *Clinical Psychological Science, 6*(4), 529–542. — Absolutist thinking as crisis signal.

### Sleep & Circadian Research

- **Harvey, A.G., Murray, G., Chandler, R.A., & Soehner, A. (2011).** Sleep disturbance as transdiagnostic: Consideration of neurobiological mechanisms. *Clinical Psychology Review, 31*(2), 225–235.

### Academic Performance Predictors

- **Credé, M., Roch, S.G., & Kieszczynka, U.M. (2010).** Class attendance in college: A meta-analytic review of the relationship of class attendance with grades and student characteristics. *Review of Educational Research, 80*(2), 272–295.
- **Bandura, A. (1997).** *Self-Efficacy: The Exercise of Control.* W.H. Freeman. — Academic self-efficacy as predictor of engagement.
- **Tinto, V. (1975).** Dropout from higher education: A theoretical synthesis of recent research. *Review of Educational Research, 45*(1), 89–125.

### Social Support & Belonging

- **Cohen, S., & Wills, T.A. (1985).** Stress, social support, and the buffering hypothesis. *Psychological Bulletin, 98*(2), 310–357.
- **Strayhorn, T.L. (2012).** *College Students' Sense of Belonging.* Routledge.
- **Eisenberg, D., Golberstein, E., & Gollust, S.E. (2007).** Help-seeking and access to mental health care in a university student population. *Medical Care, 45*(7), 594–601.

### Stress & Wellbeing

- **McEwen, B.S. (1998).** Stress, adaptation, and disease: Allostasis and allostatic load. *Annals of the New York Academy of Sciences, 840*(1), 33–44. — Cumulative stress model.
- **Holmes, T.H., & Rahe, R.H. (1967).** The Social Readjustment Rating Scale. *Journal of Psychosomatic Research, 11*(2), 213–218.
- **Wilson, A.E., & Ross, M. (2001).** From chump to champ: People's appraisals of their earlier and present selves. *Journal of Personality and Social Psychology, 80*(4), 572–584.

### Sentiment Analysis Tool

- **Hutto, C.J., & Gilbert, E.E. (2014).** VADER: A parsimonious rule-based model for sentiment analysis of social media text. *Proceedings of the 8th AAAI International Conference on Weblogs and Social Media (ICWSM)*.

---

## 17. Roadmap & Improvement Ideas

### Near-term (Hackathon Extensions)

1. **Longitudinal tracking** — store weekly snapshots per student and detect *trend changes* rather than single-point anomalies
2. **Ensemble model** — combine Isolation Forest with a supervised Random Forest trained on counsellor-confirmed outcomes
3. **GCN (Graph Convolutional Network)** — model peer relationships as a graph; students whose peers are at-risk are themselves at elevated risk
4. **Early warning timeline** — show counsellors when signals first appeared and how they compounded over weeks
5. **Mobile app** — short weekly check-in survey (5 questions) that feeds into the model alongside passive signals

### Medium-term

6. **Transfer learning across universities** — federated model trained across PES, BMS, RV College etc. without sharing any student data
7. **Explainability dashboard** — SHAP values per student showing exactly how much each feature contributes to their score
8. **Counsellor feedback loop** — counsellors mark outcomes (intervened, no issue found, crisis averted); model retrains on confirmed labels
9. **Semester-start baseline** — calibrate each student's personal normal at semester start; detect deviations from *their own* baseline, not population average
10. **Mental health resource recommendation** — match risk profile patterns to specific resources (financial aid, peer support, clinical counsellor)

### Research Extensions

11. **Multilingual NLP** — extend `nlp_features.py` to handle Kannada/Hindi forum posts using XLM-RoBERTa
12. **Acoustic features** — for institutions with voice-based learning platforms, prosodic features (speech rate, pause frequency) carry mood signals
13. **Cross-cultural calibration** — validate LIWC feature weights for Indian student population vs. Western research baselines
14. **Prospective validation study** — deploy in pilot batch, follow up after semester, measure sensitivity/specificity on confirmed cases

---

*SentinelMind — Built for the Psychology & AI Hackathon*
*"Technology that listens before anyone else does."*
