"""
SentinelMind - Isolation Forest Training Pipeline
Trains an unsupervised anomaly detection model on student behavioral data.
The model learns what "normal" looks like and flags deviations.
"""

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib
import os

# ─── CONFIG ──────────────────────────────────────────────────────────────────
DATA_PATH = "data/all_students.json"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Features the model uses — deliberately excludes student_id, program, etc.
FEATURE_COLS = [
    "gpa",
    "gpa_previous_semester",
    "attendance_rate",
    "assignment_submission_rate",
    "late_submission_rate",
    "grade_trend_slope",
    "exam_scores_avg",
    "lms_logins_per_week",
    "forum_posts_per_week",
    "avg_session_duration_min",
    "login_time_variance_hours",
    "library_visits_per_week",
    "dining_swipes_per_week",
    "gym_visits_per_week",
    "club_participation_count",
    "campus_events_attended",
    "peer_interaction_score",
    "avg_email_response_hours",
    "counseling_visits_semester",
    "academic_advisor_meetings",
    "financial_stress_flag",
    "recent_life_event_flag",
]

# ─── LOAD DATA ───────────────────────────────────────────────────────────────
print("📂 Loading data...")
with open(DATA_PATH) as f:
    records = json.load(f)

df = pd.DataFrame(records)
print(f"   Total records: {len(df):,}")
print(f"   Normal:        {(df['risk_label'] == 'normal').sum():,}")
print(f"   Anomalous:     {(df['risk_label'] == 'anomalous').sum():,}")

# ─── FEATURE ENGINEERING ─────────────────────────────────────────────────────
print("\n🔧 Engineering features...")

# GPA delta (drop from previous semester)
df["gpa_delta"] = df["gpa"] - df["gpa_previous_semester"]

# Engagement composite (normalized sum of activity signals)
df["digital_engagement_score"] = (
    df["lms_logins_per_week"] / 25 +
    df["forum_posts_per_week"] / 12 +
    df["avg_session_duration_min"] / 120
) / 3

df["physical_engagement_score"] = (
    df["library_visits_per_week"] / 14 +
    df["dining_swipes_per_week"] / 21 +
    df["gym_visits_per_week"] / 10
) / 3

df["social_engagement_score"] = (
    df["club_participation_count"] / 4 +
    df["campus_events_attended"] / 8 +
    df["peer_interaction_score"] / 10
) / 3

# Submission health (penalty for late + missed)
df["submission_health"] = df["assignment_submission_rate"] - df["late_submission_rate"]

# Communication responsiveness (invert — lower is better)
df["communication_score"] = 1 - (df["avg_email_response_hours"] / 120).clip(0, 1)

EXTENDED_FEATURES = FEATURE_COLS + [
    "gpa_delta",
    "digital_engagement_score",
    "physical_engagement_score",
    "social_engagement_score",
    "submission_health",
    "communication_score",
]

X = df[EXTENDED_FEATURES].values
y_true = (df["risk_label"] == "anomalous").astype(int).values

print(f"   Feature matrix: {X.shape}")

# ─── SCALE ───────────────────────────────────────────────────────────────────
print("\n📐 Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ─── TRAIN ───────────────────────────────────────────────────────────────────
# Isolation Forest:
# - contamination = expected fraction of anomalies in real data
# - n_estimators = number of trees (200 = stable)
# - max_samples = subsample per tree (256 is standard)
print("\n🌲 Training Isolation Forest...")
contamination_rate = 5000 / 105000  # ~4.76% anomalies

model = IsolationForest(
    n_estimators=200,
    max_samples=256,
    contamination=contamination_rate,
    random_state=42,
    n_jobs=-1,
    verbose=0,
)

model.fit(X_scaled)
print("   Training complete.")

# ─── EVALUATE ────────────────────────────────────────────────────────────────
print("\n📊 Evaluating model...")
raw_scores = model.score_samples(X_scaled)   # more negative = more anomalous
predictions = model.predict(X_scaled)         # -1 = anomaly, 1 = normal
y_pred = (predictions == -1).astype(int)

# Normalize anomaly scores to [0, 1] for readability
# Isolation Forest score_samples returns negative values; more negative = more anomalous
normalized_scores = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["Normal", "Anomalous"]))

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"Confusion Matrix:")
print(f"   True Negatives  (correct normal):    {tn:,}")
print(f"   False Positives (false alarms):       {fp:,}")
print(f"   False Negatives (missed risks):       {fn:,}")
print(f"   True Positives  (caught risks):       {tp:,}")

auc = roc_auc_score(y_true, normalized_scores)
print(f"\nROC-AUC Score: {auc:.4f}")
print(f"Precision (anomaly): {tp / (tp + fp):.4f}" if (tp + fp) > 0 else "N/A")
print(f"Recall (anomaly):    {tp / (tp + fn):.4f}" if (tp + fn) > 0 else "N/A")

# ─── SAVE ARTIFACTS ──────────────────────────────────────────────────────────
print("\n💾 Saving model artifacts...")
joblib.dump(model, f"{MODEL_DIR}/isolation_forest.pkl")
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")

# Save feature list for inference
with open(f"{MODEL_DIR}/features.json", "w") as f:
    json.dump({"features": EXTENDED_FEATURES, "n_features": len(EXTENDED_FEATURES)}, f, indent=2)

# Save score distribution stats for threshold tuning
score_stats = {
    "normal_score_mean": float(normalized_scores[y_true == 0].mean()),
    "normal_score_std":  float(normalized_scores[y_true == 0].std()),
    "anomaly_score_mean": float(normalized_scores[y_true == 1].mean()),
    "anomaly_score_std":  float(normalized_scores[y_true == 1].std()),
    "contamination_rate": contamination_rate,
    "roc_auc": float(auc),
    "threshold_used": float(normalized_scores[predictions == -1].min()),
}
with open(f"{MODEL_DIR}/score_stats.json", "w") as f:
    json.dump(score_stats, f, indent=2)

print(f"\n✅ Model saved to {MODEL_DIR}/")
print(f"   isolation_forest.pkl  ({os.path.getsize(MODEL_DIR + '/isolation_forest.pkl') / 1024:.1f} KB)")
print(f"   scaler.pkl")
print(f"   features.json")
print(f"   score_stats.json")

# ─── QUICK INFERENCE DEMO ────────────────────────────────────────────────────
print("\n🔍 Inference demo (first 3 anomalous records):")
anomaly_df = df[df["risk_label"] == "anomalous"].head(3)
for _, row in anomaly_df.iterrows():
    feat_vec = row[EXTENDED_FEATURES].values.reshape(1, -1)
    feat_scaled = scaler.transform(feat_vec)
    score = float((1 - (model.score_samples(feat_scaled) - raw_scores.min()) / (raw_scores.max() - raw_scores.min()))[0])
    pred = "🚨 RISK" if model.predict(feat_scaled)[0] == -1 else "✅ Normal"
    print(f"   {row['student_id']} | Pattern: {row.get('risk_pattern','n/a'):25s} | Score: {score:.3f} | {pred}")
