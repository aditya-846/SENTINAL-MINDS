"""
SentinelMind - federated/local_trainer.py
Federated Learning: Local Node Trainer

Each data source (LMS server, campus card system, counseling DB) runs
this script on its own data. It trains a local Isolation Forest, then
sends ONLY model parameters to the aggregator - raw student data never
leaves the node.

Based on: McMahan et al. (2017) - Communication-Efficient Learning of
Deep Networks from Decentralized Data (FedAvg algorithm)

USAGE:
    # With your own data file
    python federated/local_trainer.py --node lms --data data/lms_records.json

    # Demo mode (generates synthetic data automatically)
    python federated/local_trainer.py --node lms
"""

import os
import sys
import json
import argparse
import hashlib
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

try:
    import numpy as np
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    import joblib
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("[WARNING] scikit-learn not installed. Run: pip install scikit-learn joblib numpy")


# ---------------------------------------------------------------------------
# Feature sets owned by each node
# ---------------------------------------------------------------------------
NODE_FEATURES = {
    "lms": [
        "gpa", "gpa_previous_semester", "gpa_delta",
        "attendance_rate", "assignment_submission_rate",
        "late_submission_rate", "grade_trend_slope", "exam_scores_avg",
        "lms_logins_per_week", "forum_posts_per_week",
        "avg_session_duration_min", "login_time_variance_hours",
    ],
    "campus": [
        "library_visits_per_week", "dining_swipes_per_week",
        "gym_visits_per_week", "club_participation_count",
        "campus_events_attended",
    ],
    "social": [
        "peer_interaction_score", "avg_email_response_hours",
        "counseling_visits_semester", "academic_advisor_meetings",
    ],
    "context": [
        "financial_stress_flag", "recent_life_event_flag",
        "year_of_study",
    ],
    "nlp": [
        "avg_sentiment_compound", "first_person_singular_per100",
        "negative_affect_per100", "absolutist_words_per100",
        "distress_language_per100", "late_night_post_ratio",
        "sentiment_trend_slope",
    ],
}


# ---------------------------------------------------------------------------
# Core training function
# ---------------------------------------------------------------------------
def train_local_node(
    node_name: str,
    records: list,
    contamination: float = 0.05,
    n_estimators: int = 100,
    output_dir: str = "federated/updates",
) -> dict:
    """
    Train a local Isolation Forest on this node's data.
    Saves a model update file (NOT raw data) to output_dir.

    Args:
        node_name:     Node identifier: 'lms', 'campus', 'social', 'context', 'nlp'
        records:       List of student feature dicts (stays local, never shared)
        contamination: Expected fraction of anomalies (default 5%)
        n_estimators:  Trees in the forest
        output_dir:    Where to write the update JSON

    Returns:
        model_update dict (safe to send to aggregator)
    """
    if not HAS_SKLEARN:
        raise RuntimeError("scikit-learn required. Run: pip install scikit-learn joblib numpy")
    if not records:
        raise ValueError(f"Node '{node_name}': no records provided")

    feature_cols = NODE_FEATURES.get(node_name)
    if feature_cols is None:
        # 'full' node: use all numeric fields in the first record
        sample = records[0]
        feature_cols = sorted(
            k for k, v in sample.items()
            if isinstance(v, (int, float)) and k not in ("risk_score",)
        )

    print(f"[{node_name}] Training on {len(records)} records, "
          f"{len(feature_cols)} features")

    # Build feature matrix
    X = _build_matrix(records, feature_cols)

    # Scale
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Train
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples=min(256, len(records)),
        random_state=42,
        n_jobs=-1,
    )
    model.fit(Xs)

    # Extract privacy-safe model update
    update = _extract_update(model, scaler, feature_cols, len(records))
    update["node_name"]  = node_name
    update["timestamp"]  = datetime.now().isoformat()

    # Fingerprint first 10 rows (not reversible - for integrity only)
    snippet = json.dumps([row[:3] for row in X[:10].tolist()])
    update["data_fingerprint"] = hashlib.sha256(snippet.encode()).hexdigest()[:16]

    # Save
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{node_name}_update.json")
    with open(path, "w") as f:
        json.dump(update, f, indent=2)

    print(f"[{node_name}] Update saved -> {path}")
    print(f"[{node_name}] Threshold offset: {update['threshold_offset']:.4f}")
    _print_top_features(feature_cols, update["feature_importance"])

    return update


def _build_matrix(records: list, feature_cols: list):
    """Convert list of student dicts to numpy float32 matrix."""
    import numpy as np
    rows = []
    for r in records:
        r = dict(r)
        # Add gpa_delta if both gpa fields present
        if "gpa" in r and "gpa_previous_semester" in r and "gpa_delta" not in r:
            r["gpa_delta"] = r["gpa"] - r["gpa_previous_semester"]
        rows.append([float(r.get(f, 0.0)) for f in feature_cols])
    return np.array(rows, dtype=np.float32)


def _extract_update(model, scaler, feature_cols: list, n_samples: int) -> dict:
    """
    Extract a privacy-safe model update from a trained Isolation Forest.

    Shared with aggregator:
      - Learned threshold offset
      - Approximate feature importances (depth-based, no data revealed)
      - Scaler mean/std (for global feature alignment)
      - Estimator node counts (structural, no individual data)

    NOT shared: any student record, any raw feature value.
    """
    import numpy as np

    # Feature importances via mean split frequency per feature
    feature_depths = np.zeros(len(feature_cols))
    for est in model.estimators_:
        tree = est.tree_
        for node_idx in range(tree.node_count):
            fi = tree.feature[node_idx]
            if fi >= 0 and fi < len(feature_cols):
                feature_depths[fi] += 1

    total = feature_depths.sum()
    importance = (feature_depths / total).tolist() if total > 0 \
                 else [0.0] * len(feature_cols)

    return {
        "threshold_offset":    float(model.offset_),
        "feature_importance":  importance,
        "feature_cols":        feature_cols,
        "scaler": {
            "mean":  scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        },
        "estimator_sizes": [int(e.tree_.node_count) for e in model.estimators_],
        "n_estimators":    len(model.estimators_),
        "n_samples_trained": n_samples,
    }


def _print_top_features(feature_cols, importances, top_n=3):
    ranked = sorted(zip(feature_cols, importances),
                    key=lambda x: x[1], reverse=True)[:top_n]
    print(f"  Top {top_n} features:")
    for feat, imp in ranked:
        print(f"    {feat}: {imp:.3f}")


# ---------------------------------------------------------------------------
# Synthetic demo data generator
# ---------------------------------------------------------------------------
def _generate_demo_records(n_normal=400, n_anomalous=20) -> list:
    """Generate synthetic student records for demo/testing purposes."""
    import random
    random.seed(42)
    records = []

    for i in range(n_normal + n_anomalous):
        is_anom = i < n_anomalous
        records.append({
            "student_id":                f"STU_{i:05d}",
            "gpa":                       round(max(0, random.gauss(1.7 if is_anom else 3.2, 0.4)), 3),
            "gpa_previous_semester":     round(max(0, random.gauss(2.8, 0.3)), 3),
            "attendance_rate":           round(max(0, min(1, random.gauss(0.45 if is_anom else 0.86, 0.08))), 3),
            "assignment_submission_rate":round(max(0, min(1, random.gauss(0.40 if is_anom else 0.88, 0.08))), 3),
            "late_submission_rate":      round(max(0, min(1, random.gauss(0.60 if is_anom else 0.10, 0.07))), 3),
            "grade_trend_slope":         round(random.gauss(-0.20 if is_anom else 0.01, 0.04), 4),
            "exam_scores_avg":           round(max(0, random.gauss(40 if is_anom else 72, 10)), 1),
            "lms_logins_per_week":       round(max(0, random.gauss(1.0 if is_anom else 8.5, 1.5)), 2),
            "forum_posts_per_week":      round(max(0, random.gauss(0.1 if is_anom else 2.5, 0.5)), 2),
            "avg_session_duration_min":  round(max(0, random.gauss(10 if is_anom else 45, 10)), 1),
            "login_time_variance_hours": round(max(0, random.gauss(6.0 if is_anom else 1.5, 0.8)), 2),
            "library_visits_per_week":   round(max(0, random.gauss(0.2 if is_anom else 3.5, 1.0)), 2),
            "dining_swipes_per_week":    round(max(0, random.gauss(3.0 if is_anom else 10.0, 2.0)), 2),
            "gym_visits_per_week":       round(max(0, random.gauss(0.2 if is_anom else 2.5, 0.8)), 2),
            "club_participation_count":  random.randint(0, 1 if is_anom else 4),
            "campus_events_attended":    random.randint(0, 1 if is_anom else 8),
            "peer_interaction_score":    round(max(0, random.gauss(1.5 if is_anom else 6.5, 1.0)), 2),
            "avg_email_response_hours":  round(max(0, random.gauss(100 if is_anom else 18, 15)), 1),
            "counseling_visits_semester":random.randint(0, 1 if is_anom else 3),
            "academic_advisor_meetings": random.randint(0, 1 if is_anom else 3),
            "financial_stress_flag":     1 if is_anom and random.random() < 0.5 else 0,
            "recent_life_event_flag":    1 if is_anom and random.random() < 0.4 else 0,
            "year_of_study":             random.randint(1, 4),
        })
    return records


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SentinelMind - Federated Local Node Trainer"
    )
    parser.add_argument("--node",         default="lms",
                        choices=list(NODE_FEATURES.keys()) + ["full"],
                        help="Node type (determines which features are used)")
    parser.add_argument("--data",         default=None,
                        help="Path to JSON data file (list of student dicts)")
    parser.add_argument("--contamination",default=0.05, type=float,
                        help="Expected anomaly fraction (default 0.05)")
    parser.add_argument("--n_estimators", default=100,  type=int,
                        help="Number of trees in the forest")
    parser.add_argument("--output_dir",   default="federated/updates",
                        help="Output directory for model update file")
    args = parser.parse_args()

    # Load data
    if args.data and os.path.exists(args.data):
        with open(args.data) as f:
            records = json.load(f)
        print(f"Loaded {len(records)} records from {args.data}")
    else:
        print("No data file provided - using synthetic demo data")
        records = _generate_demo_records()

    train_local_node(
        node_name=args.node,
        records=records,
        contamination=args.contamination,
        n_estimators=args.n_estimators,
        output_dir=args.output_dir,
    )
