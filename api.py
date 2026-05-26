"""
SentinelMind - api.py
Flask REST API that connects the trained Isolation Forest model to the dashboard.

HOW TO RUN:
    pip install flask flask-cors
    python api.py

ENDPOINTS:
    GET  /health           - sanity check
    POST /predict          - single student risk score
    POST /predict_batch    - list of students, returns sorted results
    POST /nlp_analyze      - extract NLP features from forum posts
    POST /predict_full     - behavioral + NLP combined pipeline
"""

import os
import sys
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from dataclasses import asdict

# Make src/ importable from project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from inference import predict
from srn_utils import parse_srn, enrich_student_with_srn
from nlp_features import extract_nlp_features, build_nlp_risk_summary

app = Flask(__name__)
CORS(app)  # Allow dashboard (index.html) to call this from the browser


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": "SentinelMind IsolationForest v1"
    })


# ---------------------------------------------------------------------------
# POST /predict
# Single student. Accepts any feature dict; enriches SRN if present.
#
# Example body:
# {
#   "srn": "PES1UG24AM188",
#   "gpa": 2.1,
#   "attendance_rate": 0.55,
#   ...
# }
# ---------------------------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400

    if "srn" in data:
        data = enrich_student_with_srn(data)

    try:
        result = predict(data)
        return jsonify(asdict(result))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# POST /predict_batch
# List of student objects. Returns list sorted by risk_score descending.
#
# Example body: [{ "srn": "PES1UG24AM188", "gpa": 2.1, ... }, ...]
# ---------------------------------------------------------------------------
@app.route("/predict_batch", methods=["POST"])
def predict_batch_route():
    data = request.get_json(force=True)
    if not data or not isinstance(data, list):
        return jsonify({"error": "Expected a JSON array"}), 400

    results = []
    errors = []
    for i, student in enumerate(data):
        try:
            if "srn" in student:
                student = enrich_student_with_srn(student)
            result = predict(student)
            results.append(asdict(result))
        except Exception as e:
            errors.append({"index": i, "error": str(e)})

    results.sort(key=lambda r: r["risk_score"], reverse=True)
    return jsonify({"count": len(results), "results": results, "errors": errors})


# ---------------------------------------------------------------------------
# POST /nlp_analyze
# Extract NLP risk signals from a list of forum / Discord posts.
# Raw text is processed in memory and NOT stored or returned.
#
# Example body:
# {
#   "srn": "PES1UG24AM188",
#   "posts": ["i can't keep up anymore", "submitted late again"],
#   "timestamps": ["2024-10-01T02:34:00", "2024-10-03T23:58:00"]
# }
# ---------------------------------------------------------------------------
@app.route("/nlp_analyze", methods=["POST"])
def nlp_analyze_route():
    data = request.get_json(force=True)
    if not data or "posts" not in data:
        return jsonify({"error": "Expected JSON with a 'posts' array"}), 400

    posts = data.get("posts", [])
    timestamps = data.get("timestamps", [])
    srn = data.get("srn", "UNKNOWN")

    if not posts:
        return jsonify({"error": "posts array is empty"}), 400

    try:
        features = extract_nlp_features(posts, timestamps)
        summary = build_nlp_risk_summary(features)
        return jsonify({"srn": srn, "features": features, "summary": summary})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# POST /predict_full
# Full pipeline: behavioral features + NLP forum posts combined.
# NLP risk boost is added on top of the behavioral score.
#
# Example body:
# {
#   "srn": "PES1UG24AM188",
#   "gpa": 2.1,
#   "attendance_rate": 0.55,
#   ... (all behavioral features),
#   "forum_posts": ["i can't cope", ...],
#   "post_timestamps": ["2024-10-01T02:34:00", ...]
# }
# ---------------------------------------------------------------------------
@app.route("/predict_full", methods=["POST"])
def predict_full_route():
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No JSON body"}), 400

    # Pull out forum posts before passing to the behavioral model
    forum_posts = data.pop("forum_posts", [])
    timestamps = data.pop("post_timestamps", [])

    if "srn" in data:
        data = enrich_student_with_srn(data)

    try:
        behavioral = asdict(predict(data))

        nlp_result = None
        if forum_posts:
            features = extract_nlp_features(forum_posts, timestamps)
            summary = build_nlp_risk_summary(features)

            # Add NLP boost to behavioral score (capped at 1.0)
            boost = summary.get("risk_boost", 0.0)
            combined = min(behavioral["risk_score"] + boost, 1.0)
            behavioral["risk_score"] = round(combined, 4)

            # Re-tier after boost
            s = combined
            if s >= 0.75:
                behavioral["risk_tier"] = "critical"
            elif s >= 0.55:
                behavioral["risk_tier"] = "elevated"
            elif s >= 0.40:
                behavioral["risk_tier"] = "moderate"
            else:
                behavioral["risk_tier"] = "low"

            nlp_result = {"features": features, "summary": summary}

        return jsonify({"behavioral": behavioral, "nlp": nlp_result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  SentinelMind API")
    print("  http://localhost:5000")
    print("  GET  /health")
    print("  POST /predict")
    print("  POST /predict_batch")
    print("  POST /nlp_analyze")
    print("  POST /predict_full")
    print("=" * 50 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=True)
