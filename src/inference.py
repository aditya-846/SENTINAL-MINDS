"""
SentinelMind - Inference Engine
Trained Isolation Forest: normal scores cluster ~[-0.55, -0.39], anomalies ~[-0.71, -0.52]
Normalization: score_to_risk = (score - SCORE_MAX) / (SCORE_MIN - SCORE_MAX)
  → SCORE_MAX (-0.39) maps to 0.0 (no risk)
  → SCORE_MIN (-0.71) maps to 1.0 (max risk)
"""

import json
import numpy as np
import joblib
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple

MODEL_DIR = "models"

_model  = joblib.load(f"{MODEL_DIR}/isolation_forest.pkl")
_scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
with open(f"{MODEL_DIR}/features.json") as f:
    FEATURES = json.load(f)["features"]

SCORE_MAX = -0.39   # most normal score seen
SCORE_MIN = -0.71   # most anomalous score seen
THRESHOLDS = {"critical": 0.75, "elevated": 0.55, "moderate": 0.40, "low": 0.00}


@dataclass
class RiskAssessment:
    student_id: str
    risk_score: float
    risk_tier: str
    flagged: bool
    contributing_factors: List[Dict]
    recommendations: List[str]
    raw_features: Dict


def _engineer(raw: Dict) -> np.ndarray:
    d = dict(raw)
    d["gpa_delta"]                 = d.get("gpa", 3.0) - d.get("gpa_previous_semester", 3.0)
    d["digital_engagement_score"]  = (d.get("lms_logins_per_week", 8)/25  + d.get("forum_posts_per_week", 2)/12 + d.get("avg_session_duration_min", 45)/120) / 3
    d["physical_engagement_score"] = (d.get("library_visits_per_week", 3)/14 + d.get("dining_swipes_per_week", 10)/21 + d.get("gym_visits_per_week", 2)/10)  / 3
    d["social_engagement_score"]   = (d.get("club_participation_count", 1)/4  + d.get("campus_events_attended", 3)/8  + d.get("peer_interaction_score", 6)/10) / 3
    d["submission_health"]         = d.get("assignment_submission_rate", 0.9) - d.get("late_submission_rate", 0.1)
    d["communication_score"]       = 1 - min(d.get("avg_email_response_hours", 18) / 120, 1.0)
    return np.array([d.get(f, 0) for f in FEATURES], dtype=np.float32)


def _raw_to_risk(raw_score: float) -> float:
    return float(np.clip((raw_score - SCORE_MAX) / (SCORE_MIN - SCORE_MAX), 0.0, 1.0))


def _tier(score: float) -> str:
    for t, th in THRESHOLDS.items():
        if score >= th:
            return t
    return "low"


def _factors_and_recs(raw: Dict, risk_score: float) -> Tuple[List[Dict], List[str]]:
    factors, recs = [], []

    # ── Academic ──────────────────────────────────────────────────────────────
    if raw.get("gpa", 4.0) < 2.2:
        factors.append({"factor": "Low GPA", "value": raw["gpa"], "severity": "high"})
        recs.append("Schedule academic support meeting immediately")

    gpa_drop = raw.get("gpa", 3.0) - raw.get("gpa_previous_semester", 3.0)
    if gpa_drop < -0.35:
        factors.append({"factor": "Sharp GPA decline vs last semester", "value": round(gpa_drop, 2), "severity": "high"})

    if raw.get("attendance_rate", 1.0) < 0.65:
        factors.append({"factor": "Low attendance rate", "value": f"{raw['attendance_rate']*100:.0f}%", "severity": "high"})
        recs.append("Flag for attendance follow-up by academic advisor")

    if raw.get("assignment_submission_rate", 1.0) < 0.60:
        factors.append({"factor": "Missing assignments", "value": f"{raw['assignment_submission_rate']*100:.0f}% submitted", "severity": "medium"})

    if raw.get("late_submission_rate", 0.0) > 0.40:
        factors.append({"factor": "High late submission rate", "value": f"{raw['late_submission_rate']*100:.0f}%", "severity": "medium"})

    if raw.get("grade_trend_slope", 0) < -0.12:
        factors.append({"factor": "Declining grade trajectory", "value": round(raw["grade_trend_slope"], 3), "severity": "high"})
        recs.append("Review recent assessment performance with student")

    if raw.get("exam_scores_avg", 70) < 50:
        factors.append({"factor": "Very low exam scores", "value": f"{raw['exam_scores_avg']:.0f}/100", "severity": "high"})

    # ── Digital engagement ─────────────────────────────────────────────────────
    if raw.get("lms_logins_per_week", 10) < 2.0:
        factors.append({"factor": "Disengaged from online learning platform", "value": f"{raw['lms_logins_per_week']:.1f} logins/wk", "severity": "medium"})

    if raw.get("avg_session_duration_min", 45) < 10:
        factors.append({"factor": "Very short LMS sessions", "value": f"{raw['avg_session_duration_min']:.0f} min avg", "severity": "medium"})

    if raw.get("login_time_variance_hours", 1.0) > 4.0:
        factors.append({"factor": "Erratic login times (sleep disruption signal)", "value": f"±{raw['login_time_variance_hours']:.1f}h variance", "severity": "medium"})
        recs.append("Check in on student's sleep and daily routine")

    # ── Social & physical ──────────────────────────────────────────────────────
    if raw.get("peer_interaction_score", 7.0) < 3.0:
        factors.append({"factor": "Social withdrawal detected", "value": f"{raw['peer_interaction_score']:.1f}/10", "severity": "high"})
        recs.append("Refer to peer mentoring or counseling services")

    if raw.get("dining_swipes_per_week", 10) < 4.0:
        factors.append({"factor": "Low meal plan usage (isolation signal)", "value": f"{raw['dining_swipes_per_week']:.1f}/wk", "severity": "medium"})

    if raw.get("club_participation_count", 2) == 0 and raw.get("campus_events_attended", 3) < 1:
        factors.append({"factor": "No extracurricular engagement", "value": "0 clubs, 0 events", "severity": "medium"})

    if raw.get("library_visits_per_week", 3) < 0.5:
        factors.append({"factor": "Near-zero library visits", "value": f"{raw['library_visits_per_week']:.1f}/wk", "severity": "low"})

    # ── Communication ──────────────────────────────────────────────────────────
    if raw.get("avg_email_response_hours", 18) > 72:
        factors.append({"factor": "Very delayed email responses", "value": f"{raw['avg_email_response_hours']:.0f}h avg", "severity": "medium"})

    # ── Contextual flags ───────────────────────────────────────────────────────
    if raw.get("financial_stress_flag", 0):
        factors.append({"factor": "Financial stress indicator active", "value": True, "severity": "medium"})
        recs.append("Connect student with financial aid and bursary resources")

    if raw.get("recent_life_event_flag", 0):
        factors.append({"factor": "Recent significant life event reported", "value": True, "severity": "medium"})
        recs.append("Compassionate outreach from student services team")

    # ── Tier-based escalation recs ─────────────────────────────────────────────
    if risk_score >= 0.75:
        recs.insert(0, "🔴 URGENT: Immediate counseling referral required")
        recs.append("Notify student support coordinator")
    elif risk_score >= 0.55:
        recs.insert(0, "🟡 Proactive wellness check-in within 48h recommended")

    sev_order = {"high": 0, "medium": 1, "low": 2}
    factors.sort(key=lambda x: sev_order.get(x["severity"], 2))
    return factors, list(dict.fromkeys(recs))


def predict(student_data: Dict) -> RiskAssessment:
    features  = _engineer(student_data)
    scaled    = _scaler.transform(features.reshape(1, -1))
    raw_score = float(_model.score_samples(scaled)[0])
    risk      = _raw_to_risk(raw_score)
    flagged   = bool(_model.predict(scaled)[0] == -1)
    factors, recs = _factors_and_recs(student_data, risk)

    return RiskAssessment(
        student_id=student_data.get("student_id", "UNKNOWN"),
        risk_score=round(risk, 4),
        risk_tier=_tier(risk),
        flagged=flagged,
        contributing_factors=factors,
        recommendations=recs,
        raw_features={k: student_data.get(k) for k in [
            "gpa", "attendance_rate", "assignment_submission_rate",
            "lms_logins_per_week", "peer_interaction_score",
            "login_time_variance_hours", "grade_trend_slope",
        ]},
    )


def predict_batch(students: list) -> list:
    return [asdict(predict(s)) for s in students]


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cases = [
        ("CRITICAL", {
            "student_id": "STU_CRITICAL",
            "gpa": 1.4, "gpa_previous_semester": 3.2, "attendance_rate": 0.38,
            "assignment_submission_rate": 0.35, "late_submission_rate": 0.60,
            "grade_trend_slope": -0.30, "exam_scores_avg": 38,
            "lms_logins_per_week": 0.8, "forum_posts_per_week": 0.0,
            "avg_session_duration_min": 6, "login_time_variance_hours": 6.5,
            "library_visits_per_week": 0.1, "dining_swipes_per_week": 2.0,
            "gym_visits_per_week": 0.0, "club_participation_count": 0,
            "campus_events_attended": 0, "peer_interaction_score": 1.4,
            "avg_email_response_hours": 110, "counseling_visits_semester": 0,
            "academic_advisor_meetings": 0, "financial_stress_flag": 1,
            "recent_life_event_flag": 1,
        }),
        ("MODERATE", {
            "student_id": "STU_MODERATE",
            "gpa": 2.4, "gpa_previous_semester": 2.9, "attendance_rate": 0.72,
            "assignment_submission_rate": 0.70, "late_submission_rate": 0.28,
            "grade_trend_slope": -0.08, "exam_scores_avg": 58,
            "lms_logins_per_week": 4.5, "forum_posts_per_week": 0.8,
            "avg_session_duration_min": 25, "login_time_variance_hours": 3.2,
            "library_visits_per_week": 1.5, "dining_swipes_per_week": 7.0,
            "gym_visits_per_week": 1.0, "club_participation_count": 1,
            "campus_events_attended": 1, "peer_interaction_score": 4.2,
            "avg_email_response_hours": 42, "counseling_visits_semester": 1,
            "academic_advisor_meetings": 1, "financial_stress_flag": 0,
            "recent_life_event_flag": 0,
        }),
        ("HEALTHY", {
            "student_id": "STU_HEALTHY",
            "gpa": 3.7, "gpa_previous_semester": 3.5, "attendance_rate": 0.93,
            "assignment_submission_rate": 0.96, "late_submission_rate": 0.04,
            "grade_trend_slope": 0.05, "exam_scores_avg": 86,
            "lms_logins_per_week": 9.5, "forum_posts_per_week": 3.5,
            "avg_session_duration_min": 54, "login_time_variance_hours": 1.1,
            "library_visits_per_week": 4.5, "dining_swipes_per_week": 13,
            "gym_visits_per_week": 4.0, "club_participation_count": 2,
            "campus_events_attended": 6, "peer_interaction_score": 8.2,
            "avg_email_response_hours": 12, "counseling_visits_semester": 0,
            "academic_advisor_meetings": 1, "financial_stress_flag": 0,
            "recent_life_event_flag": 0,
        }),
    ]

    print("\n" + "═"*60)
    print("  SentinelMind — Inference Engine Self-Test")
    print("═"*60)
    for label, s in cases:
        r = predict(s)
        tier_emoji = {"critical":"🔴","elevated":"🟠","moderate":"🟡","low":"🟢"}.get(r.risk_tier,"⚪")
        print(f"\n[{label}]")
        print(f"  Score : {r.risk_score:.3f}  |  Tier: {tier_emoji} {r.risk_tier.upper()}  |  Flagged: {r.flagged}")
        if r.contributing_factors:
            print(f"  Factors ({len(r.contributing_factors)}):")
            for fac in r.contributing_factors[:4]:
                sev_sym = {"high":"▲","medium":"●","low":"▽"}.get(fac["severity"],"·")
                print(f"    {sev_sym} {fac['factor']}  →  {fac['value']}")
        if r.recommendations:
            print(f"  Top rec: {r.recommendations[0]}")
BRANCH_MAP = {
    "AM": "AI & ML", "CS": "CSE", "EC": "ECE",
    "ME": "Mechanical", "CV": "Civil", "BT": "Biotechnology",
    "DS": "Data Science", "IS": "ISE", "IM": "Information Science"
}

def parse_srn(srn: str) -> dict:
    """Parse PES SRN into metadata."""
    try:
        campus = srn[:4]          # PES1 or PES2
        level  = srn[4:6]         # UG or PG
        year   = int(srn[6:8])    # joining year
        branch = srn[8:10]        # AM, CS, EC etc.
        roll   = srn[10:]         # 188
        return {
            "srn": srn,
            "campus": campus,
            "level": level,
            "joining_year": 2000 + year,
            "current_year": 2025 - (2000 + year) + 1,  # year of study
            "branch": BRANCH_MAP.get(branch, branch),
            "branch_code": branch,
            "roll_number": roll,
        }
    except:
        return {"srn": srn}
