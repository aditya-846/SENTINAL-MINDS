"""
SentinelMind - tests/test_inference.py
Unit tests for the inference engine and SRN utilities.

RUN:
    python tests/test_inference.py
    python -m pytest tests/test_inference.py -v
"""

import os
import sys
import json
import unittest
from dataclasses import asdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from inference import predict, RiskAssessment
from srn_utils import parse_srn, enrich_student_with_srn


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------
def healthy_student(srn="PES1UG24AM188"):
    return {
        "srn": srn,
        "gpa": 3.8, "gpa_previous_semester": 3.6,
        "attendance_rate": 0.94, "assignment_submission_rate": 0.97,
        "late_submission_rate": 0.03, "grade_trend_slope": 0.05,
        "exam_scores_avg": 88,
        "lms_logins_per_week": 10, "forum_posts_per_week": 3.5,
        "avg_session_duration_min": 55, "login_time_variance_hours": 1.0,
        "library_visits_per_week": 5, "dining_swipes_per_week": 14,
        "gym_visits_per_week": 4, "club_participation_count": 2,
        "campus_events_attended": 6, "peer_interaction_score": 8.5,
        "avg_email_response_hours": 10, "counseling_visits_semester": 0,
        "academic_advisor_meetings": 1, "financial_stress_flag": 0,
        "recent_life_event_flag": 0,
    }


def critical_student(srn="PES2UG22CS045"):
    return {
        "srn": srn,
        "gpa": 1.2, "gpa_previous_semester": 3.1,
        "attendance_rate": 0.35, "assignment_submission_rate": 0.30,
        "late_submission_rate": 0.65, "grade_trend_slope": -0.30,
        "exam_scores_avg": 35,
        "lms_logins_per_week": 0.5, "forum_posts_per_week": 0.0,
        "avg_session_duration_min": 5, "login_time_variance_hours": 6.8,
        "library_visits_per_week": 0.1, "dining_swipes_per_week": 2.0,
        "gym_visits_per_week": 0.0, "club_participation_count": 0,
        "campus_events_attended": 0, "peer_interaction_score": 1.2,
        "avg_email_response_hours": 115, "counseling_visits_semester": 0,
        "academic_advisor_meetings": 0, "financial_stress_flag": 1,
        "recent_life_event_flag": 1,
    }


def moderate_student():
    return {
        "student_id": "PES1UG23EC301",
        "gpa": 2.5, "gpa_previous_semester": 3.0,
        "attendance_rate": 0.72, "assignment_submission_rate": 0.68,
        "late_submission_rate": 0.28, "grade_trend_slope": -0.08,
        "exam_scores_avg": 60,
        "lms_logins_per_week": 4.0, "forum_posts_per_week": 0.8,
        "avg_session_duration_min": 25, "login_time_variance_hours": 3.2,
        "library_visits_per_week": 1.5, "dining_swipes_per_week": 7.0,
        "gym_visits_per_week": 1.0, "club_participation_count": 1,
        "campus_events_attended": 1, "peer_interaction_score": 4.0,
        "avg_email_response_hours": 45, "counseling_visits_semester": 1,
        "academic_advisor_meetings": 1, "financial_stress_flag": 0,
        "recent_life_event_flag": 0,
    }


# ---------------------------------------------------------------------------
# Inference tests
# ---------------------------------------------------------------------------
class TestInferenceOutput(unittest.TestCase):

    def test_returns_risk_assessment_instance(self):
        self.assertIsInstance(predict(healthy_student()), RiskAssessment)

    def test_risk_score_in_zero_to_one(self):
        for s in [healthy_student(), critical_student(), moderate_student()]:
            r = predict(s)
            self.assertGreaterEqual(r.risk_score, 0.0,
                msg=f"risk_score {r.risk_score} < 0")
            self.assertLessEqual(r.risk_score, 1.0,
                msg=f"risk_score {r.risk_score} > 1")

    def test_valid_risk_tier(self):
        valid = {"low", "moderate", "elevated", "critical"}
        for s in [healthy_student(), critical_student(), moderate_student()]:
            self.assertIn(predict(s).risk_tier, valid)

    def test_flagged_is_bool(self):
        self.assertIsInstance(predict(healthy_student()).flagged, bool)

    def test_contributing_factors_is_list(self):
        self.assertIsInstance(predict(critical_student()).contributing_factors, list)

    def test_recommendations_are_strings(self):
        for rec in predict(critical_student()).recommendations:
            self.assertIsInstance(rec, str)

    def test_critical_scores_above_070(self):
        r = predict(critical_student())
        self.assertGreater(r.risk_score, 0.70,
            msg=f"Critical student scored only {r.risk_score:.3f}")

    def test_healthy_scores_below_050(self):
        r = predict(healthy_student())
        self.assertLess(r.risk_score, 0.50,
            msg=f"Healthy student scored {r.risk_score:.3f}")

    def test_critical_has_more_factors_than_healthy(self):
        h = len(predict(healthy_student()).contributing_factors)
        c = len(predict(critical_student()).contributing_factors)
        self.assertGreater(c, h)

    def test_asdict_is_json_serializable(self):
        try:
            json.dumps(asdict(predict(critical_student())))
        except TypeError as e:
            self.fail(f"Not JSON serializable: {e}")

    def test_minimal_input_does_not_crash(self):
        minimal = {"gpa": 2.0, "gpa_previous_semester": 3.0, "attendance_rate": 0.50}
        try:
            r = predict(minimal)
            self.assertIsInstance(r.risk_score, float)
        except Exception as e:
            self.fail(f"predict() crashed on minimal input: {e}")

    def test_factor_severity_is_valid(self):
        valid = {"high", "medium", "low"}
        for factor in predict(critical_student()).contributing_factors:
            self.assertIn(factor["severity"], valid,
                msg=f"Invalid severity: {factor}")

    def test_risk_score_is_float(self):
        self.assertIsInstance(predict(moderate_student()).risk_score, float)


# ---------------------------------------------------------------------------
# SRN utility tests
# ---------------------------------------------------------------------------
class TestSRNParser(unittest.TestCase):

    def test_parse_basic_srn(self):
        m = parse_srn("PES1UG24AM188")
        self.assertEqual(m["campus_code"],  "PES1")
        self.assertEqual(m["level_code"],   "UG")
        self.assertEqual(m["joining_year"], 2024)
        self.assertEqual(m["branch_code"],  "AM")
        self.assertEqual(m["roll_number"],  "188")

    def test_pg_srn(self):
        m = parse_srn("PES2PG24DS010")
        self.assertEqual(m["level_code"], "PG")
        self.assertEqual(m["level_name"], "Postgraduate")

    def test_branch_name_resolved(self):
        m = parse_srn("PES1UG24AM188")
        self.assertIn("AI", m["branch_name"])

    def test_year_of_study_positive(self):
        m = parse_srn("PES1UG24AM188")
        self.assertGreaterEqual(m["year_of_study"], 1)

    def test_ec_campus_resolved(self):
        m = parse_srn("PES2UG22CS045")
        self.assertIn("EC", m["campus_name"])

    def test_invalid_srn_raises_value_error(self):
        with self.assertRaises(ValueError):
            parse_srn("SHORT")

    def test_expected_grad_after_joining(self):
        m = parse_srn("PES1UG24AM188")
        self.assertGreater(m["expected_grad"], m["joining_year"])

    def test_enrich_sets_student_id(self):
        enriched = enrich_student_with_srn({"srn": "PES1UG24AM188", "gpa": 3.0})
        self.assertEqual(enriched["student_id"], "PES1UG24AM188")

    def test_enrich_sets_program(self):
        enriched = enrich_student_with_srn({"srn": "PES1UG24AM188", "gpa": 3.0})
        self.assertIn("AI", enriched.get("program", ""))

    def test_enrich_preserves_existing_fields(self):
        enriched = enrich_student_with_srn({"srn": "PES1UG24AM188",
                                            "gpa": 3.5, "custom": "hello"})
        self.assertEqual(enriched["gpa"], 3.5)
        self.assertEqual(enriched["custom"], "hello")

    def test_enrich_with_malformed_srn_returns_unchanged(self):
        original = {"srn": "BAD", "gpa": 3.0}
        enriched = enrich_student_with_srn(original)
        self.assertEqual(enriched["gpa"], 3.0)

    def test_full_pipeline_srn_to_predict(self):
        s = enrich_student_with_srn(healthy_student("PES1UG24AM188"))
        r = predict(s)
        self.assertEqual(r.student_id, "PES1UG24AM188")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  SentinelMind - Inference & SRN Tests")
    print("=" * 55 + "\n")

    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestInferenceOutput))
    suite.addTests(loader.loadTestsFromTestCase(TestSRNParser))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    passed = result.testsRun - len(result.failures) - len(result.errors)
    print(f"\n  {passed}/{result.testsRun} passed")
    if not result.failures and not result.errors:
        print("  All tests passed ✓")
