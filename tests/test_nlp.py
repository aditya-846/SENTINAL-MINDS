"""
SentinelMind - tests/test_nlp.py
Unit tests for the NLP feature extractor.

RUN:
    python tests/test_nlp.py
    python -m pytest tests/test_nlp.py -v
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from nlp_features import (
    extract_nlp_features,
    build_nlp_risk_summary,
    _tokenize,
    _count_matches,
    _linear_trend,
    _variance,
    NEGATIVE_AFFECT,
    ABSOLUTIST_WORDS,
    FIRST_PERSON_SINGULAR,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
HEALTHY = [
    "Submitted the assignment this morning, feeling great about it.",
    "Study group was really helpful today, we covered most of the syllabus.",
    "Looking forward to the lab session tomorrow, should be interesting.",
    "We finished the project ahead of schedule, excellent teamwork.",
    "Planning to revise chapters 4 and 5 before the exam next week.",
]

AT_RISK = [
    "i honestly can't keep up with any of this anymore, it's too much",
    "submitted late again. i don't even know why i bother",
    "nobody ever helps me in this course, feels completely pointless",
    "i never understand anything in class, i'm always lost and confused",
    "been up since 3am, still nothing makes sense. giving up on this",
    "i hate everything about this semester. i just want it to be over",
]

LATE_NIGHT_TS = [
    "2024-10-01T02:34:00",
    "2024-10-03T23:58:00",
    "2024-10-05T01:12:00",
    "2024-10-07T03:45:00",
    "2024-10-09T00:22:00",
    "2024-10-11T02:50:00",
]

DAYTIME_TS = [
    "2024-10-01T09:00:00",
    "2024-10-02T14:30:00",
    "2024-10-03T11:15:00",
    "2024-10-04T16:00:00",
    "2024-10-05T10:45:00",
]

EXPECTED_KEYS = [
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
]


# ---------------------------------------------------------------------------
# Helper tests
# ---------------------------------------------------------------------------
class TestHelpers(unittest.TestCase):

    def test_tokenize_lowercases(self):
        self.assertIn("hello", _tokenize("Hello WORLD"))

    def test_tokenize_strips_punctuation(self):
        tokens = _tokenize("Hello, world! Right?")
        self.assertNotIn(",", tokens)
        self.assertNotIn("!", tokens)

    def test_count_matches_positive(self):
        tokens = ["i", "can't", "do", "this", "anymore"]
        self.assertGreater(_count_matches(tokens, NEGATIVE_AFFECT), 0)

    def test_count_matches_zero(self):
        tokens = ["quantum", "physics", "fascinating"]
        self.assertEqual(_count_matches(tokens, NEGATIVE_AFFECT), 0)

    def test_linear_trend_negative_for_declining(self):
        self.assertLess(_linear_trend([10, 8, 6, 4, 2]), 0)

    def test_linear_trend_positive_for_rising(self):
        self.assertGreater(_linear_trend([2, 4, 6, 8, 10]), 0)

    def test_linear_trend_zero_for_flat(self):
        self.assertAlmostEqual(_linear_trend([5, 5, 5, 5]), 0.0, places=5)

    def test_linear_trend_single_value(self):
        self.assertEqual(_linear_trend([42]), 0.0)

    def test_variance_zero_for_constant(self):
        self.assertAlmostEqual(_variance([3, 3, 3, 3]), 0.0)

    def test_variance_positive_for_spread(self):
        self.assertGreater(_variance([1, 5, 9, 13]), 0)


# ---------------------------------------------------------------------------
# Feature extraction tests
# ---------------------------------------------------------------------------
class TestExtractFeatures(unittest.TestCase):

    def test_returns_dict(self):
        self.assertIsInstance(extract_nlp_features(HEALTHY), dict)

    def test_all_expected_keys_present(self):
        result = extract_nlp_features(HEALTHY)
        for key in EXPECTED_KEYS:
            self.assertIn(key, result, msg=f"Missing key: {key}")

    def test_n_posts_analyzed_correct(self):
        result = extract_nlp_features(HEALTHY)
        self.assertEqual(result["n_posts_analyzed"], len(HEALTHY))

    def test_risk_score_in_range(self):
        for posts in [HEALTHY, AT_RISK]:
            r = extract_nlp_features(posts)
            self.assertGreaterEqual(r["nlp_risk_score"], 0.0)
            self.assertLessEqual(r["nlp_risk_score"],    1.0)

    def test_at_risk_scores_higher_than_healthy(self):
        h = extract_nlp_features(HEALTHY)["nlp_risk_score"]
        a = extract_nlp_features(AT_RISK)["nlp_risk_score"]
        self.assertGreater(a, h,
            msg=f"At-risk ({a:.3f}) should beat healthy ({h:.3f})")

    def test_at_risk_higher_negative_affect(self):
        h = extract_nlp_features(HEALTHY)["negative_affect_per100"]
        a = extract_nlp_features(AT_RISK)["negative_affect_per100"]
        self.assertGreater(a, h)

    def test_at_risk_higher_first_person_singular(self):
        h = extract_nlp_features(HEALTHY)["first_person_singular_per100"]
        a = extract_nlp_features(AT_RISK)["first_person_singular_per100"]
        self.assertGreater(a, h)

    def test_late_night_ratio_high_for_night_posts(self):
        r = extract_nlp_features(AT_RISK, LATE_NIGHT_TS)
        self.assertGreater(r["late_night_post_ratio"], 0.5)

    def test_late_night_ratio_low_for_daytime_posts(self):
        r = extract_nlp_features(HEALTHY, DAYTIME_TS)
        self.assertLess(r["late_night_post_ratio"], 0.2)

    def test_empty_posts_returns_zeros(self):
        r = extract_nlp_features([])
        self.assertEqual(r["n_posts_analyzed"], 0)
        self.assertEqual(r["nlp_risk_score"], 0)

    def test_single_post_does_not_crash(self):
        r = extract_nlp_features(["Just one message"])
        self.assertEqual(r["n_posts_analyzed"], 1)
        self.assertIsInstance(r["nlp_risk_score"], float)

    def test_all_numeric_values_are_numeric(self):
        result = extract_nlp_features(AT_RISK)
        for k, v in result.items():
            if k != "sentiment_method":
                self.assertIsInstance(v, (int, float),
                    msg=f"Expected numeric for '{k}', got {type(v)}")


# ---------------------------------------------------------------------------
# Risk summary tests
# ---------------------------------------------------------------------------
class TestBuildRiskSummary(unittest.TestCase):

    def test_returns_dict(self):
        f = extract_nlp_features(AT_RISK)
        self.assertIsInstance(build_nlp_risk_summary(f), dict)

    def test_required_keys_present(self):
        f = extract_nlp_features(AT_RISK)
        s = build_nlp_risk_summary(f)
        for key in ["nlp_risk_tier", "risk_boost", "flags",
                    "recommendations", "n_flags"]:
            self.assertIn(key, s)

    def test_risk_boost_in_range(self):
        for posts in [HEALTHY, AT_RISK]:
            f = extract_nlp_features(posts)
            s = build_nlp_risk_summary(f)
            self.assertGreaterEqual(s["risk_boost"], 0.0)
            self.assertLessEqual(s["risk_boost"],    0.30)

    def test_at_risk_tier_is_moderate_or_elevated(self):
        f = extract_nlp_features(AT_RISK, LATE_NIGHT_TS)
        s = build_nlp_risk_summary(f)
        self.assertIn(s["nlp_risk_tier"], {"moderate", "elevated"})

    def test_healthy_tier_is_low(self):
        f = extract_nlp_features(HEALTHY, DAYTIME_TS)
        s = build_nlp_risk_summary(f)
        self.assertEqual(s["nlp_risk_tier"], "low")

    def test_at_risk_has_more_flags_than_healthy(self):
        h = build_nlp_risk_summary(extract_nlp_features(HEALTHY))["n_flags"]
        a = build_nlp_risk_summary(extract_nlp_features(AT_RISK, LATE_NIGHT_TS))["n_flags"]
        self.assertGreater(a, h)

    def test_flags_have_research_citations(self):
        f = extract_nlp_features(AT_RISK)
        s = build_nlp_risk_summary(f)
        for flag in s["flags"]:
            self.assertIn("research", flag)
            self.assertGreater(len(flag["research"]), 5)

    def test_recommendations_are_strings(self):
        f = extract_nlp_features(AT_RISK)
        s = build_nlp_risk_summary(f)
        for rec in s["recommendations"]:
            self.assertIsInstance(rec, str)

    def test_at_risk_nonzero_boost(self):
        f = extract_nlp_features(AT_RISK, LATE_NIGHT_TS)
        s = build_nlp_risk_summary(f)
        self.assertGreater(s["risk_boost"], 0.0)

    def test_flags_severity_valid(self):
        valid = {"high", "medium", "low"}
        f = extract_nlp_features(AT_RISK)
        s = build_nlp_risk_summary(f)
        for flag in s["flags"]:
            self.assertIn(flag["severity"], valid)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  SentinelMind - NLP Feature Extractor Tests")
    print("=" * 55 + "\n")

    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestHelpers))
    suite.addTests(loader.loadTestsFromTestCase(TestExtractFeatures))
    suite.addTests(loader.loadTestsFromTestCase(TestBuildRiskSummary))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    passed = result.testsRun - len(result.failures) - len(result.errors)
    print(f"\n  {passed}/{result.testsRun} passed")
    if not result.failures and not result.errors:
        print("  All tests passed ✓")
