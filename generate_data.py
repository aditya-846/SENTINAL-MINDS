"""
SentinelMind - Student Data Generator
Generates realistic student behavioral/academic data for training.
Features engineered to capture early mental health risk signals.
"""

import numpy as np
import json
import random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

PROGRAMS = ["Computer Science", "Business", "Engineering", "Psychology", "Biology", "Arts", "Law", "Medicine"]
YEARS = [1, 2, 3, 4]
GENDERS = ["M", "F", "NB"]
HOUSING = ["on_campus", "off_campus", "family_home"]
SCHOLARSHIP = ["none", "partial", "full"]


def random_date_streak(base_date, n_weeks=12):
    """Generate weekly snapshots over a semester."""
    return [(base_date + timedelta(weeks=i)).strftime("%Y-%m-%d") for i in range(n_weeks)]


def generate_normal_student(student_id):
    """Generate a normal/healthy student profile with natural variance."""
    year = random.choice(YEARS)
    program = random.choice(PROGRAMS)
    semester_week = np.random.randint(1, 16)

    # Academic performance — stable, possibly slight downward trend near exams
    base_gpa = np.random.uniform(2.5, 4.0)
    gpa_noise = np.random.normal(0, 0.1)
    gpa = float(np.clip(base_gpa + gpa_noise, 0.0, 4.0))

    # Attendance — generally high
    attendance_rate = float(np.clip(np.random.normal(0.85, 0.08), 0.60, 1.0))

    # Assignment submission rate
    assignment_submission_rate = float(np.clip(np.random.normal(0.88, 0.07), 0.60, 1.0))

    # Late submissions (as fraction)
    late_submission_rate = float(np.clip(np.random.normal(0.10, 0.06), 0.0, 0.40))

    # Social/extracurricular engagement
    club_participation = np.random.randint(0, 4)
    campus_events_attended = np.random.randint(0, 8)
    library_visits_per_week = float(np.clip(np.random.normal(3.5, 1.5), 0, 14))

    # LMS (Learning Management System) signals
    lms_logins_per_week = float(np.clip(np.random.normal(8, 2.5), 1, 25))
    forum_posts_per_week = float(np.clip(np.random.normal(2.5, 1.2), 0, 12))
    avg_session_duration_min = float(np.clip(np.random.normal(45, 15), 5, 120))

    # Counseling/support interactions
    counseling_visits = np.random.choice([0, 0, 0, 0, 1, 1, 2], p=[0.55, 0.15, 0.10, 0.08, 0.07, 0.03, 0.02])
    academic_advisor_meetings = np.random.randint(0, 4)

    # Dining hall & campus engagement
    dining_swipes_per_week = float(np.clip(np.random.normal(10, 2.5), 0, 21))
    gym_visits_per_week = float(np.clip(np.random.normal(2.5, 1.5), 0, 10))

    # Communication patterns (email response latency in hours)
    avg_email_response_hours = float(np.clip(np.random.normal(18, 8), 1, 72))

    # Grade trend over last 4 assessments (slope)
    grade_trend = float(np.random.normal(0.0, 0.05))  # near-zero drift

    # Peer interaction score (survey-based proxy, 1–10)
    peer_interaction_score = float(np.clip(np.random.normal(6.5, 1.5), 1, 10))

    # Sleep regularity proxy (login time variance — high variance = irregular sleep)
    login_time_variance = float(np.clip(np.random.normal(1.5, 0.5), 0.2, 5.0))

    # Financial stress indicator (proxy: cafeteria declining balance alerts)
    financial_stress_flag = int(np.random.choice([0, 1], p=[0.85, 0.15]))

    # Risk label — normal
    risk_score = float(np.clip(np.random.normal(0.12, 0.05), 0.0, 0.30))
    risk_label = "normal"

    return {
        "student_id": f"STU_{student_id:06d}",
        "year_of_study": year,
        "program": program,
        "gender": random.choice(GENDERS),
        "housing_type": random.choice(HOUSING),
        "scholarship_status": random.choice(SCHOLARSHIP),
        "semester_week": semester_week,

        # Academic signals
        "gpa": round(gpa, 3),
        "gpa_previous_semester": round(float(np.clip(base_gpa + np.random.normal(0, 0.08), 0, 4.0)), 3),
        "attendance_rate": round(attendance_rate, 3),
        "assignment_submission_rate": round(assignment_submission_rate, 3),
        "late_submission_rate": round(late_submission_rate, 3),
        "grade_trend_slope": round(grade_trend, 4),
        "exam_scores_avg": round(float(np.clip(np.random.normal(72, 10), 30, 100)), 2),

        # Digital engagement (LMS)
        "lms_logins_per_week": round(lms_logins_per_week, 2),
        "forum_posts_per_week": round(forum_posts_per_week, 2),
        "avg_session_duration_min": round(avg_session_duration_min, 2),
        "login_time_variance_hours": round(login_time_variance, 3),

        # Physical presence
        "library_visits_per_week": round(library_visits_per_week, 2),
        "dining_swipes_per_week": round(dining_swipes_per_week, 2),
        "gym_visits_per_week": round(gym_visits_per_week, 2),

        # Social engagement
        "club_participation_count": int(club_participation),
        "campus_events_attended": int(campus_events_attended),
        "peer_interaction_score": round(peer_interaction_score, 2),
        "avg_email_response_hours": round(avg_email_response_hours, 2),

        # Support system usage
        "counseling_visits_semester": int(counseling_visits),
        "academic_advisor_meetings": int(academic_advisor_meetings),

        # Contextual flags
        "financial_stress_flag": financial_stress_flag,
        "recent_life_event_flag": int(np.random.choice([0, 1], p=[0.90, 0.10])),

        # Target
        "risk_score": round(risk_score, 4),
        "risk_label": risk_label
    }


def generate_anomalous_student(student_id):
    """
    Generate a student showing early mental health risk signals.
    Multiple co-occurring degradation patterns typical of at-risk students.
    """
    year = random.choice(YEARS)
    program = random.choice(PROGRAMS)
    semester_week = np.random.randint(4, 16)  # anomalies emerge mid-semester

    # Pattern type — different risk profiles
    pattern = random.choice([
        "academic_decline",       # grades/attendance drop sharply
        "social_withdrawal",      # disengagement from campus life
        "digital_withdrawal",     # stops logging into LMS
        "sleep_disruption",       # erratic login times, late submissions
        "multi_domain_collapse",  # everything degrades simultaneously
    ])

    # Base — starts normal but degrades
    base_gpa = np.random.uniform(2.0, 3.5)

    if pattern == "academic_decline":
        gpa = float(np.clip(base_gpa - np.random.uniform(0.4, 1.0), 0.5, 2.5))
        attendance_rate = float(np.clip(np.random.normal(0.55, 0.12), 0.20, 0.70))
        assignment_submission_rate = float(np.clip(np.random.normal(0.55, 0.12), 0.20, 0.75))
        late_submission_rate = float(np.clip(np.random.normal(0.40, 0.12), 0.20, 0.80))
        lms_logins_per_week = float(np.clip(np.random.normal(3.5, 1.5), 0.5, 8))
        forum_posts_per_week = float(np.clip(np.random.normal(0.5, 0.5), 0, 3))
        peer_interaction_score = float(np.clip(np.random.normal(4.5, 1.5), 1, 7))
        dining_swipes_per_week = float(np.clip(np.random.normal(7, 2), 2, 14))
        gym_visits_per_week = float(np.clip(np.random.normal(1, 0.8), 0, 4))
        login_time_variance = float(np.clip(np.random.normal(3, 1), 1.5, 6))
        grade_trend = float(np.random.uniform(-0.25, -0.08))

    elif pattern == "social_withdrawal":
        gpa = float(np.clip(base_gpa + np.random.normal(0, 0.15), 1.5, 3.8))
        attendance_rate = float(np.clip(np.random.normal(0.70, 0.10), 0.45, 0.85))
        assignment_submission_rate = float(np.clip(np.random.normal(0.72, 0.10), 0.45, 0.88))
        late_submission_rate = float(np.clip(np.random.normal(0.22, 0.08), 0.08, 0.45))
        lms_logins_per_week = float(np.clip(np.random.normal(5, 2), 1, 10))
        forum_posts_per_week = float(np.clip(np.random.normal(0.2, 0.3), 0, 1.5))
        peer_interaction_score = float(np.clip(np.random.normal(2.5, 1.0), 1, 5))
        dining_swipes_per_week = float(np.clip(np.random.normal(4, 2), 0, 9))
        gym_visits_per_week = float(np.clip(np.random.normal(0.5, 0.5), 0, 2))
        login_time_variance = float(np.clip(np.random.normal(2, 0.7), 0.8, 4))
        grade_trend = float(np.random.uniform(-0.10, 0.02))

    elif pattern == "digital_withdrawal":
        gpa = float(np.clip(base_gpa - np.random.uniform(0.1, 0.5), 1.0, 3.2))
        attendance_rate = float(np.clip(np.random.normal(0.62, 0.12), 0.30, 0.78))
        assignment_submission_rate = float(np.clip(np.random.normal(0.50, 0.15), 0.20, 0.70))
        late_submission_rate = float(np.clip(np.random.normal(0.45, 0.12), 0.20, 0.75))
        lms_logins_per_week = float(np.clip(np.random.normal(1.5, 1.0), 0, 4))
        forum_posts_per_week = float(np.clip(np.random.normal(0.1, 0.2), 0, 1))
        peer_interaction_score = float(np.clip(np.random.normal(4.0, 1.5), 1, 7))
        dining_swipes_per_week = float(np.clip(np.random.normal(8, 2.5), 2, 15))
        gym_visits_per_week = float(np.clip(np.random.normal(1.5, 1), 0, 5))
        login_time_variance = float(np.clip(np.random.normal(4.5, 1.2), 2, 7))
        grade_trend = float(np.random.uniform(-0.20, -0.05))

    elif pattern == "sleep_disruption":
        gpa = float(np.clip(base_gpa - np.random.uniform(0.2, 0.6), 1.0, 3.2))
        attendance_rate = float(np.clip(np.random.normal(0.65, 0.12), 0.35, 0.80))
        assignment_submission_rate = float(np.clip(np.random.normal(0.65, 0.12), 0.35, 0.80))
        late_submission_rate = float(np.clip(np.random.normal(0.50, 0.12), 0.25, 0.80))
        lms_logins_per_week = float(np.clip(np.random.normal(6, 2), 2, 12))
        forum_posts_per_week = float(np.clip(np.random.normal(1.5, 1), 0, 5))
        peer_interaction_score = float(np.clip(np.random.normal(4.5, 1.5), 1, 7))
        dining_swipes_per_week = float(np.clip(np.random.normal(7, 2.5), 1, 15))
        gym_visits_per_week = float(np.clip(np.random.normal(1.5, 1.0), 0, 5))
        login_time_variance = float(np.clip(np.random.normal(5.5, 1.0), 3, 8))  # KEY signal
        grade_trend = float(np.random.uniform(-0.18, -0.03))

    else:  # multi_domain_collapse — most severe
        gpa = float(np.clip(base_gpa - np.random.uniform(0.5, 1.3), 0.5, 2.2))
        attendance_rate = float(np.clip(np.random.normal(0.45, 0.12), 0.15, 0.65))
        assignment_submission_rate = float(np.clip(np.random.normal(0.40, 0.12), 0.15, 0.60))
        late_submission_rate = float(np.clip(np.random.normal(0.55, 0.12), 0.30, 0.85))
        lms_logins_per_week = float(np.clip(np.random.normal(2, 1.2), 0, 5))
        forum_posts_per_week = float(np.clip(np.random.normal(0.2, 0.3), 0, 1.5))
        peer_interaction_score = float(np.clip(np.random.normal(2.0, 1.0), 1, 4))
        dining_swipes_per_week = float(np.clip(np.random.normal(4, 2), 0, 9))
        gym_visits_per_week = float(np.clip(np.random.normal(0.3, 0.4), 0, 2))
        login_time_variance = float(np.clip(np.random.normal(5.0, 1.2), 2.5, 8))
        grade_trend = float(np.random.uniform(-0.35, -0.10))

    avg_session_duration_min = float(np.clip(np.random.normal(20, 10), 2, 60))
    club_participation = np.random.randint(0, 2)
    campus_events_attended = np.random.randint(0, 3)
    library_visits_per_week = float(np.clip(np.random.normal(1.5, 1.0), 0, 6))
    avg_email_response_hours = float(np.clip(np.random.normal(48, 18), 12, 120))
    counseling_visits = np.random.choice([0, 1, 2, 3], p=[0.45, 0.30, 0.15, 0.10])
    academic_advisor_meetings = np.random.randint(0, 3)
    risk_score = float(np.clip(np.random.normal(0.72, 0.12), 0.45, 1.0))

    return {
        "student_id": f"STU_{student_id:06d}",
        "year_of_study": year,
        "program": program,
        "gender": random.choice(GENDERS),
        "housing_type": random.choice(HOUSING),
        "scholarship_status": random.choice(SCHOLARSHIP),
        "semester_week": semester_week,

        "gpa": round(gpa, 3),
        "gpa_previous_semester": round(float(np.clip(base_gpa + np.random.normal(0.1, 0.1), 0, 4.0)), 3),
        "attendance_rate": round(attendance_rate, 3),
        "assignment_submission_rate": round(assignment_submission_rate, 3),
        "late_submission_rate": round(late_submission_rate, 3),
        "grade_trend_slope": round(grade_trend, 4),
        "exam_scores_avg": round(float(np.clip(np.random.normal(52, 14), 20, 85)), 2),

        "lms_logins_per_week": round(lms_logins_per_week, 2),
        "forum_posts_per_week": round(forum_posts_per_week, 2),
        "avg_session_duration_min": round(avg_session_duration_min, 2),
        "login_time_variance_hours": round(login_time_variance, 3),

        "library_visits_per_week": round(library_visits_per_week, 2),
        "dining_swipes_per_week": round(dining_swipes_per_week, 2),
        "gym_visits_per_week": round(gym_visits_per_week, 2),

        "club_participation_count": int(club_participation),
        "campus_events_attended": int(campus_events_attended),
        "peer_interaction_score": round(peer_interaction_score, 2),
        "avg_email_response_hours": round(avg_email_response_hours, 2),

        "counseling_visits_semester": int(counseling_visits),
        "academic_advisor_meetings": int(academic_advisor_meetings),

        "financial_stress_flag": int(np.random.choice([0, 1], p=[0.60, 0.40])),
        "recent_life_event_flag": int(np.random.choice([0, 1], p=[0.55, 0.45])),

        "risk_score": round(risk_score, 4),
        "risk_label": "anomalous",
        "risk_pattern": pattern
    }


print("Generating 100,000 normal student records...")
normal_records = [generate_normal_student(i) for i in range(1, 100_001)]

print("Generating 5,000 anomalous student records...")
anomalous_records = [generate_anomalous_student(i) for i in range(100_001, 105_001)]

# Save separately
with open("data/normal_students.json", "w") as f:
    json.dump(normal_records, f, indent=2)

with open("data/anomalous_students.json", "w") as f:
    json.dump(anomalous_records, f, indent=2)

# Save combined
all_records = normal_records + anomalous_records
with open("data/all_students.json", "w") as f:
    json.dump(all_records, f, indent=2)

print(f"\n✅ Done!")
print(f"   Normal records:    {len(normal_records):,}")
print(f"   Anomalous records: {len(anomalous_records):,}")
print(f"   Total:             {len(all_records):,}")
print(f"\nFiles saved:")
print(f"   data/normal_students.json")
print(f"   data/anomalous_students.json")
print(f"   data/all_students.json")

# Print sample
print("\n--- Sample Normal Student ---")
print(json.dumps(normal_records[0], indent=2))
print("\n--- Sample Anomalous Student ---")
print(json.dumps(anomalous_records[0], indent=2))
