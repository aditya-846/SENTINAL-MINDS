"""
SentinelMind - src/srn_utils.py
Parses PES University Student Registration Numbers (SRN).

SRN FORMAT:  PES1UG24AM188
             ^^^^           campus code  (PES1 = RR Campus, PES2 = EC Campus)
                 ^^         level        (UG / PG / PH)
                   ^^       joining year (24 = 2024)
                     ^^     branch code  (AM, CS, EC ...)
                       ^^^  roll number
"""

from datetime import datetime

CURRENT_YEAR = datetime.now().year

BRANCH_MAP = {
    "AM": "AI & Machine Learning",
    "CS": "Computer Science & Engineering",
    "EC": "Electronics & Communication",
    "ME": "Mechanical Engineering",
    "CV": "Civil Engineering",
    "BT": "Biotechnology",
    "DS": "Data Science",
    "IS": "Information Science & Engineering",
    "IM": "Information Science",
    "EE": "Electrical & Electronics",
    "CH": "Chemical Engineering",
    "AS": "Aerospace Engineering",
    "RO": "Robotics & Automation",
    "CY": "Cybersecurity",
}

CAMPUS_MAP = {
    "PES1": "RR Campus (Banashankari)",
    "PES2": "EC Campus (Electronic City)",
}

LEVEL_MAP = {
    "UG": "Undergraduate",
    "PG": "Postgraduate",
    "PH": "PhD",
}


def parse_srn(srn: str) -> dict:
    """
    Parse a PES SRN into structured metadata.

    Args:
        srn: e.g. "PES1UG24AM188"

    Returns:
        dict with campus, level, branch, joining_year, year_of_study etc.

    Raises:
        ValueError if the SRN is too short or malformed.
    """
    srn = srn.strip().upper()

    if len(srn) < 10:
        raise ValueError(f"SRN too short: '{srn}'. Expected format: PES1UG24AM188")

    campus_code = srn[:4]
    level_code  = srn[4:6]
    year_digits = srn[6:8]
    branch_code = srn[8:10]
    roll_number = srn[10:]

    if not year_digits.isdigit():
        raise ValueError(f"Cannot read year digits from SRN: '{srn}'")

    joining_year  = 2000 + int(year_digits)
    duration      = 4 if level_code == "UG" else 2
    year_of_study = max(1, min(CURRENT_YEAR - joining_year + 1, duration))

    return {
        "srn":            srn,
        "campus_code":    campus_code,
        "campus_name":    CAMPUS_MAP.get(campus_code, campus_code),
        "level_code":     level_code,
        "level_name":     LEVEL_MAP.get(level_code, level_code),
        "joining_year":   joining_year,
        "expected_grad":  joining_year + duration,
        "branch_code":    branch_code,
        "branch_name":    BRANCH_MAP.get(branch_code, branch_code),
        "roll_number":    roll_number,
        "year_of_study":  year_of_study,
        "is_final_year":  year_of_study >= duration,
    }


def enrich_student_with_srn(student_data: dict) -> dict:
    """
    Given a student dict containing an 'srn' key, parse it and
    merge metadata back into the record.

    Sets student_id, year_of_study, program from SRN if not already present.
    Attaches full parsed metadata under 'srn_meta'.
    Returns the original dict unchanged if SRN is missing or malformed.
    """
    srn = student_data.get("srn", "")
    if not srn:
        return student_data

    try:
        meta = parse_srn(srn)
    except ValueError:
        return student_data

    enriched = dict(student_data)

    if not enriched.get("student_id"):
        enriched["student_id"] = srn
    if "year_of_study" not in enriched:
        enriched["year_of_study"] = meta["year_of_study"]
    if "program" not in enriched:
        enriched["program"] = meta["branch_name"]

    enriched["srn_meta"] = meta
    return enriched


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    samples = [
        "PES1UG24AM188",
        "PES2UG22CS045",
        "PES1UG23EC301",
        "PES1PG24DS010",
        "PES1UG21ME099",
    ]

    print("\nSRN Parser Demo")
    print("=" * 55)
    for srn in samples:
        m = parse_srn(srn)
        print(f"\n  {m['srn']}")
        print(f"    Campus : {m['campus_name']}")
        print(f"    Branch : {m['branch_name']} ({m['branch_code']})")
        print(f"    Level  : {m['level_name']}")
        print(f"    Batch  : {m['joining_year']} - {m['expected_grad']}")
        print(f"    Year   : Year {m['year_of_study']}  |  Final: {m['is_final_year']}")
