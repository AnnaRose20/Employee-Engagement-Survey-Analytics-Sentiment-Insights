from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

RAW_SURVEY_PATH = RAW_DIR / "employee_survey_raw.csv"
CLEAN_SURVEY_PATH = PROCESSED_DIR / "employee_survey_clean.csv"

DEPARTMENT_SUMMARY_PATH = OUTPUT_DIR / "engagement_summary_by_department.csv"
ROLE_SUMMARY_PATH = OUTPUT_DIR / "engagement_summary_by_role_level.csv"
SENTIMENT_TOPIC_PATH = OUTPUT_DIR / "sentiment_topic_summary.csv"
RECOMMENDATIONS_PATH = OUTPUT_DIR / "improvement_recommendations.csv"
EXECUTIVE_SUMMARY_PATH = OUTPUT_DIR / "executive_summary.md"

SCORE_COLUMNS = [
    "engagement_score",
    "manager_support",
    "workload_balance",
    "psychological_safety",
    "belonging",
    "career_growth",
    "recognition",
    "wellbeing",
    "enablement",
]

THEME_KEYWORDS = {
    "Workload": [
        "workload", "pressure", "burnout", "overloaded", "stress",
        "capacity", "deadline", "too much", "balance"
    ],
    "Leadership Communication": [
        "communication", "manager", "leadership", "direction",
        "feedback", "alignment", "transparent", "clarity"
    ],
    "Career Growth": [
        "career", "growth", "promotion", "learning", "development",
        "training", "mentoring", "future"
    ],
    "Recognition": [
        "recognition", "appreciated", "thanks", "valued",
        "reward", "visible", "acknowledged"
    ],
    "Collaboration": [
        "team", "collaboration", "support", "colleagues",
        "together", "handover", "cross-functional"
    ],
    "Tools and Enablement": [
        "tool", "system", "process", "automation",
        "documentation", "workflow", "slow", "manual"
    ],
    "Wellbeing": [
        "wellbeing", "health", "flexible", "remote",
        "work life", "self care", "energy", "safe"
    ],
}
