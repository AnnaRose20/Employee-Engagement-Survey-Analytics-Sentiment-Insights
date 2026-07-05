import random

import numpy as np
import pandas as pd

from src.config import RAW_DIR, RAW_SURVEY_PATH


random.seed(42)
np.random.seed(42)


DEPARTMENTS = [
    "Engineering",
    "People & Culture",
    "Sales",
    "Customer Success",
    "Finance",
    "Product",
    "Operations",
    "IT",
]

ROLE_LEVELS = [
    "Intern",
    "Junior",
    "Professional",
    "Senior",
    "Lead",
    "Manager",
]

REGIONS = [
    "Germany",
    "Czech Republic",
    "India",
    "United States",
    "Brazil",
    "Spain",
]

COMMENTS_POSITIVE = [
    "I feel supported by my manager and the team communication is clear.",
    "The team is collaborative and I feel trusted to take ownership.",
    "I appreciate the flexibility and the focus on wellbeing.",
    "The learning opportunities are strong and I can grow in my role.",
    "I feel recognized for my work and understand how my tasks create impact.",
    "The tools and documentation help me work efficiently.",
]

COMMENTS_MIXED = [
    "The team is supportive, but the workload can become high during peak periods.",
    "I like the company culture, but career growth could be more transparent.",
    "The work is meaningful, but some processes are still too manual.",
    "There is good collaboration, but communication across teams could improve.",
    "I feel mostly engaged, but recognition is not always consistent.",
    "The direction is clear, but we need better tooling and enablement.",
]

COMMENTS_NEGATIVE = [
    "The workload is too high and I often feel overloaded.",
    "Communication from leadership is unclear and priorities change too often.",
    "I do not see enough career growth or learning opportunities.",
    "The tools are slow and many workflows are manual and frustrating.",
    "I do not feel recognized and feedback is missing.",
    "The team is under pressure and wellbeing needs more attention.",
]


def bounded_score(mean: float, std: float = 1.0) -> int:
    """Generate a 1-5 survey score."""
    score = int(round(np.random.normal(mean, std)))
    return max(1, min(5, score))


def department_bias(department: str) -> float:
    """Create realistic department-level differences."""
    return {
        "Engineering": 0.0,
        "People & Culture": 0.4,
        "Sales": -0.2,
        "Customer Success": -0.3,
        "Finance": 0.1,
        "Product": 0.2,
        "Operations": -0.4,
        "IT": 0.0,
    }.get(department, 0.0)


def choose_comment(overall_mean: float) -> str:
    if overall_mean >= 4.0:
        return random.choice(COMMENTS_POSITIVE)
    if overall_mean >= 3.0:
        return random.choice(COMMENTS_MIXED)
    return random.choice(COMMENTS_NEGATIVE)


def generate_employee_survey_data(n: int = 600) -> pd.DataFrame:
    rows = []

    for idx in range(1, n + 1):
        department = random.choice(DEPARTMENTS)
        role_level = random.choice(ROLE_LEVELS)
        region = random.choice(REGIONS)
        tenure_years = round(max(0.1, np.random.exponential(scale=3.2)), 1)

        base = 3.4 + department_bias(department)

        if role_level in ["Intern", "Junior"]:
            career_mean = base + 0.4
            enablement_mean = base - 0.1
        elif role_level in ["Lead", "Manager"]:
            career_mean = base - 0.1
            enablement_mean = base + 0.1
        else:
            career_mean = base
            enablement_mean = base

        manager_support = bounded_score(base + np.random.normal(0, 0.2))
        workload_balance = bounded_score(base - 0.2 + np.random.normal(0, 0.3))
        psychological_safety = bounded_score(base + 0.1)
        belonging = bounded_score(base + 0.1)
        career_growth = bounded_score(career_mean)
        recognition = bounded_score(base - 0.1)
        wellbeing = bounded_score(base - 0.1)
        enablement = bounded_score(enablement_mean)
        engagement_score = int(
            round(
                np.mean(
                    [
                        manager_support,
                        workload_balance,
                        psychological_safety,
                        belonging,
                        career_growth,
                        recognition,
                        wellbeing,
                        enablement,
                    ]
                )
            )
        )

        overall_mean = np.mean(
            [
                engagement_score,
                manager_support,
                workload_balance,
                psychological_safety,
                belonging,
                career_growth,
                recognition,
                wellbeing,
                enablement,
            ]
        )

        rows.append(
            {
                "response_id": f"R{idx:05d}",
                "department": department,
                "role_level": role_level,
                "region": region,
                "tenure_years": tenure_years,
                "engagement_score": engagement_score,
                "manager_support": manager_support,
                "workload_balance": workload_balance,
                "psychological_safety": psychological_safety,
                "belonging": belonging,
                "career_growth": career_growth,
                "recognition": recognition,
                "wellbeing": wellbeing,
                "enablement": enablement,
                "open_text_feedback": choose_comment(overall_mean),
            }
        )

    df = pd.DataFrame(rows)

    missing_indices = np.random.choice(df.index, size=10, replace=False)
    df.loc[missing_indices[:5], "open_text_feedback"] = ""
    df.loc[missing_indices[5:], "career_growth"] = np.nan

    duplicate_rows = df.sample(3, random_state=42)
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    return df


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_employee_survey_data(n=600)
    df.to_csv(RAW_SURVEY_PATH, index=False)
    print(f"Generated raw survey data: {RAW_SURVEY_PATH}")
    print(f"Rows: {len(df)}")


if __name__ == "__main__":
    main()
