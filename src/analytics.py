import pandas as pd

from src.config import SCORE_COLUMNS


def summarize_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    grouped = (
        df.groupby(group_col)
        .agg(
            responses=("response_id", "count"),
            avg_engagement=("overall_engagement_index", "mean"),
            avg_manager_support=("manager_support", "mean"),
            avg_workload_balance=("workload_balance", "mean"),
            avg_psychological_safety=("psychological_safety", "mean"),
            avg_belonging=("belonging", "mean"),
            avg_career_growth=("career_growth", "mean"),
            avg_recognition=("recognition", "mean"),
            avg_wellbeing=("wellbeing", "mean"),
            avg_enablement=("enablement", "mean"),
            low_engagement_rate=("low_engagement_flag", "mean"),
            low_workload_balance_rate=("low_workload_balance_flag", "mean"),
            low_growth_rate=("low_growth_flag", "mean"),
            low_recognition_rate=("low_recognition_flag", "mean"),
        )
        .reset_index()
    )

    percentage_cols = [
        "low_engagement_rate",
        "low_workload_balance_rate",
        "low_growth_rate",
        "low_recognition_rate",
    ]

    average_cols = [
        col for col in grouped.columns
        if col.startswith("avg_")
    ]

    grouped[average_cols] = grouped[average_cols].round(2)
    grouped[percentage_cols] = (grouped[percentage_cols] * 100).round(1)

    return grouped.sort_values(by="avg_engagement", ascending=True)


def identify_key_drivers(df: pd.DataFrame) -> pd.DataFrame:
    correlations = []

    for col in SCORE_COLUMNS:
        if col == "engagement_score":
            continue
        corr = df[col].corr(df["overall_engagement_index"])
        correlations.append(
            {
                "driver": col,
                "correlation_with_engagement": round(float(corr), 3),
            }
        )

    result = pd.DataFrame(correlations)
    result["driver"] = result["driver"].str.replace("_", " ").str.title()
    return result.sort_values(
        by="correlation_with_engagement",
        ascending=False,
    )


def create_recommendations(
    department_summary: pd.DataFrame,
    sentiment_topic_summary: pd.DataFrame,
) -> pd.DataFrame:
    recommendations = []

    for _, row in department_summary.iterrows():
        department = row["department"]
        avg_engagement = row["avg_engagement"]
        workload_risk = row["low_workload_balance_rate"]
        growth_risk = row["low_growth_rate"]
        recognition_risk = row["low_recognition_rate"]

        if avg_engagement < 3.0:
            recommendations.append(
                {
                    "priority": "High",
                    "area": department,
                    "issue": "Low overall engagement",
                    "recommendation": (
                        "Run a focused listening session with the department, "
                        "review top feedback themes, and agree on two measurable "
                        "improvement actions for the next quarter."
                    ),
                }
            )

        if workload_risk >= 25:
            recommendations.append(
                {
                    "priority": "High",
                    "area": department,
                    "issue": "Workload balance risk",
                    "recommendation": (
                        "Review workload distribution, recurring peak periods, "
                        "resource allocation, and manager enablement around capacity planning."
                    ),
                }
            )

        if growth_risk >= 25:
            recommendations.append(
                {
                    "priority": "Medium",
                    "area": department,
                    "issue": "Career growth concerns",
                    "recommendation": (
                        "Clarify career paths, improve development conversations, "
                        "and provide targeted learning opportunities."
                    ),
                }
            )

        if recognition_risk >= 25:
            recommendations.append(
                {
                    "priority": "Medium",
                    "area": department,
                    "issue": "Recognition concerns",
                    "recommendation": (
                        "Introduce more consistent recognition rituals and encourage "
                        "managers to provide timely feedback."
                    ),
                }
            )

    negative_topics = sentiment_topic_summary[
        sentiment_topic_summary["sentiment"] == "Negative"
    ].head(5)

    for _, row in negative_topics.iterrows():
        recommendations.append(
            {
                "priority": "Medium",
                "area": row["primary_theme"],
                "issue": f"Negative feedback theme: {row['topic_keywords']}",
                "recommendation": (
                    "Review representative comments for this theme, validate the pattern "
                    "with stakeholders, and define one practical improvement action."
                ),
            }
        )

    if not recommendations:
        recommendations.append(
            {
                "priority": "Low",
                "area": "Overall",
                "issue": "No major risk concentration detected",
                "recommendation": (
                    "Continue monitoring engagement trends and maintain regular "
                    "employee listening cycles."
                ),
            }
        )

    return pd.DataFrame(recommendations)
