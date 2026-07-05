import pandas as pd

from src.analytics import create_recommendations, identify_key_drivers, summarize_by_group
from src.config import (
    CLEAN_SURVEY_PATH,
    DEPARTMENT_SUMMARY_PATH,
    EXECUTIVE_SUMMARY_PATH,
    OUTPUT_DIR,
    PROCESSED_DIR,
    RAW_SURVEY_PATH,
    RECOMMENDATIONS_PATH,
    ROLE_SUMMARY_PATH,
    SENTIMENT_TOPIC_PATH,
)
from src.preprocess import preprocess_survey_data
from src.sentiment_topics import add_sentiment_and_themes, create_sentiment_topic_summary


def build_executive_summary(
    clean_df: pd.DataFrame,
    department_summary: pd.DataFrame,
    recommendations: pd.DataFrame,
) -> str:
    overall_engagement = clean_df["overall_engagement_index"].mean().round(2)
    response_count = clean_df["response_id"].nunique()
    lowest_department = department_summary.iloc[0]["department"]
    lowest_department_score = department_summary.iloc[0]["avg_engagement"]

    sentiment_counts = clean_df["sentiment"].value_counts(normalize=True).mul(100).round(1)
    positive_rate = sentiment_counts.get("Positive", 0.0)
    negative_rate = sentiment_counts.get("Negative", 0.0)

    top_recommendations = recommendations.head(5)

    lines = [
        "# Executive Summary",
        "",
        "## Overall result",
        "",
        f"- Total survey responses analysed: **{response_count}**",
        f"- Overall engagement index: **{overall_engagement}/5**",
        f"- Positive open-text sentiment rate: **{positive_rate}%**",
        f"- Negative open-text sentiment rate: **{negative_rate}%**",
        f"- Lowest-scoring department: **{lowest_department}** with **{lowest_department_score}/5**",
        "",
        "## Main interpretation",
        "",
        (
            "The analysis combines quantitative engagement scores with qualitative "
            "open-text feedback. The goal is to identify where engagement is strong, "
            "where risk indicators appear, and which themes should be discussed with "
            "stakeholders before planning actions."
        ),
        "",
        "## Recommended action priorities",
        "",
    ]

    for _, row in top_recommendations.iterrows():
        lines.append(
            f"- **{row['priority']} | {row['area']} | {row['issue']}**: "
            f"{row['recommendation']}"
        )

    lines.extend(
        [
            "",
            "## Responsible analytics note",
            "",
            (
                "This project uses synthetic data. In a real employee listening program, "
                "results should be interpreted with anonymity thresholds, privacy rules, "
                "bias awareness, and careful stakeholder communication."
            ),
        ]
    )

    return "\n".join(lines)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(RAW_SURVEY_PATH)
    clean_df = preprocess_survey_data(raw_df)
    clean_df = add_sentiment_and_themes(clean_df)

    department_summary = summarize_by_group(clean_df, "department")
    role_summary = summarize_by_group(clean_df, "role_level")
    sentiment_topic_summary = create_sentiment_topic_summary(clean_df)
    recommendations = create_recommendations(department_summary, sentiment_topic_summary)
    drivers = identify_key_drivers(clean_df)

    clean_df.to_csv(CLEAN_SURVEY_PATH, index=False)
    department_summary.to_csv(DEPARTMENT_SUMMARY_PATH, index=False)
    role_summary.to_csv(ROLE_SUMMARY_PATH, index=False)
    sentiment_topic_summary.to_csv(SENTIMENT_TOPIC_PATH, index=False)
    recommendations.to_csv(RECOMMENDATIONS_PATH, index=False)
    drivers.to_csv(OUTPUT_DIR / "engagement_driver_correlations.csv", index=False)

    executive_summary = build_executive_summary(
        clean_df,
        department_summary,
        recommendations,
    )
    EXECUTIVE_SUMMARY_PATH.write_text(executive_summary, encoding="utf-8")

    print("Pipeline completed successfully.")
    print(f"Clean data: {CLEAN_SURVEY_PATH}")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
