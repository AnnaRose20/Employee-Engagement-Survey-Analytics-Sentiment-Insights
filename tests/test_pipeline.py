from src.generate_survey_data import generate_employee_survey_data
from src.preprocess import preprocess_survey_data
from src.sentiment_topics import add_sentiment_and_themes, create_sentiment_topic_summary
from src.analytics import summarize_by_group, create_recommendations


def test_generated_data_has_expected_columns():
    df = generate_employee_survey_data(n=50)
    expected_columns = {
        "response_id",
        "department",
        "role_level",
        "region",
        "engagement_score",
        "manager_support",
        "workload_balance",
        "open_text_feedback",
    }
    assert expected_columns.issubset(set(df.columns))


def test_preprocessing_removes_duplicate_response_ids():
    df = generate_employee_survey_data(n=50)
    clean = preprocess_survey_data(df)
    assert clean["response_id"].is_unique


def test_preprocessing_creates_engagement_index():
    df = generate_employee_survey_data(n=50)
    clean = preprocess_survey_data(df)
    assert "overall_engagement_index" in clean.columns
    assert clean["overall_engagement_index"].between(1, 5).all()


def test_sentiment_and_theme_columns_created():
    df = generate_employee_survey_data(n=50)
    clean = preprocess_survey_data(df)
    enriched = add_sentiment_and_themes(clean)
    assert "sentiment" in enriched.columns
    assert "primary_theme" in enriched.columns


def test_summary_and_recommendations_created():
    df = generate_employee_survey_data(n=80)
    clean = preprocess_survey_data(df)
    enriched = add_sentiment_and_themes(clean)
    dept_summary = summarize_by_group(enriched, "department")
    topic_summary = create_sentiment_topic_summary(enriched)
    recommendations = create_recommendations(dept_summary, topic_summary)

    assert not dept_summary.empty
    assert not topic_summary.empty
    assert not recommendations.empty
