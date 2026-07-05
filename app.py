import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import (
    CLEAN_SURVEY_PATH,
    EXECUTIVE_SUMMARY_PATH,
    RECOMMENDATIONS_PATH,
    SENTIMENT_TOPIC_PATH,
)


st.set_page_config(
    page_title="Employee Engagement People Insights",
    page_icon="📊",
    layout="wide",
)

st.title("Employee Engagement Survey Analytics & Sentiment Insights")
st.write(
    "A People Analytics prototype combining survey scores, sentiment analysis, "
    "topic discovery, and actionable HR recommendations."
)


@st.cache_data
def load_data():
    clean_df = pd.read_csv(CLEAN_SURVEY_PATH)
    sentiment_topics = pd.read_csv(SENTIMENT_TOPIC_PATH)
    recommendations = pd.read_csv(RECOMMENDATIONS_PATH)
    executive_summary = EXECUTIVE_SUMMARY_PATH.read_text(encoding="utf-8")
    return clean_df, sentiment_topics, recommendations, executive_summary


try:
    clean_df, sentiment_topics, recommendations, executive_summary = load_data()
except FileNotFoundError:
    st.error(
        "Required data files were not found. Run:\n\n"
        "python -m src.generate_survey_data\n\n"
        "python -m src.build_outputs"
    )
    st.stop()


st.sidebar.header("Filters")

departments = sorted(clean_df["department"].unique())
selected_departments = st.sidebar.multiselect(
    "Department",
    options=departments,
    default=departments,
)

sentiments = sorted(clean_df["sentiment"].unique())
selected_sentiments = st.sidebar.multiselect(
    "Sentiment",
    options=sentiments,
    default=sentiments,
)

filtered = clean_df[
    clean_df["department"].isin(selected_departments)
    & clean_df["sentiment"].isin(selected_sentiments)
].copy()

if filtered.empty:
    st.warning("No data available for the selected filters.")
    st.stop()


overall_engagement = round(filtered["overall_engagement_index"].mean(), 2)
response_count = filtered["response_id"].nunique()
negative_rate = round((filtered["sentiment"].eq("Negative").mean()) * 100, 1)
at_risk_rate = round((filtered["engagement_category"].eq("At risk").mean()) * 100, 1)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Responses", response_count)
col2.metric("Engagement Index", f"{overall_engagement}/5")
col3.metric("Negative Sentiment", f"{negative_rate}%")
col4.metric("At-Risk Responses", f"{at_risk_rate}%")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Executive Overview",
        "Engagement Scores",
        "Sentiment & Topics",
        "Recommendations",
        "Raw Data",
    ]
)

with tab1:
    st.subheader("Executive Summary")
    st.markdown(executive_summary)

with tab2:
    st.subheader("Engagement by Department")

    dept_filtered = (
        filtered.groupby("department")
        .agg(
            responses=("response_id", "count"),
            avg_engagement=("overall_engagement_index", "mean"),
            avg_manager_support=("manager_support", "mean"),
            avg_workload_balance=("workload_balance", "mean"),
            avg_career_growth=("career_growth", "mean"),
            avg_recognition=("recognition", "mean"),
            avg_wellbeing=("wellbeing", "mean"),
        )
        .reset_index()
    )

    for col in dept_filtered.columns:
        if col.startswith("avg_"):
            dept_filtered[col] = dept_filtered[col].round(2)

    fig = px.bar(
        dept_filtered.sort_values("avg_engagement"),
        x="department",
        y="avg_engagement",
        hover_data=[
            "responses",
            "avg_manager_support",
            "avg_workload_balance",
            "avg_career_growth",
            "avg_recognition",
            "avg_wellbeing",
        ],
        title="Average Engagement Index by Department",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(dept_filtered, use_container_width=True)

    st.subheader("Score Distribution")
    score_col = st.selectbox(
        "Select score",
        [
            "engagement_score",
            "manager_support",
            "workload_balance",
            "psychological_safety",
            "belonging",
            "career_growth",
            "recognition",
            "wellbeing",
            "enablement",
        ],
    )
    fig_hist = px.histogram(
        filtered,
        x=score_col,
        color="department",
        barmode="group",
        title=f"Distribution of {score_col.replace('_', ' ').title()}",
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with tab3:
    st.subheader("Sentiment Distribution")

    sentiment_counts = (
        filtered.groupby("sentiment")
        .agg(responses=("response_id", "count"))
        .reset_index()
    )

    fig_sentiment = px.pie(
        sentiment_counts,
        names="sentiment",
        values="responses",
        title="Open-Text Feedback Sentiment",
    )
    st.plotly_chart(fig_sentiment, use_container_width=True)

    st.subheader("Theme Frequency")

    theme_counts = (
        filtered.groupby(["primary_theme", "sentiment"])
        .agg(responses=("response_id", "count"))
        .reset_index()
    )

    fig_theme = px.bar(
        theme_counts,
        x="primary_theme",
        y="responses",
        color="sentiment",
        title="Feedback Themes by Sentiment",
    )
    st.plotly_chart(fig_theme, use_container_width=True)

    st.subheader("Sentiment Topic Summary")
    st.dataframe(sentiment_topics, use_container_width=True)

with tab4:
    st.subheader("Recommended Actions")
    st.dataframe(recommendations, use_container_width=True)

    priority_counts = (
        recommendations.groupby("priority")
        .agg(actions=("issue", "count"))
        .reset_index()
    )
    fig_priority = px.bar(
        priority_counts,
        x="priority",
        y="actions",
        title="Recommended Actions by Priority",
    )
    st.plotly_chart(fig_priority, use_container_width=True)

with tab5:
    st.subheader("Filtered Survey Data")
    st.dataframe(filtered, use_container_width=True)

    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download filtered data as CSV",
        data=csv,
        file_name="filtered_employee_survey_data.csv",
        mime="text/csv",
    )
