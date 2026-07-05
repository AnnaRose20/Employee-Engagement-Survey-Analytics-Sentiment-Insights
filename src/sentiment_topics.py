import re
from collections import Counter
from typing import Dict, List

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import THEME_KEYWORDS


POSITIVE_WORDS = {
    "supported", "clear", "collaborative", "trusted", "ownership",
    "appreciate", "flexibility", "wellbeing", "learning", "grow",
    "recognized", "impact", "efficiently", "strong", "meaningful",
}

NEGATIVE_WORDS = {
    "high", "overloaded", "unclear", "manual", "frustrating",
    "missing", "pressure", "slow", "stress", "burnout",
    "change", "too much", "not", "under pressure",
}


def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def classify_sentiment(text: str) -> str:
    clean = normalize_text(text)

    if not clean:
        return "No comment"

    positive_count = sum(1 for word in POSITIVE_WORDS if word in clean)
    negative_count = sum(1 for word in NEGATIVE_WORDS if word in clean)

    if positive_count > negative_count:
        return "Positive"
    if negative_count > positive_count:
        return "Negative"
    return "Neutral"


def detect_themes(text: str) -> List[str]:
    clean = normalize_text(text)
    themes = []

    for theme, keywords in THEME_KEYWORDS.items():
        if any(keyword in clean for keyword in keywords):
            themes.append(theme)

    return themes if themes else ["General"]


def add_sentiment_and_themes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["clean_feedback"] = df["open_text_feedback"].apply(normalize_text)
    df["sentiment"] = df["open_text_feedback"].apply(classify_sentiment)
    df["themes"] = df["open_text_feedback"].apply(detect_themes)
    df["primary_theme"] = df["themes"].apply(lambda values: values[0] if values else "General")
    return df


def extract_top_keywords(texts: List[str], top_n: int = 8) -> str:
    words = []
    stopwords = {
        "the", "and", "is", "are", "to", "of", "in", "for", "my",
        "i", "we", "it", "a", "an", "with", "but", "can", "be",
        "by", "from", "this", "that", "our", "not", "too"
    }

    for text in texts:
        for word in normalize_text(text).split():
            if len(word) > 2 and word not in stopwords:
                words.append(word)

    common = Counter(words).most_common(top_n)
    return ", ".join([word for word, _ in common])


def cluster_feedback_topics(df: pd.DataFrame, n_clusters: int = 5) -> pd.DataFrame:
    feedback_df = df[df["clean_feedback"].str.len() > 0].copy()

    if len(feedback_df) < n_clusters:
        feedback_df["topic_cluster"] = 0
        feedback_df["topic_keywords"] = extract_top_keywords(feedback_df["clean_feedback"].tolist())
        return feedback_df

    vectorizer = TfidfVectorizer(
        max_features=200,
        min_df=2,
        ngram_range=(1, 2),
        stop_words="english",
    )

    matrix = vectorizer.fit_transform(feedback_df["clean_feedback"])
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    feedback_df["topic_cluster"] = kmeans.fit_predict(matrix)

    terms = vectorizer.get_feature_names_out()
    cluster_keywords: Dict[int, str] = {}

    for cluster_id in range(n_clusters):
        center = kmeans.cluster_centers_[cluster_id]
        top_indices = center.argsort()[-8:][::-1]
        cluster_keywords[cluster_id] = ", ".join(terms[i] for i in top_indices)

    feedback_df["topic_keywords"] = feedback_df["topic_cluster"].map(cluster_keywords)

    return feedback_df


def create_sentiment_topic_summary(df: pd.DataFrame) -> pd.DataFrame:
    df = add_sentiment_and_themes(df)
    clustered = cluster_feedback_topics(df)

    summary = (
        clustered.groupby(["primary_theme", "sentiment", "topic_cluster", "topic_keywords"])
        .agg(
            response_count=("response_id", "count"),
            avg_engagement=("overall_engagement_index", "mean"),
            avg_workload_balance=("workload_balance", "mean"),
            avg_manager_support=("manager_support", "mean"),
        )
        .reset_index()
    )

    summary["avg_engagement"] = summary["avg_engagement"].round(2)
    summary["avg_workload_balance"] = summary["avg_workload_balance"].round(2)
    summary["avg_manager_support"] = summary["avg_manager_support"].round(2)

    return summary.sort_values(
        by=["response_count", "avg_engagement"],
        ascending=[False, True],
    )
