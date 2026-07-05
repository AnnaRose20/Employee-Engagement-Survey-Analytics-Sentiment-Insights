import pandas as pd

from src.config import SCORE_COLUMNS


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [
        col.strip().lower().replace(" ", "_").replace("-", "_")
        for col in df.columns
    ]
    return df


def validate_score_range(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in SCORE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].clip(lower=1, upper=5)
    return df


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "open_text_feedback" in df.columns:
        df["open_text_feedback"] = df["open_text_feedback"].fillna("").astype(str)

    for col in SCORE_COLUMNS:
        if col in df.columns:
            department_median = df.groupby("department")[col].transform("median")
            df[col] = df[col].fillna(department_median)
            df[col] = df[col].fillna(df[col].median())

    return df


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    available_score_cols = [col for col in SCORE_COLUMNS if col in df.columns]
    df["overall_engagement_index"] = df[available_score_cols].mean(axis=1).round(2)

    def category(score: float) -> str:
        if score >= 4.2:
            return "Highly engaged"
        if score >= 3.4:
            return "Engaged"
        if score >= 2.7:
            return "Neutral"
        return "At risk"

    df["engagement_category"] = df["overall_engagement_index"].apply(category)
    df["low_engagement_flag"] = df["overall_engagement_index"] < 2.7
    df["low_workload_balance_flag"] = df["workload_balance"] <= 2
    df["low_growth_flag"] = df["career_growth"] <= 2
    df["low_recognition_flag"] = df["recognition"] <= 2

    return df


def preprocess_survey_data(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_column_names(df)

    if "response_id" in df.columns:
        df = df.drop_duplicates(subset=["response_id"], keep="first")
    else:
        df = df.drop_duplicates()

    df = validate_score_range(df)
    df = fill_missing_values(df)
    df = add_derived_columns(df)

    return df
