import json
from collections.abc import Collection
import html
import re
import pandas as pd
import numpy as np



def drop_columns(df: pd.DataFrame, columns_to_drop: list[str]) -> pd.DataFrame:
    existing_columns_to_drop = [
        column for column in columns_to_drop if column in df.columns
    ]

    return df.drop(existing_columns_to_drop, axis=1)


def clean_raw_text(text: str, stop_words: Collection[str] = ()) -> str:
    if not isinstance(text, str):
        return ""

    emoji_pattern = re.compile("["
                               u"\U0001F600-\U0001F64F"  # emoticons
                               u"\U0001F300-\U0001F5FF"  # symbols & pictographs
                               u"\U0001F680-\U0001F6FF"  # transport & map symbols
                               u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
                               "]+", flags=re.UNICODE)

    text = re.sub(r'https?://\S+', '', text)

    text = html.unescape(text)
    text = text.replace("<null>", "")
    text = re.sub(r"<[^>]+>", "", text)

    text = text.replace("/", " ").replace("-", " ")
    text = re.sub(r"[.,!?—:;\"()\[\]{}*_\r\n]", " ", text)

    words = text.lower().split()

    if stop_words:
        words = [word for word in words if word not in stop_words]

    text = " ".join(words).strip()

    text = emoji_pattern.sub(r'', text)

    return text


def calculate_hourly_rate(df: pd.DataFrame, time_limitation_mapping) -> pd.Series:
    start_clean = df["Start_rate"].astype(str).str.replace(r'[^\d.]', '', regex=True)
    end_clean = df["End_rate"].astype(str).str.replace(r'[^\d.]', '', regex=True)
    cost_clean = df["Job_Cost"].astype(str).str.replace(r'[^\d.]', '', regex=True)

    start_arr = pd.to_numeric(start_clean, errors="coerce")
    end_arr = pd.to_numeric(end_clean, errors="coerce")
    job_cost = pd.to_numeric(cost_clean, errors="coerce")
    job_cost = np.where(np.isnan(job_cost), 0.0, job_cost)

    time_limitation_clean = df["Time_Limitation"].str.strip()
    total_project_hours = time_limitation_clean.map(time_limitation_mapping).fillna(120.0)

    start_is_nan = np.isnan(start_arr)
    end_is_nan = np.isnan(end_arr)

    cond_list = [
        ~start_is_nan & ~end_is_nan,
        start_is_nan & ~end_is_nan,
        ~start_is_nan & end_is_nan
    ]

    choice_list = [
        (start_arr + end_arr) / 2,
        end_arr / 2,
        start_arr
    ]

    hourly_avg = np.select(cond_list, choice_list, default=np.nan)

    fixed_calculated_rate = round(job_cost / total_project_hours, 2)

    is_valid_hourly = ~np.isnan(hourly_avg) & (hourly_avg > 4)

    hour_rate = np.where(
        is_valid_hourly,
        hourly_avg,
        fixed_calculated_rate
    )

    return pd.Series(hour_rate, index=df.index).fillna(0.0)


def process_upwork_dataset(
    df: pd.DataFrame,
    category_cols,
    applicants_mapping,
    payment_mapping,
    time_limitation_mapping,
    stop_words: Collection[str] = (),
) -> pd.DataFrame:
    # Row Filtering
    df = df.dropna(subset=["Description", "Job Title"])
    df = df.dropna(subset=category_cols, how="all")
    df = df[df["Description"].str.strip() != ""]
    df = df[df["Job Title"].str.strip() != ""]
    df = df.reset_index(drop=True)

    # Text Cleaning
    stop_words = frozenset(stop_words)
    df["title"] = df["Job Title"].apply(clean_raw_text, args=(stop_words,))
    df["description"] = df["Description"].apply(clean_raw_text, args=(stop_words,))

    # Skill Extraction
    df["skills"] = df[category_cols].apply(
        lambda row: [str(item).strip().lower() for item in row if pd.notna(item) and str(item).strip() != ""],
        axis=1
    )

    df["level"] = df["EX_level_demand"].replace({"Expert": "senior", "Intermediate": "mid", "Entry level": "junior"})

    # Feature Mapping
    df["applicants_num"] = df["Applicants_Num"].map(applicants_mapping).fillna(-1)
    df["is_hourly"] = df["Payment_type"].map(payment_mapping).fillna(-1)

    # Rate Calculation
    df["hour_rate"] = calculate_hourly_rate(df, time_limitation_mapping)

    #Rename columns
    df["spent"] = df["Spent($)"]
    df["country"] = df["Client_Country"]
    df["rating"] = df["Rating"]
    df["feedback_num"] = df["Feedback_Num"]
    df["raw_title"] = df["Job Title"]
    df["raw_description"] = df["Description"]

    # Final Cleanup
    columns_to_drop = category_cols + ["Payment_type", "Time_Limitation", "Job_Cost", "Start_rate", "End_rate", "is_hourly", "EX_level_demand", "Applicants_Num", "Job Title", "Description", "Spent($)", "Client_Country", "Rating", "Feedback_Num"]
    df = df[df["hour_rate"] > 4.0].reset_index(drop=True)
    df = drop_columns(df, columns_to_drop)

    # Create text for embeddings

    df["text_for_embeddings"] = (
        "query: Title: " + df["title"].fillna("")
        + ". Description: " + df["description"].fillna("")
        + ". Skills: " + df["skills"].str.join(", ")
    )

    return df


def preprocess_profiles(junior_df, mid_df, senior_df, cols_to_drop, stop_words):

    df_merged = pd.concat([junior_df, mid_df, senior_df], axis=0, ignore_index=True, sort=False)

    df_merged["skills"] = df_merged["skills"].apply(
        lambda skills: [
            skill.lower()
            for skill in (json.loads(skills) if isinstance(skills, str) else skills)
        ]
    )



    df_merged = df_merged.drop(columns=cols_to_drop)

    df_merged["raw_title"] = df_merged["title"]
    df_merged["raw_overview"] = df_merged["overview"]

    # Text Cleaning
    stop_words = frozenset(stop_words)
    df_merged["title"] = df_merged["title"].apply(clean_raw_text, args=(stop_words,))
    df_merged["overview"] = df_merged["overview"].apply(clean_raw_text, args=(stop_words,))

    # Create text for embeddings

    df_merged["text_for_embeddings"] = (
        "query: Title: " + df_merged["title"].fillna("")
        + ". Overview: " + df_merged["overview"].fillna("")
        + ". Skills: " + df_merged["skills"].str.join(", ")
    )

    return df_merged

def preprocess_categories(categories, stop_words):
    df_categories = pd.DataFrame(categories.items(), columns=["name", "description"])

    df_categories["name"] = df_categories["name"].apply(clean_raw_text, args=(stop_words,))
    df_categories["description"] = df_categories["description"].apply(clean_raw_text, args=(stop_words,))
    df_categories["text_for_embeddings"] = (
            "query: Name: " + df_categories["name"].fillna("")
            + ". Description: " + df_categories["description"].fillna("")
    )
    return df_categories
