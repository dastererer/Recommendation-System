import json
from collections.abc import Collection
import html
import re
import pandas as pd
import numpy as np



URL_PATTERN = re.compile(r"https?://\S+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
PUNCT_PATTERN = re.compile(r"[.,!?—:;\"()\[\]{}*_\r\n]")
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U0001F300-\U0001FAFF"  # symbols, pictographs, emoticons, transport, supplemental
    "\U00002600-\U000027BF"  # misc symbols & dingbats (e.g. ✨)
    "\uFE0F"                 # variation selector
    "]+",
    flags=re.UNICODE,
)


def drop_columns(df: pd.DataFrame, columns_to_drop: list[str]) -> pd.DataFrame:
    existing_columns_to_drop = list(
        dict.fromkeys(column for column in columns_to_drop if column in df.columns)
    )

    return df.drop(existing_columns_to_drop, axis=1)


def clean_raw_text(text: str, stop_words: Collection[str] = ()) -> str:
    if not isinstance(text, str):
        return ""

    text = URL_PATTERN.sub("", text)

    text = html.unescape(text)
    text = text.replace("<null>", "")
    text = HTML_TAG_PATTERN.sub("", text)
    text = EMOJI_PATTERN.sub(" ", text)

    text = text.replace("/", " ").replace("-", " ")
    text = PUNCT_PATTERN.sub(" ", text)

    words = text.lower().split()

    if stop_words:
        words = [word for word in words if word not in stop_words]

    return " ".join(words).strip()


def _parse_positive_numeric(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace(r"[^\d.]", "", regex=True)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    return numeric.where(numeric > 0, np.nan)


def _sample_applicants(
    series: pd.Series,
    applicants_mapping: dict,
    random_state: int = 42,
) -> pd.Series:
    rng = np.random.default_rng(random_state)
    result = np.full(len(series), -1, dtype=np.int64)

    for label, spec in applicants_mapping.items():
        mask = (series == label).to_numpy()
        count = int(mask.sum())
        if count == 0:
            continue
        if isinstance(spec, (tuple, list)) and len(spec) == 2:
            low, high = int(spec[0]), int(spec[1])
            result[mask] = rng.integers(low, high + 1, size=count)
        else:
            result[mask] = int(spec)

    return pd.Series(result, index=series.index)


def calculate_hourly_rate(df: pd.DataFrame, time_limitation_mapping) -> pd.Series:
    start_arr = _parse_positive_numeric(df["Start_rate"]).to_numpy(dtype=float)
    end_arr = _parse_positive_numeric(df["End_rate"]).to_numpy(dtype=float)
    job_cost = _parse_positive_numeric(df["Job_Cost"]).to_numpy(dtype=float)

    time_limitation_clean = df["Time_Limitation"].astype("string").str.strip()
    total_project_hours = time_limitation_clean.map(time_limitation_mapping).to_numpy(dtype=float)

    start_is_nan = np.isnan(start_arr)
    end_is_nan = np.isnan(end_arr)

    cond_list = [
        ~start_is_nan & ~end_is_nan,
        start_is_nan & ~end_is_nan,
        ~start_is_nan & end_is_nan,
    ]

    choice_list = [
        (start_arr + end_arr) / 2.0,
        end_arr,
        start_arr,
    ]

    hourly_avg = np.select(cond_list, choice_list, default=np.nan)

    valid_fixed_hours = ~np.isnan(job_cost) & ~np.isnan(total_project_hours) & (total_project_hours > 0)
    fixed_calculated_rate = np.where(
        valid_fixed_hours,
        np.round(job_cost / np.where(valid_fixed_hours, total_project_hours, 1.0), 2),
        np.nan,
    )

    hour_rate = np.where(~np.isnan(hourly_avg), hourly_avg, fixed_calculated_rate)

    return pd.Series(hour_rate, index=df.index, dtype=float)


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
        axis=1,
    )

    df["level"] = df["EX_level_demand"].replace({"Expert": "senior", "Intermediate": "mid", "Entry level": "junior"})

    # Feature Mapping
    df["applicants_num"] = df["Applicants_Num"].map(applicants_mapping)
    df["is_hourly"] = df["Payment_type"].map(payment_mapping).fillna(-1).astype(int)

    # Rate & Budget Calculation
    df["job_cost"] = _parse_positive_numeric(df["Job_Cost"])
    df["hour_rate"] = calculate_hourly_rate(df, time_limitation_mapping)

    # Rename columns
    df["spent"] = df["Spent($)"]
    df["country"] = df["Client_Country"]
    df["rating"] = df["Rating"]
    df["feedback_num"] = df["Feedback_Num"]
    df["raw_title"] = df["Job Title"]
    df["raw_description"] = df["Description"]

    # Final Cleanup: drop explicitly invalid low hourly rates (<= $4/hr), keep fixed-price & unspecified-rate jobs
    df = df[df["hour_rate"].isna() | (df["hour_rate"] > 4.0)].reset_index(drop=True)

    columns_to_drop = category_cols + [
        "Payment_type",
        "Time_Limitation",
        "Job_Cost",
        "Start_rate",
        "End_rate",
        "Job_URL",
        "EX_level_demand",
        "Applicants_Num",
        "Job Title",
        "Description",
        "Spent($)",
        "Client_Country",
        "Rating",
        "Feedback_Num",
    ]
    df = drop_columns(df, columns_to_drop)
    df["id"] = np.arange(len(df))

    # Create text for embeddings (Title -> Skills -> Description so Skills are never truncated)
    df["text_for_embeddings"] = (
        "Title: " + df["title"].fillna("")
        + ". Skills: " + df["skills"].str.join(", ")
        + ". Description: " + df["description"].fillna("")
    )

    df = df.loc[(df["is_hourly"] == 1) & df["hour_rate"].notna()].reset_index(drop=True)
    df = drop_columns(df, ["is_hourly", "job_cost"])


    return df


def preprocess_profiles(junior_df, mid_df, senior_df, cols_to_drop, stop_words):

    df_merged = pd.concat([junior_df, mid_df, senior_df], axis=0, ignore_index=True, sort=False)

    df_merged["skills"] = df_merged["skills"].apply(
        lambda skills: [
            skill.lower()
            for skill in (json.loads(skills) if isinstance(skills, str) else skills)
        ]
    )

    df_merged = drop_columns(df_merged, cols_to_drop)

    df_merged["raw_title"] = df_merged["title"]
    df_merged["raw_overview"] = df_merged["overview"]

    df_merged["id"] = np.arange(len(df_merged))

    # Text Cleaning
    stop_words = frozenset(stop_words)
    df_merged["title"] = df_merged["title"].apply(clean_raw_text, args=(stop_words,))
    df_merged["overview"] = df_merged["overview"].apply(clean_raw_text, args=(stop_words,))

    # Create text for embeddings (Title -> Skills -> Overview so Skills are never truncated)
    df_merged["text_for_embeddings"] = (
        "Title: " + df_merged["title"].fillna("")
        + ". Skills: " + df_merged["skills"].str.join(", ")
        + ". Overview: " + df_merged["overview"].fillna("")
    )



    return df_merged


def preprocess_categories(categories, stop_words):
    df_categories = pd.DataFrame(categories.items(), columns=["name", "description"])

    stop_words = frozenset(stop_words)
    df_categories["name"] = df_categories["name"].astype(str).str.strip()
    clean_names = df_categories["name"].apply(clean_raw_text)
    df_categories["description"] = df_categories["description"].apply(clean_raw_text, args=(stop_words,))
    df_categories["text_for_embeddings"] = (
        "Name: " + clean_names.fillna("")
        + ". Description: " + df_categories["description"].fillna("")
    )
    return df_categories
