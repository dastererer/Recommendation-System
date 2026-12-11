import random

import pandas as pd
import numpy as np
from itertools import combinations


EXPERIENCE_COMPATIBILITY = {
    "junior": {
        "junior": 1.0,
        "mid": 0.4,
        "senior": 0.0,
    },
    "mid": {
        "junior": 0.8,
        "mid": 1.0,
        "senior": 0.4,
    },
    "senior": {
        "junior": 0.55,
        "mid": 0.9,
        "senior": 1.0,
    },
}

LEVEL_TO_NUM = {
    "junior": 0.0,
    "mid": 1.0,
    "senior": 2.0,
}

def skill_coverage(job_skills: np.ndarray, freelancer_skills: np.ndarray):
    if len(job_skills) == 0 or len(freelancer_skills) == 0:
        return None
    intersection = np.intersect1d(job_skills, freelancer_skills)
    return len(intersection) / len(job_skills)


def skill_jaccard(job_skills, freelancer_skills):
    if len(job_skills) == 0 or len(freelancer_skills) == 0:
        return None
    job_set = set(job_skills)
    prof_set = set(freelancer_skills)
    union_len = len(job_set | prof_set)
    return len(job_set & prof_set) / union_len if union_len > 0 else None


def rate_score(job_rate: float | None, expected_rate: float | None) -> float | None:
    if pd.isna(job_rate) or pd.isna(expected_rate):
        return None
    if not (job_rate >= 0 and expected_rate > 0):
        return None

    return min(job_rate / expected_rate, 1.0)


def rate_over_log(job_rate: float | None, expected_rate: float | None) -> float | None:
    if pd.isna(job_rate) or pd.isna(expected_rate):
        return None
    if not (job_rate >= 0 and expected_rate > 0):
        return None

    return float(np.log1p(max(job_rate / expected_rate - 1.0, 0.0)))

def competition_score(applicants_num_ass: int):
    if pd.isna(applicants_num_ass):
        return None
    return 1 - applicants_num_ass / 5

def rating_score(job_rating: float, feedback_num: int, avg_rating: float=4.828):
    if pd.isna(job_rating) or pd.isna(feedback_num):
        return avg_rating / 5
    return ((feedback_num * job_rating) + (10 * avg_rating)) / (5 * (feedback_num + 10))

def spend_score(spent_historical: float, spent_historical_95: float):
    if pd.isna(spent_historical):
        return None
    return min((np.log(1 + spent_historical))/(np.log(1 + spent_historical_95)), 1)

def experience_score(job_experience: str, freelancer_experience: str):
    return EXPERIENCE_COMPATIBILITY.get(freelancer_experience, {}).get(job_experience)



def make_pairs(df_jobs, df_profiles, jobs_index, profile_embedding, metadata):
    from modules.loader import Data

    rng = random.Random(42)
    pairs = []

    semantic_score, job_indices = jobs_index.search(profile_embedding, k=50)

    job_id_by_embedding = metadata.set_index("embedding_id")["id"]
    profile_ids = df_profiles["id"]

    candidates = [
        {
            "profile_id": profile_id,
            "job_id": int(job_id_by_embedding.at[embedding_id]),
            "rank": rank,
            "semantic_score": float(score),
        }
        for profile_id, scores, indices in zip(
            profile_ids, semantic_score, job_indices, strict=True
        )
        for rank, (score, embedding_id) in enumerate(
            zip(scores, indices, strict=True), start=1
        )
        if embedding_id != -1
    ]

    avg_rating = df_jobs.loc[df_jobs["feedback_num"] > 0, "rating"].mean()
    spent_95 = df_jobs["spent"].quantile(0.95)

    data = Data(
        df_profiles.to_dict("records"),
        df_jobs.to_dict("records"),
        candidates,
        avg_rating,
        spent_95
    )


    criteria = pd.DataFrame(data.criteria)

    for profile_id, group in criteria.groupby("profile_id"):
        remaining = []
        jobs = group.sort_values("rank").itertuples(index=False)


        for a, b in combinations(jobs, 2):
            reasons = []
            rank_gap = b.rank - a.rank
            valid_pair = False

            if pd.notna(a.coverage) and pd.notna(b.coverage):
                if rank_gap <= 5 and abs(a.coverage - b.coverage) >= 0.30:
                    valid_pair = True
                    reasons.append("cvg")

                if rank_gap >= 20 and b.coverage - a.coverage >= 0.30:
                    valid_pair = True
                    reasons.append("cvg")

            if pd.notna(a.rate_score) and pd.notna(b.rate_score):
                if rank_gap <= 3 and max(a.rate_score, b.rate_score) == 1 and min(a.rate_score, b.rate_score) <= 0.50:
                    valid_pair = True
                    reasons.append("rate")

            if pd.notna(a.experience_score) and pd.notna(b.experience_score):
                if abs(a.experience_score - b.experience_score) >= 0.5 and rank_gap <= 3:
                    valid_pair = True
                    reasons.append("exp")

            if pd.notna(a.competition_score) and pd.notna(b.competition_score):
                if rank_gap <= 3 and abs(a.competition_score - b.competition_score) >= 0.4 - 0.01:
                    valid_pair = True
                    reasons.append("comp")

            if pd.notna(a.rating_score) and pd.notna(b.rating_score):
                if b.rating_score - a.rating_score >= 0.06 and rank_gap >= 10:
                    valid_pair = True
                    reasons.append("rating")

            if pd.notna(a.spend_score) and pd.notna(b.spend_score):
                if b.spend_score - a.spend_score >= 0.40 and rank_gap >= 10:
                    valid_pair = True
                    reasons.append("spend")

            jobs_pair = [a.job_id, b.job_id]

            pair = {
                "profile_id": profile_id,
                "job_1_id": jobs_pair.pop(rng.randint(0, 1)),
                "job_2_id": jobs_pair[0],
                "reasons": reasons or ["random"]
            }
            if valid_pair:
                pairs.append(pair)
            else:
                remaining.append(pair)

        pairs.extend(rng.sample(remaining, k=min(1, len(remaining))))

    data.set_pairs(pairs)

    return data





