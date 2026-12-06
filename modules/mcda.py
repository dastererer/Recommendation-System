import random

import pandas as pd
import numpy as np
from pip._internal.models import candidate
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

def skill_coverage(job_skills: np.ndarray, freelancer_skills: np.ndarray):
    if len(job_skills) == 0 or len(freelancer_skills) == 0:
        return None
    intersection = np.intersect1d(job_skills, freelancer_skills)
    return len(intersection) / len(job_skills)


def rate_score(job_rate: float | None, expected_rate: float | None) -> float | None:
    if job_rate is None or expected_rate is None:
        return None
    if not (job_rate >= 0 and expected_rate > 0):
        return None

    return min(job_rate / expected_rate, 1.0)

def competition_score(applicants_num_ass: int):
    return 1 - applicants_num_ass / 5

def rating_score(job_rating: float, feedback_num: int, avg_rating: float=4.828):
    return ((feedback_num * job_rating) + (10 * avg_rating)) / (5 * (feedback_num + 10))

def spend_score(spent_historical: float, spent_historical_95: float):
    return min((np.log(1 + spent_historical))/(np.log(1 + spent_historical_95)), 1)

def experience_score(job_experience: str, freelancer_experience: str):
    return EXPERIENCE_COMPATIBILITY.get(freelancer_experience, {}).get(job_experience)



