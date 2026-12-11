import numpy as np
import pandas as pd

from modules.mcda import (
    LEVEL_TO_NUM,
    skill_coverage,
    skill_jaccard,
    rate_score,
    rate_over_log,
    experience_score,
    competition_score,
    rating_score,
    spend_score,
)

# class ExLoader:
#     def __init__(self, data):
#         self.data = [
#             {
#                 "profile": profile_example,
#                 "job_1": job_example_1,
#                 "job_2": job_example_2
#             } for data.profiles_data, job_example_1, job_example_2 in zip(, strict=True)
#         ]
#
#     def __iter__(self):
#         yield from self.data
#
#     def __len__(self):
#         return len(self.data)


class Data:
    def __init__(self, profiles, jobs, candidates, avg_rating, spent_95):
        self.profiles_data = {p["id"]: p for p in profiles}
        self.jobs_data = {j["id"]: j for j in jobs}
        self.criteria = []
        self.pairs = []

        for candidate in candidates:
            profile = self.profiles_data[candidate["profile_id"]]
            job = self.jobs_data[candidate["job_id"]]

            r_score = rate_score(
                job_rate=job["hour_rate"],
                expected_rate=profile["rate"],
            )
            r_over = rate_over_log(
                job_rate=job["hour_rate"],
                expected_rate=profile["rate"],
            )
            comp = competition_score(
                applicants_num_ass=job["applicants_num"]
            )
            job_lvl = LEVEL_TO_NUM.get(job.get("level"))
            prof_lvl = LEVEL_TO_NUM.get(profile.get("level"))
            is_junior = 1.0 if profile.get("level") == "junior" else 0.0
            is_senior = 1.0 if profile.get("level") == "senior" else 0.0

            self.criteria.append({
                **candidate,
                "coverage": skill_coverage(
                    job_skills=job["skills"],
                    freelancer_skills=profile["skills"],
                ),
                "skill_jaccard": skill_jaccard(
                    job_skills=job["skills"],
                    freelancer_skills=profile["skills"],
                ),
                "rate_score": r_score,
                "rate_over_log": r_over,
                "experience_score": experience_score(
                    job_experience=job["level"],
                    freelancer_experience=profile["level"],
                ),
                "competition_score": comp,
                "rating_score": rating_score(
                    job_rating=job["rating"],
                    feedback_num=job["feedback_num"],
                    avg_rating=avg_rating
                ),
                "spend_score": spend_score(
                    spent_historical=job["spent"],
                    spent_historical_95=spent_95
                ),
                "has_rating": int(pd.notna(job["rating"])),
                "has_exp": int(pd.notna(job["level"])),
                "has_spent": int(pd.notna(job["spent"])),
                "same_category": int(
                    pd.notna(job.get("category"))
                    and job.get("category") == profile.get("category")
                ),
                "same_country": int(
                    pd.notna(job.get("country"))
                    and job.get("country") == profile.get("country")
                ),
                "feedback_log": float(np.log1p(job["feedback_num"]))
                if pd.notna(job.get("feedback_num"))
                else 0.0,
                "desc_len_log": float(np.log1p(len(str(job["raw_description"]))))
                if pd.notna(job.get("raw_description"))
                else 0.0,
                "job_skills_count": float(len(job["skills"])),
                "job_level_num": job_lvl,
                "over_level": max(job_lvl - prof_lvl, 0.0)
                if job_lvl is not None and prof_lvl is not None
                else None,
                "under_level": max(prof_lvl - job_lvl, 0.0)
                if job_lvl is not None and prof_lvl is not None
                else None,
                "profile_level_num": prof_lvl,
                "profile_rate_log": float(np.log1p(profile["rate"]))
                if pd.notna(profile.get("rate"))
                else None,
                "profile_earnings_log": float(np.log1p(profile["total_earnings"]))
                if pd.notna(profile.get("total_earnings"))
                else None,
                "profile_hours_log": float(np.log1p(profile["hours"]))
                if pd.notna(profile.get("hours"))
                else None,
                "profile_jobs_log": float(np.log1p(profile["jobs_total"]))
                if pd.notna(profile.get("jobs_total"))
                else None,
                "profile_portfolio_log": float(np.log1p(profile["portfolio_count"]))
                if pd.notna(profile.get("portfolio_count"))
                else None,
                "has_profile_earnings": int(pd.notna(profile.get("total_earnings"))),
                "has_profile_jobs": int(pd.notna(profile.get("jobs_total"))),
                "has_profile_portfolio": int(pd.notna(profile.get("portfolio_count"))),
                "is_junior_x_comp": is_junior * comp if comp is not None else None,
                "is_junior_x_rate_over": is_junior * r_over if r_over is not None else None,
                "is_senior_x_rate": is_senior * r_score if r_score is not None else None,
            })

    def set_pairs(self, pairs):
        self.pairs = pairs
        return
