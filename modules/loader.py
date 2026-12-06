import numpy as np

from modules.mcda import skill_coverage, rate_score, experience_score, competition_score, rating_score, spend_score

class ExLoader:
    def __init__(self, profile_examples, job_examples_1, job_examples_2):
        self.data = [
            {
                "profile": profile_example,
                "job_1": job_example_1,
                "job_2": job_example_2
            } for profile_example, job_example_1, job_example_2 in zip(profile_examples, job_examples_1, job_examples_2, strict=True)
        ]

    def __iter__(self):
        yield from self.data

    def __len__(self):
        return len(self.data)


class Data:
    def __init__(self, profiles, jobs, candidates, avg_rating, spent_95):
        self.profiles_data = {p["id"]: p for p in profiles}
        self.jobs_data = {j["id"]: j for j in jobs}
        self.criteria = []
        self.pairs = []

        for candidate in candidates:
            profile = self.profiles_data[candidate["profile_id"]]
            job = self.jobs_data[candidate["job_id"]]

            self.criteria.append({
                **candidate,
                "coverage": skill_coverage(
                    job_skills=job["skills"],
                    freelancer_skills=profile["skills"],
                ),
                "rate_score": rate_score(
                    job_rate=job["hour_rate"],
                    expected_rate=profile["rate"],
                ),
                "experience_score": experience_score(
                    job_experience=job["level"],
                    freelancer_experience=profile["level"],
                ),
                "competition_score": competition_score(
                    applicants_num_ass=job["applicants_num"]
                ),
                "rating_score": rating_score(
                    job_rating=job["rating"],
                    feedback_num=job["feedback_num"],
                    avg_rating=avg_rating
                ),
                "spend_score": spend_score(
                    spent_historical=job["spent"],
                    spent_historical_95=spent_95
                )
            })

    def set_pairs(self, pairs):
        self.pairs = pairs
        return
