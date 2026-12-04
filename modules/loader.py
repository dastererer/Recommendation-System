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


class Profiles:
    def __init__(self, profiles):
        self.data = [ {
            "country": profile["country"],
            "overview": profile["overview"],
            "portfolio_count": profile["portfolio_count"],
            "rate": profile["rate"],
            "title": profile["title"],
            "total_earnings": profile["total_earnings"],
            "skills": profile["skills"],
            "level": profile["level"]
        } for profile in profiles ]

    def __iter__(self):
        yield from self.data

    def __len__(self):
        return len(self.data)

class Jobs:
    def __init__(self, profiles):
        self.data = [{
            "title": profile["title"],
            "level": profile["level"],
            "description": profile["description"],
            "applicants": profile["applicants"],
            "spent": profile["spent"],
            "country": profile["country"],
            "rating": profile["rate"],
            "feedback_num": profile["feedback_num"],
            "skills": profile["skills"],
            "hour_rate": profile["hour_rate"],

        } for profile in profiles]

    def __iter__(self):
        yield from self.data

    def __len__(self):
        return len(self.data)