import pandas as pd
import numpy as np
from modules.build_train_index import *
from modules.preprocess_jobs import clean_raw_text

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

exp_level_keywords = {
    "senior": ["senior", "sr", "lead", "principal", "architect", "expert", "head", "director", "staff", "vp"],
    "junior": ["junior", "jr", "entry", "entry-level", "intern", "internship", "trainee", "graduate", "fresher", "associate"],
}


def preprocess_cnamuangtoun(ds, skills, model_name, batch_size, device, categories: pd.DataFrame) -> pd.DataFrame:

    train = ds["train"].to_pandas()
    test = ds["test"].to_pandas()

    train["split"] = "train"
    test["split"] = "test"

    df = pd.concat([train,test], axis=0, ignore_index=True)


    skills_score = []
    skills_jaccard = []
    experience_score = []
    category_match = []

    categories_embedding = create_embedding(
        corpus=categories["text_for_embedding"].tolist(),
        model_name=model_name,
        batch_size=batch_size,
        device=device,
    )
    categories_index, _ = create_index(categories, categories_embedding, index_path=None, csv_path=None)

    resumes_list = ["search_query: " + str(r) for r in df["resume_text"].fillna("")]
    jobs_list = ["search_document: " + str(j) for j in df["job_description_text"].fillna("")]

    resume_embeddings = create_embedding(resumes_list, model_name=model_name, batch_size=batch_size, device=device)
    job_embeddings = create_embedding(jobs_list, model_name=model_name, batch_size=batch_size, device=device)

    _, resume_cat_ids = categories_index.search(resume_embeddings, 1)
    _, job_cat_ids = categories_index.search(job_embeddings, 1)

    semantic_match = np.sum(resume_embeddings * job_embeddings, axis=1)

    df["semantic_match"] = np.clip(semantic_match, 0.0, 1.0)

    for i, (resume, job) in enumerate(zip(df["resume_text"], df["job_description_text"])):

        resume_clean = " " + clean_raw_text(resume) + " "
        job_clean = " " + clean_raw_text(job) + " "

        skills_resume = []
        skills_job = []
        for skill in skills:
            s = " " + clean_raw_text(skill) + " "
            if s in resume_clean:
                skills_resume.append(skill)
            if s in job_clean:
                skills_job.append(skill)

        if resume_cat_ids[i, 0] == job_cat_ids[i, 0]:
            category_match.append(1)
        else:
            category_match.append(0)

        resume_level = None
        expected_level = None

        for level, key_words in exp_level_keywords.items():
            for key_word in key_words:
                if resume_level is None and " " + key_word + " " in resume_clean:
                    resume_level = level
                if expected_level is None and " " + key_word + " "  in job_clean:
                    expected_level = level

        if resume_level is None:
            resume_level = "mid"
        if expected_level is None:
            expected_level = "mid"

        experience_score.append(EXPERIENCE_COMPATIBILITY[resume_level][expected_level])

        inter = len(set(skills_resume).intersection(skills_job))
        union = len(set(skills_resume).union(skills_job))

        skills_score.append(inter / len(set(skills_job))if len(skills_job) > 0 else 0.0)
        skills_jaccard.append(inter / union if union > 0 else 0.0)

    df["skills_score"] = skills_score
    df["skills_jaccard"] = skills_jaccard
    df["experience_score"] = experience_score
    df["category_match"] = category_match

    return df