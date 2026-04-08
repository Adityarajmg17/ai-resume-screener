"""
Candidate Ranker Module
=======================
Scores and ranks candidates based on multiple features:
- TF-IDF cosine similarity (text relevance)
- Skill match score (weighted required/preferred)
- Experience score
- Composite weighted score
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class CandidateRanker:
    """Scores and ranks candidates against a job description."""

    def __init__(
        self,
        weight_tfidf: float = 0.30,
        weight_skill: float = 0.50,
        weight_experience: float = 0.20,
        required_skill_weight: float = 0.75,
        preferred_skill_weight: float = 0.25,
    ):
        """
        Configure scoring weights.

        Args:
            weight_tfidf: Weight for text similarity score (0-1)
            weight_skill: Weight for skill match score (0-1)
            weight_experience: Weight for experience score (0-1)
            required_skill_weight: Within skill score, weight for required skills
            preferred_skill_weight: Within skill score, weight for preferred skills
        """
        total = weight_tfidf + weight_skill + weight_experience
        self.weight_tfidf = weight_tfidf / total
        self.weight_skill = weight_skill / total
        self.weight_experience = weight_experience / total
        self.required_skill_weight = required_skill_weight
        self.preferred_skill_weight = preferred_skill_weight

    def compute_tfidf_similarity(
        self, resume_texts: list, job_description: str
    ) -> list:
        """
        Compute TF-IDF cosine similarity between each resume and the job description.

        Args:
            resume_texts: list of cleaned resume text strings
            job_description: the job description text

        Returns:
            list of similarity scores (0.0 to 1.0)
        """
        corpus = [job_description] + resume_texts
        vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform(corpus)

        # Similarity of each resume (index 1+) against job description (index 0)
        similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
        return [round(float(s), 4) for s in similarities]

    def compute_skill_score(self, skill_match: dict) -> float:
        """
        Compute weighted skill match score.

        Args:
            skill_match: output from SkillExtractor.match_skills()

        Returns:
            Score from 0.0 to 1.0
        """
        req_ratio = skill_match.get("required_match_ratio", 0)
        pref_ratio = skill_match.get("preferred_match_ratio", 0)

        score = (
            self.required_skill_weight * req_ratio
            + self.preferred_skill_weight * pref_ratio
        )
        return round(score, 4)

    def compute_experience_score(
        self, years: float, min_years: float = 0, ideal_years: float = 5
    ) -> float:
        """
        Score experience on a 0-1 scale.

        Args:
            years: candidate's years of experience
            min_years: minimum required years
            ideal_years: ideal years (score plateaus here)

        Returns:
            Score from 0.0 to 1.0
        """
        if ideal_years <= min_years:
            return 1.0 if years >= min_years else 0.0

        if years < min_years:
            return round(years / max(min_years, 1), 4)

        score = min(1.0, (years - min_years) / (ideal_years - min_years))
        return round(score, 4)

    def rank_candidates(
        self,
        candidates: list,
        job_description: str,
        min_experience: float = 0,
        ideal_experience: float = 5,
    ) -> pd.DataFrame:
        """
        Score and rank all candidates.

        Args:
            candidates: list of dicts, each with keys:
                - name: candidate name
                - clean_text: cleaned resume text
                - skills: flat list of extracted skills
                - skill_match: output of SkillExtractor.match_skills()
                - years_of_experience: float
            job_description: the raw job description text
            min_experience: minimum years required
            ideal_experience: ideal years of experience

        Returns:
            DataFrame sorted by composite_score (descending) with columns:
                rank, name, composite_score, tfidf_score, skill_score,
                experience_score, years_of_experience, matched_required,
                matched_preferred, missing_required
        """
        resume_texts = [c["clean_text"] for c in candidates]
        tfidf_scores = self.compute_tfidf_similarity(resume_texts, job_description)

        rows = []
        for i, candidate in enumerate(candidates):
            tfidf = tfidf_scores[i]
            skill = self.compute_skill_score(candidate["skill_match"])
            experience = self.compute_experience_score(
                candidate.get("years_of_experience", 0),
                min_experience,
                ideal_experience,
            )

            composite = round(
                self.weight_tfidf * tfidf
                + self.weight_skill * skill
                + self.weight_experience * experience,
                4,
            )

            rows.append({
                "name": candidate.get("name", f"Candidate {i+1}"),
                "composite_score": composite,
                "tfidf_score": tfidf,
                "skill_score": skill,
                "experience_score": experience,
                "years_of_experience": candidate.get("years_of_experience", 0),
                "matched_required": ", ".join(
                    candidate["skill_match"].get("matched_required", [])
                ),
                "matched_preferred": ", ".join(
                    candidate["skill_match"].get("matched_preferred", [])
                ),
                "missing_required": ", ".join(
                    candidate["skill_match"].get("missing_required", [])
                ),
            })

        df = pd.DataFrame(rows)
        df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
        df.index += 1
        df.index.name = "rank"
        return df


    def get_score_summary(self, df: pd.DataFrame) -> str:
        """Generate a human-readable ranking summary."""
        lines = ["=" * 60, "  CANDIDATE RANKING RESULTS", "=" * 60, ""]

        for _, row in df.iterrows():
            score_pct = row["composite_score"] * 100
            bar_len = int(score_pct / 4)
            bar = "█" * bar_len + "░" * (25 - bar_len)

            lines.append(f"  {row['name']}")
            lines.append(f"  Score: {score_pct:.1f}%  [{bar}]")
            lines.append(
                f"  Text Match: {row['tfidf_score']*100:.0f}% | "
                f"Skills: {row['skill_score']*100:.0f}% | "
                f"Experience: {row['experience_score']*100:.0f}%"
            )
            if row["missing_required"]:
                lines.append(f"  ⚠ Missing: {row['missing_required']}")
            lines.append("-" * 60)

        return "\n".join(lines)
