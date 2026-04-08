"""
Skill Extractor Module
======================
Extracts skills from resume text and matches them against job description requirements.
Uses a predefined skill taxonomy and phrase matching.
"""

import re
from collections import defaultdict


class SkillExtractor:
    """Extracts and matches skills between resumes and job descriptions."""

    # Comprehensive skill taxonomy organized by category
    SKILL_TAXONOMY = {
        "programming_languages": [
            "python", "java", "javascript", "typescript", "c++", "c#", "c",
            "ruby", "go", "golang", "rust", "swift", "kotlin", "scala",
            "php", "perl", "r", "matlab", "dart", "lua", "haskell",
            "objective-c", "shell", "bash", "powershell", "sql", "html", "css",
        ],
        "web_frameworks": [
            "django", "flask", "fastapi", "spring", "spring boot", "express",
            "express.js", "node.js", "nodejs", "react", "react.js", "reactjs",
            "angular", "vue", "vue.js", "vuejs", "next.js", "nextjs",
            "nuxt.js", "svelte", "gatsby", "ruby on rails", "rails",
            "laravel", "asp.net", ".net", "dotnet", "streamlit", "gradio",
        ],
        "databases": [
            "mysql", "postgresql", "postgres", "mongodb", "redis", "sqlite",
            "oracle", "sql server", "cassandra", "dynamodb", "elasticsearch",
            "mariadb", "neo4j", "couchdb", "firebase", "supabase",
        ],
        "cloud_devops": [
            "aws", "amazon web services", "azure", "google cloud", "gcp",
            "docker", "kubernetes", "k8s", "terraform", "ansible", "jenkins",
            "ci/cd", "github actions", "gitlab ci", "circleci", "heroku",
            "netlify", "vercel", "nginx", "apache", "linux", "unix",
        ],
        "data_science_ml": [
            "machine learning", "deep learning", "neural networks",
            "natural language processing", "nlp", "computer vision",
            "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn",
            "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
            "jupyter", "data analysis", "data visualization", "statistics",
            "regression", "classification", "clustering", "reinforcement learning",
            "transformers", "bert", "gpt", "llm", "large language models",
            "opencv", "spacy", "nltk", "xgboost", "lightgbm", "catboost",
        ],
        "tools_platforms": [
            "git", "github", "gitlab", "bitbucket", "jira", "confluence",
            "slack", "trello", "notion", "figma", "postman", "swagger",
            "vs code", "intellij", "pycharm", "eclipse", "vim",
            "webpack", "vite", "babel", "eslint", "prettier",
        ],
        "methodologies": [
            "agile", "scrum", "kanban", "waterfall", "devops", "tdd",
            "test driven development", "bdd", "pair programming",
            "code review", "microservices", "rest", "restful", "graphql",
            "api design", "system design", "design patterns", "solid",
            "object oriented programming", "oop", "functional programming",
        ],
        "soft_skills": [
            "leadership", "communication", "teamwork", "problem solving",
            "critical thinking", "time management", "project management",
            "collaboration", "mentoring", "presentation", "negotiation",
            "adaptability", "creativity", "analytical", "detail oriented",
            "self motivated", "multitasking",
        ],
    }

    def __init__(self, custom_skills: dict = None):
        """
        Initialize with optional custom skills to add to the taxonomy.

        Args:
            custom_skills: dict mapping category -> list of skill strings
        """
        self.taxonomy = {k: list(v) for k, v in self.SKILL_TAXONOMY.items()}
        if custom_skills:
            for category, skills in custom_skills.items():
                if category in self.taxonomy:
                    self.taxonomy[category].extend(skills)
                else:
                    self.taxonomy[category] = skills

        # Build a flat lookup: skill -> category
        self.skill_to_category = {}
        for category, skills in self.taxonomy.items():
            for skill in skills:
                self.skill_to_category[skill.lower()] = category

        # Sort skills by length (descending) to match longer phrases first
        self.all_skills = sorted(
            self.skill_to_category.keys(), key=len, reverse=True
        )

    def extract_skills(self, text: str) -> dict:
        """
        Extract skills found in the given text.

        Returns:
            dict mapping category -> list of matched skills
        """
        text_lower = text.lower()
        found = defaultdict(set)
        matched_positions = set()

        for skill in self.all_skills:
            # Use word boundary matching for short skills to avoid false positives
            if len(skill) <= 2:
                pattern = rf"\b{re.escape(skill)}\b"
            else:
                pattern = rf"(?<![a-zA-Z]){re.escape(skill)}(?![a-zA-Z])"

            for match in re.finditer(pattern, text_lower):
                # Check if this position was already matched by a longer skill
                pos_range = set(range(match.start(), match.end()))
                if not pos_range & matched_positions:
                    category = self.skill_to_category[skill]
                    found[category].add(skill)
                    matched_positions.update(pos_range)

        # Convert sets to sorted lists
        return {cat: sorted(skills) for cat, skills in found.items()}

    def extract_skills_flat(self, text: str) -> list:
        """Extract skills as a flat sorted list."""
        categorized = self.extract_skills(text)
        all_skills = []
        for skills in categorized.values():
            all_skills.extend(skills)
        return sorted(set(all_skills))

    def parse_job_requirements(self, job_description: str) -> dict:
        """
        Parse a job description to extract required and preferred skills.

        Looks for 'required'/'must have' and 'preferred'/'nice to have' sections.
        If no such sections found, all extracted skills are treated as required.

        Returns:
            dict with 'required' and 'preferred' skill lists
        """
        jd_lower = job_description.lower()

        # Try to find required/preferred sections
        required_section = ""
        preferred_section = ""

        # Check for explicit sections
        req_patterns = [
            r"(?:required|must have|requirements|minimum qualifications?)[\s:]*\n(.*?)(?=\n\s*(?:preferred|nice to have|bonus|desired|$))",
        ]
        pref_patterns = [
            r"(?:preferred|nice to have|bonus|desired|plus|additional)[\s:]*\n(.*?)(?=\n\s*(?:responsibilities|about|$)|\Z)",
        ]

        for pattern in req_patterns:
            match = re.search(pattern, jd_lower, re.DOTALL)
            if match:
                required_section = match.group(1)
                break

        for pattern in pref_patterns:
            match = re.search(pattern, jd_lower, re.DOTALL)
            if match:
                preferred_section = match.group(1)
                break

        if required_section:
            required = self.extract_skills_flat(required_section)
            preferred = self.extract_skills_flat(preferred_section) if preferred_section else []
        else:
            # No explicit sections — all skills are required
            required = self.extract_skills_flat(job_description)
            preferred = []

        return {
            "required": required,
            "preferred": preferred,
            "all": sorted(set(required + preferred)),
        }

    def match_skills(self, resume_skills: list, job_requirements: dict) -> dict:
        """
        Match candidate skills against job requirements.

        Args:
            resume_skills: flat list of skills extracted from resume
            job_requirements: dict with 'required' and 'preferred' keys

        Returns:
            dict with matched, missing, extra skills and match ratios
        """
        resume_set = set(s.lower() for s in resume_skills)
        required_set = set(s.lower() for s in job_requirements.get("required", []))
        preferred_set = set(s.lower() for s in job_requirements.get("preferred", []))
        all_job_skills = required_set | preferred_set

        matched_required = resume_set & required_set
        matched_preferred = resume_set & preferred_set
        missing_required = required_set - resume_set
        missing_preferred = preferred_set - resume_set
        extra_skills = resume_set - all_job_skills

        req_ratio = len(matched_required) / len(required_set) if required_set else 1.0
        pref_ratio = len(matched_preferred) / len(preferred_set) if preferred_set else 1.0
        overall_ratio = (
            len(matched_required | matched_preferred) / len(all_job_skills)
            if all_job_skills else 1.0
        )

        return {
            "matched_required": sorted(matched_required),
            "matched_preferred": sorted(matched_preferred),
            "missing_required": sorted(missing_required),
            "missing_preferred": sorted(missing_preferred),
            "extra_skills": sorted(extra_skills),
            "required_match_ratio": round(req_ratio, 3),
            "preferred_match_ratio": round(pref_ratio, 3),
            "overall_match_ratio": round(overall_ratio, 3),
        }
