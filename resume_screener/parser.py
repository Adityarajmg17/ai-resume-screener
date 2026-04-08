"""
Resume Parser Module
====================
Handles text cleaning, normalization, and structured extraction from raw resume text.
Uses NLTK for NLP processing and regex for contact info & section extraction.
"""

import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
for resource in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'maxent_ne_chunker', 'maxent_ne_chunker_tab', 'words']:
    try:
        nltk.data.find(f'tokenizers/{resource}' if 'punkt' in resource else f'{resource}')
    except LookupError:
        nltk.download(resource, quiet=True)

_stop_words = set(stopwords.words('english'))
_lemmatizer = WordNetLemmatizer()


class ResumeParser:
    """Parses raw resume text into a structured dictionary."""

    # Common section headers found in resumes
    SECTION_HEADERS = {
        "education": [
            "education", "academic", "qualification", "qualifications",
            "degree", "university", "college", "school"
        ],
        "experience": [
            "experience", "work experience", "employment", "professional experience",
            "work history", "career", "positions held", "job history"
        ],
        "skills": [
            "skills", "technical skills", "core competencies", "technologies",
            "tools", "proficiencies", "expertise", "competencies", "tech stack"
        ],
        "projects": [
            "projects", "personal projects", "key projects", "academic projects"
        ],
        "certifications": [
            "certifications", "certificates", "professional certifications",
            "licenses", "accreditations"
        ],
        "summary": [
            "summary", "objective", "profile", "about me", "professional summary",
            "career objective", "personal statement"
        ],
    }

    def __init__(self):
        self.stop_words = _stop_words
        self.lemmatizer = _lemmatizer

    def clean_text(self, text: str) -> str:
        """Clean and normalize raw resume text."""
        # Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", text)
        # Remove URLs
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        # Normalize unicode characters
        text = text.encode("ascii", "ignore").decode("ascii")
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def extract_email(self, text: str) -> str:
        """Extract email address from text."""
        match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
        return match.group(0) if match else ""

    def extract_phone(self, text: str) -> str:
        """Extract phone number from text."""
        match = re.search(
            r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", text
        )
        return match.group(0) if match else ""

    def extract_name(self, text: str) -> str:
        """Extract candidate name (first non-empty line heuristic + NLTK NER)."""
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        
        # Try NLTK NER on first few lines
        try:
            for line in lines[:3]:
                tokens = word_tokenize(line)
                tagged = nltk.pos_tag(tokens)
                chunks = nltk.ne_chunk(tagged)
                for chunk in chunks:
                    if hasattr(chunk, 'label') and chunk.label() == 'PERSON':
                        name = " ".join(c[0] for c in chunk)
                        if len(name) > 2:
                            return name
        except Exception:
            pass

        # Fallback: first non-empty line is often the name
        if lines:
            first_line = lines[0]
            # Only return if it looks like a name (short, no special chars)
            if len(first_line.split()) <= 4 and not re.search(r"[@#$%^&*(){}|]", first_line):
                return first_line
        return "Unknown"

    def extract_years_of_experience(self, text: str) -> float:
        """Estimate years of experience from resume text."""
        # Look for explicit mentions like "5 years of experience"
        patterns = [
            r"(\d+)\+?\s*(?:years?|yrs?)[\s\w]*(?:experience|exp)",
            r"(?:experience|exp)[\s\w]*(\d+)\+?\s*(?:years?|yrs?)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text.lower())
            if match:
                return float(match.group(1))

        # Count year ranges in experience sections (e.g., "2018 - 2021")
        year_ranges = re.findall(r"(20\d{2})\s*[-\u2013\u2014to]+\s*(20\d{2}|present|current)", text.lower())
        total_years = 0.0
        for start, end in year_ranges:
            start_year = int(start)
            end_year = 2026 if end in ("present", "current") else int(end)
            total_years += max(0, end_year - start_year)

        return total_years

    def extract_sections(self, text: str) -> dict:
        """Extract resume sections based on common headers."""
        sections = {}
        text_lower = text.lower()

        # Build a list of (position, section_name) tuples
        found_headers = []
        for section_name, keywords in self.SECTION_HEADERS.items():
            for keyword in keywords:
                # Look for header-like patterns
                pattern = rf"(?:^|\n)\s*{re.escape(keyword)}\s*[:\-\u2014|]?\s*(?:\n|$)"
                for match in re.finditer(pattern, text_lower):
                    found_headers.append((match.start(), match.end(), section_name))
                    break  # Take first occurrence per section

        # Sort by position
        found_headers.sort(key=lambda x: x[0])

        # Extract text between headers
        for i, (start, content_start, section_name) in enumerate(found_headers):
            if i + 1 < len(found_headers):
                end = found_headers[i + 1][0]
            else:
                end = len(text)
            section_text = text[content_start:end].strip()
            sections[section_name] = section_text

        return sections

    def tokenize(self, text: str) -> list:
        """Tokenize text using NLTK, removing stopwords and punctuation."""
        try:
            tokens = word_tokenize(text.lower())
        except Exception:
            tokens = text.lower().split()

        processed = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words
            and token.isalnum()
            and len(token) > 1
        ]
        return processed

    def parse(self, resume_text: str) -> dict:
        """
        Parse a raw resume into a structured dictionary.

        Returns:
            dict with keys: name, email, phone, education, experience,
                           skills_section, clean_text, tokens, years_of_experience, sections
        """
        clean = self.clean_text(resume_text)
        sections = self.extract_sections(resume_text)
        tokens = self.tokenize(clean)

        return {
            "name": self.extract_name(resume_text),
            "email": self.extract_email(resume_text),
            "phone": self.extract_phone(resume_text),
            "years_of_experience": self.extract_years_of_experience(resume_text),
            "education": sections.get("education", ""),
            "experience": sections.get("experience", ""),
            "skills_section": sections.get("skills", ""),
            "summary": sections.get("summary", ""),
            "projects": sections.get("projects", ""),
            "certifications": sections.get("certifications", ""),
            "sections": sections,
            "clean_text": clean,
            "tokens": tokens,
        }
