"""
Resume Screening Web Application
=================================
Flask app that wraps the resume_screener package.
Upload resumes (PDF/DOCX/TXT), enter a job description,
and get ranked candidates with skill-gap analysis.
"""

import os
import json
import tempfile
import traceback

from flask import Flask, render_template, request, jsonify

# Resume screener modules
from resume_screener import ResumeParser, SkillExtractor, CandidateRanker, SkillGapAnalyzer

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max upload


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_text_from_file(file_storage) -> str:
    """Extract plain text from an uploaded file (PDF, DOCX, or TXT)."""
    filename = file_storage.filename.lower()

    if filename.endswith(".pdf"):
        import pdfplumber
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            file_storage.save(tmp.name)
            tmp_path = tmp.name
        try:
            text_parts = []
            with pdfplumber.open(tmp_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            return "\n".join(text_parts)
        finally:
            os.unlink(tmp_path)

    elif filename.endswith(".docx"):
        from docx import Document
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
            file_storage.save(tmp.name)
            tmp_path = tmp.name
        try:
            doc = Document(tmp_path)
            return "\n".join(p.text for p in doc.paragraphs)
        finally:
            os.unlink(tmp_path)

    elif filename.endswith(".txt"):
        return file_storage.read().decode("utf-8", errors="ignore")

    else:
        raise ValueError(f"Unsupported file type: {filename}")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the single-page frontend."""
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    Accept resume files + job description, run the full screening pipeline,
    and return JSON results.
    """
    try:
        # --- Collect inputs ---------------------------------------------------
        files = request.files.getlist("files")
        job_description = request.form.get("job_description", "").strip()
        min_experience = float(request.form.get("min_experience", 0))
        ideal_experience = float(request.form.get("ideal_experience", 5))

        if not files or all(f.filename == "" for f in files):
            return jsonify({"error": "No resume files uploaded."}), 400
        if not job_description:
            return jsonify({"error": "Job description is required."}), 400

        # --- Extract text from each file --------------------------------------
        resume_texts = []
        filenames = []
        for f in files:
            if f.filename == "":
                continue
            try:
                text = extract_text_from_file(f)
                if text.strip():
                    resume_texts.append(text)
                    filenames.append(f.filename)
            except ValueError as ve:
                return jsonify({"error": str(ve)}), 400

        if not resume_texts:
            return jsonify({"error": "Could not extract text from any uploaded file."}), 400

        # --- 1. Parse --------------------------------------------------------
        parser = ResumeParser()
        parsed_resumes = []
        for i, text in enumerate(resume_texts):
            parsed = parser.parse(text)
            parsed["filename"] = filenames[i]
            parsed_resumes.append(parsed)

        # --- 2. Skills -------------------------------------------------------
        extractor = SkillExtractor()
        job_requirements = extractor.parse_job_requirements(job_description)

        for parsed in parsed_resumes:
            skills = extractor.extract_skills_flat(parsed["clean_text"])
            match = extractor.match_skills(skills, job_requirements)
            parsed["skills"] = skills
            parsed["skill_match"] = match

        # --- 3. Rank ---------------------------------------------------------
        ranker = CandidateRanker()
        candidates = [
            {
                "name": p["name"],
                "clean_text": p["clean_text"],
                "skills": p["skills"],
                "skill_match": p["skill_match"],
                "years_of_experience": p["years_of_experience"],
            }
            for p in parsed_resumes
        ]
        df = ranker.rank_candidates(
            candidates, job_description,
            min_experience=min_experience,
            ideal_experience=ideal_experience,
        )

        # --- 4. Skill-gap analysis -------------------------------------------
        gap_analyzer = SkillGapAnalyzer(extractor)

        # Build per-candidate results list
        results = []
        for rank_idx, (_, row) in enumerate(df.iterrows()):
            # Find the matching parsed resume
            name = row["name"]
            parsed = next(
                (p for p in parsed_resumes if p["name"] == name),
                parsed_resumes[rank_idx] if rank_idx < len(parsed_resumes) else None,
            )
            if parsed is None:
                continue

            gap = gap_analyzer.analyze_gaps(parsed["skill_match"])

            results.append({
                "rank": rank_idx + 1,
                "name": name,
                "filename": parsed.get("filename", ""),
                "email": parsed.get("email", ""),
                "phone": parsed.get("phone", ""),
                "years_of_experience": float(row["years_of_experience"]),
                "composite_score": round(float(row["composite_score"]) * 100, 1),
                "tfidf_score": round(float(row["tfidf_score"]) * 100, 1),
                "skill_score": round(float(row["skill_score"]) * 100, 1),
                "experience_score": round(float(row["experience_score"]) * 100, 1),
                "matched_required": parsed["skill_match"].get("matched_required", []),
                "matched_preferred": parsed["skill_match"].get("matched_preferred", []),
                "missing_required": parsed["skill_match"].get("missing_required", []),
                "missing_preferred": parsed["skill_match"].get("missing_preferred", []),
                "extra_skills": parsed["skill_match"].get("extra_skills", []),
                "gap_severity": gap["gap_summary"]["severity"],
                "fit_percentage": gap["gap_summary"]["fit_percentage"],
                "critical_gaps": gap["critical_gaps"],
                "nice_to_have_gaps": gap["nice_to_have_gaps"],
                "strengths": gap["strengths"],
            })

        return jsonify({
            "success": True,
            "job_requirements": {
                "required": job_requirements["required"],
                "preferred": job_requirements["preferred"],
            },
            "candidates": results,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Server error: {str(e)}"}), 500


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)
