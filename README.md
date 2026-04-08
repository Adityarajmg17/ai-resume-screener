# 📄 AI Resume Screening System

An intelligent resume screening web application that automates candidate evaluation using NLP and machine learning techniques. Upload resumes, provide a job description, and get ranked candidates with detailed skill-gap analysis.

## ✨ Features

- **Resume Parsing** — Extracts name, email, phone, experience, and education from PDF, DOCX, and TXT resumes
- **Skill Extraction** — Identifies technical and soft skills using NLP-based matching
- **Candidate Ranking** — Scores and ranks candidates using TF-IDF similarity, skill matching, and experience weighting
- **Skill Gap Analysis** — Highlights missing required/preferred skills and assigns a gap severity rating
- **Web Interface** — Beautiful, responsive single-page UI built with Flask

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python, Flask |
| NLP | NLTK, scikit-learn (TF-IDF) |
| Data | Pandas |
| File Parsing | pdfplumber, python-docx |
| Frontend | HTML, CSS, JavaScript |

## 🚀 Getting Started

### Prerequisites

- Python 3.9+

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/ai-resume-screener.git
   cd ai-resume-screener
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data** (first run only)
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   nltk.download('wordnet')
   ```

5. **Run the app**
   ```bash
   python app.py
   ```

6. Open your browser at **http://localhost:5000**

## 📁 Project Structure

```
├── app.py                    # Flask web application
├── requirements.txt          # Python dependencies
├── resume_screener/          # Core screening package
│   ├── __init__.py           # Package exports
│   ├── parser.py             # Resume text parsing & info extraction
│   ├── skill_extractor.py    # Skill identification & matching
│   ├── ranker.py             # Candidate scoring & ranking
│   └── skill_gap.py          # Gap analysis & recommendations
├── templates/
│   └── index.html            # Single-page frontend
└── data/
    ├── sample_resumes.json   # Sample resume data
    └── resume_*.txt          # Sample resume text files
```

## 📝 Usage

1. Enter a **job description** with required and preferred qualifications
2. Upload one or more **resume files** (PDF, DOCX, or TXT)
3. Set **experience requirements** (minimum and ideal years)
4. Click **Analyze** to get ranked results with:
   - Composite scores (skill match + text similarity + experience)
   - Matched and missing skills breakdown
   - Skill gap severity and recommendations

## 📜 License

This project is open source and available under the [MIT License](LICENSE).
