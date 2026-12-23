import asyncio
import json
import io
import re
import shutil
from datetime import datetime
from pathlib import Path

import pymupdf
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NexaMatch",
    page_icon="📄",
    layout="wide",
)

# ============================================================
# 2. SKILL VOCABULARY AND ALIASES
# ============================================================

# Each canonical skill maps to the spellings/phrases that may
# represent it in a resume or job description.
SKILL_ALIASES = {
    "python": ["python"],
    "java": ["java"],
    "c++": ["c++", "cpp"],
    "c#": ["c#"],
    "sql": ["sql"],
    "html": ["html"],
    "css": ["css"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript"],
    "react": ["react", "react.js"],
    "node.js": ["node.js", "nodejs"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "data science": ["data science"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch", "py torch"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "excel": ["excel", "microsoft excel"],
    "git": ["git"],
    "github": ["github", "git hub"],
    "flask": ["flask"],
    "django": ["django"],
    "streamlit": ["streamlit"],
    "nlp": ["nlp", "natural language processing"],
    "statistics": ["statistics", "statistical analysis"],
    "problem solving": ["problem solving", "problem-solving"],
    "communication": ["communication", "communication skills"],
    "data visualization": ["data visualization", "data visualisation", "visualization tools", "visualisation tools"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "docker": ["docker"],
    "linux": ["linux"],
    "mongodb": ["mongodb", "mongo db"],
    "mysql": ["mysql", "my sql"],
    "postgresql": ["postgresql", "postgres"],
    "rest api": ["rest api", "restful api", "rest apis"],
    "fastapi": ["fastapi"],
    "oop": ["oop", "object-oriented programming", "object oriented programming"],
    "data structures": ["data structures", "data structure"],
    "algorithms": ["algorithms", "algorithm"],
    "linear regression": ["linear regression"],
    "logistic regression": ["logistic regression"],
    "random forest": ["random forest"],
    "gradient boosting": ["gradient boosting"],
    "decision tree": ["decision tree", "decision trees"],
    "support vector machine": ["support vector machine", "svm"],
    "k-means": ["k-means", "k means", "kmeans"],
    "matplotlib": ["matplotlib"],
    "seaborn": ["seaborn"],
    "api development": ["api development", "developing apis"],
    "cybersecurity": ["cybersecurity", "cyber security"],
    "cloud computing": ["cloud computing"],
    "agile": ["agile"],
    "project management": ["project management"],
    "exploratory data analysis": [
        "exploratory data analysis",
        "eda",
    ],
    "data cleaning": ["data cleaning", "cleaning data"],
    "feature engineering": ["feature engineering"],
    "feature importance": ["feature importance"],
    "model evaluation": ["model evaluation", "model evaluation metrics"],
    "jupyter notebook": ["jupyter notebook", "jupyter notebooks"],
    "machine learning algorithms": ["machine learning algorithms"],
    "teamwork": ["teamwork", "team work"],
    "leadership": ["leadership"],
    "time management": ["time management"],
    "adaptability": ["adaptability"],
    "advanced excel": ["advanced excel", "advanced microsoft excel"],
    "pivot tables": ["pivot table", "pivot tables"],
    "mis reporting": ["mis reporting", "mis report", "mis reports", "maintain mis reports", "management information system reporting", "management information systems reporting"],
    "data integrity": ["data integrity", "integrity of data"],
    "data accuracy": ["data accuracy", "accuracy of data"],
    "data confidentiality": ["data confidentiality", "confidentiality of data", "protect data confidentiality", "confidentiality"],
    "business reporting": ["business reporting", "operational reporting"],
    "written communication": ["written communication", "written communication skills", "written/verbal communication"],
    "verbal communication": ["verbal communication", "verbal communication skills", "written/verbal communication"],
    "requirements gathering": ["requirements gathering", "gather data requirements"],
    "cross-functional collaboration": ["cross-functional", "cross functional", "partner with teams", "work with cross-functional teams"],
    "data reporting": ["data reporting", "reporting on data"],
    "data analysis": ["data analysis", "data analytics", "data analyst", "analyze business data", "analyse business data", "analyze datasets", "analyse datasets"],
}

# Specific algorithms can provide evidence for the broader skill
# "algorithms", even when the exact word is not in the resume.
SPECIFIC_ALGORITHMS = {
    "linear regression",
    "logistic regression",
    "random forest",
    "gradient boosting",
    "decision tree",
    "support vector machine",
    "k-means",
}

# ============================================================
# 3. LOAD THE SEMANTIC MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def load_semantic_model():
    """Load the sentence-transformer model once per Streamlit session."""
    return SentenceTransformer("all-MiniLM-L6-v2")


# ============================================================
# 4. TEXT EXTRACTION AND PREPROCESSING
# ============================================================

def extract_resume_text(uploaded_file):
    """Extract text from PDF or DOCX resumes; try OCR for scanned PDFs."""
    file_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError(
                "DOCX support requires python-docx. Install it with: pip install python-docx"
            ) from exc
        document = Document(io.BytesIO(file_bytes))
        parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            for row in table.rows:
                parts.append(" ".join(cell.text for cell in row.cells))
        return "\n".join(parts).strip()

    if suffix != ".pdf":
        raise ValueError("Please upload a PDF or DOCX resume.")

    with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
        pages = [page.get_text("text") for page in document]
        extracted = "\n".join(pages).strip()

        # OCR is only attempted when normal PDF text extraction finds almost nothing.
        if len(extracted) < 40:
            try:
                import pytesseract
                from PIL import Image
                ocr_pages = []
                for page in document:
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                    image = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_pages.append(pytesseract.image_to_string(image))
                ocr_text = "\n".join(ocr_pages).strip()
                if len(ocr_text) > len(extracted):
                    extracted = ocr_text
            except Exception:
                # OCR is optional; retain whatever PyMuPDF extracted.
                pass

    return extracted


def preprocess_text(text):
    """Normalize case and whitespace without removing useful punctuation."""
    text = text.lower()
    text = text.replace("\u2011", "-").replace("\u2013", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def contains_phrase(text, phrase):
    """Find a phrase without accidentally matching it inside another word."""
    escaped = re.escape(phrase.lower())
    # Allow flexible whitespace between words in multi-word phrases.
    escaped = escaped.replace(r"\ ", r"\s+")
    pattern = r"(?<!\w)" + escaped + r"(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


# ============================================================
# 5. SKILL EXTRACTION
# ============================================================

def extract_skills(text):
    """
    Extract canonical skills from text using a vocabulary and aliases.

    This is rule-based matching, not unrestricted AI inference.
    """
    normalized_text = preprocess_text(text)
    found_skills = set()

    for canonical_skill, aliases in SKILL_ALIASES.items():
        if any(contains_phrase(normalized_text, alias) for alias in aliases):
            found_skills.add(canonical_skill)

    # If specific algorithms are listed, also recognize the broader
    # algorithms concept. This helps with wording differences between
    # a resume and a job description.
    if found_skills.intersection(SPECIFIC_ALGORITHMS):
        found_skills.add("algorithms")

    return sorted(found_skills)


# ============================================================
# 6. SIMILARITY CALCULATIONS
# ============================================================

def calculate_tfidf_similarity(resume_text, job_text):
    """Calculate lexical similarity using TF-IDF and cosine similarity."""
    if not str(resume_text).strip() or not str(job_text).strip():
        return 0.0
    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), max_features=15000,
        sublinear_tf=True,
    )
    try:
        vectors = vectorizer.fit_transform([resume_text, job_text])
        score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
        return round(float(score) * 100, 2)
    except ValueError:
        return 0.0


def calculate_semantic_similarity(model, resume_text, job_text):
    """Calculate embedding similarity using the sentence-transformer model."""
    embeddings = model.encode(
        [resume_text, job_text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    score = cosine_similarity(embeddings[0:1], embeddings[1:2])[0][0]
    return round(float(max(0.0, min(1.0, score))) * 100, 2)


# ============================================================
# 7. LIVE JOB SEARCH (JobSpy MCP)
# ============================================================

async def _search_jobs_with_jobspy_async(search_term, location, sites, results_wanted=5):
    """Call the configured JobSpy MCP server and fetch details for results."""
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as exc:
        raise RuntimeError(
            "The MCP Python package is missing. Install it in this project's "
            "virtual environment with: pip install mcp"
        ) from exc

    uvx_path = shutil.which("uvx")
    if not uvx_path:
        # Common Windows installation path used by the JobSpy MCP setup.
        candidate = Path.home() / ".local" / "bin" / "uvx.exe"
        if candidate.exists():
            uvx_path = str(candidate)
        else:
            raise RuntimeError(
                "Could not find uvx. Install uv (which provides uvx), add it "
                "to PATH, then restart VS Code."
            )

    server = StdioServerParameters(
        command=uvx_path,
        args=["--from", "mcp-jobspy==1.4.1", "mcp-jobspy"],
    )

    async with stdio_client(server) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            search_result = await session.call_tool(
                "search_jobs",
                arguments={
                    "search_term": search_term,
                    "location": location,
                    "site_name": sites,
                    "results_wanted": int(results_wanted),
                    "country_indeed": "india",
                },
            )

            if not search_result.content:
                return {"jobs": [], "details": []}

            search_text = next(
                (part.text for part in search_result.content if hasattr(part, "text")),
                "{}",
            )
            search_data = json.loads(search_text)
            jobs = search_data.get("jobs", []) or []
            details_data = {"jobs": []}

            job_ids = [job.get("id") for job in jobs[:5] if job.get("id")]
            search_id = search_data.get("search_id")
            if search_id and job_ids:
                details_result = await session.call_tool(
                    "get_job_details",
                    arguments={"search_id": search_id, "job_ids": job_ids},
                )
                if details_result.content:
                    details_text = next(
                        (part.text for part in details_result.content if hasattr(part, "text")),
                        "{}",
                    )
                    try:
                        details_data = json.loads(details_text)
                    except json.JSONDecodeError:
                        details_data = {"jobs": []}

            return {"jobs": jobs, "details": details_data.get("jobs", [])}


def search_jobs_with_jobspy(search_term, location, sites, results_wanted=5):
    """Synchronous wrapper for Streamlit."""
    return asyncio.run(
        _search_jobs_with_jobspy_async(search_term, location, sites, results_wanted)
    )


def build_job_search_terms(resume_text, resume_skills):
    """Build job-search keywords exclusively from the uploaded resume.

    The job description is deliberately not an input to this function: it is
    used for resume-vs-JD analysis, not to decide which vacancies to search.
    """
    text = preprocess_text(resume_text)
    skills = set(resume_skills)

    # Role families are selected only when the resume contains supporting
    # evidence. This avoids the old unconditional Python Developer fallback.
    role_signals = [
        ("Data Analyst", ["data analyst", "data analysis", "data analytics", "power bi", "tableau", "pandas", "numpy", "sql", "excel"]),
        ("Data Scientist", ["data scientist", "data science", "machine learning", "scikit-learn", "tensorflow", "pytorch"]),
        ("Python Developer", ["python developer", "python programming", "django", "flask", "fastapi"]),
        ("Web Developer", ["web developer", "frontend developer", "backend developer", "react", "javascript", "html", "css"]),
        ("Content Writer", ["content writer", "content writing", "creative writing", "copywriting", "proofreading", "articles", "newsletter"]),
        ("Customer Service Representative", ["customer service", "customer handling", "customer support", "customer engagement", "client communication"]),
        ("Event Coordinator", ["event coordinator", "event coordination", "event planning", "registrations", "cultural committee"]),
    ]

    scored_roles = []
    for role, signals in role_signals:
        hits = sum(1 for signal in signals if contains_phrase(text, signal))
        if hits:
            scored_roles.append((hits, role))

    # Prefer a role explicitly named in the resume headline/objective.
    explicit_roles = [
        role for _, role in scored_roles
        if contains_phrase(text[:900], role.lower())
    ]
    if explicit_roles:
        selected_roles = explicit_roles[:2]
    elif scored_roles:
        selected_roles = [role for _, role in sorted(scored_roles, reverse=True)[:2]]
    else:
        # Search by actual resume skills rather than inventing a developer role.
        selected_roles = []

    useful_skills = [
        skill for skill in [
            "python", "sql", "mysql", "pandas", "numpy", "power bi", "tableau",
            "excel", "machine learning", "scikit-learn", "javascript", "react",
            "html", "css", "communication", "problem solving", "teamwork",
        ] if skill in skills
    ][:5]

    # Add a small number of resume phrases that are useful for non-technical roles.
    extra_terms = []
    for phrase in ["creative writing", "proofreading", "customer service", "event coordination", "content writing"]:
        if contains_phrase(text, phrase):
            extra_terms.append(phrase)

    terms = selected_roles + useful_skills + extra_terms
    # Remove duplicates while preserving order.
    terms = list(dict.fromkeys(terms))
    return " ".join(terms) if terms else "jobs matching resume skills and experience"


# ============================================================
# 8. JOB COMPATIBILITY ESTIMATION
# ============================================================

def parse_experience_range(text):
    """Parse explicit ranges such as 0-2 years, 2 to 4 years, 2+ years, or months."""
    if not text:
        return None, None
    value = preprocess_text(str(text)).replace("–", "-").replace("—", "-")
    match = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)", value)
    if match:
        a, b = float(match.group(1)), float(match.group(2))
        return min(a, b), max(a, b)
    match = re.search(r"(?:minimum\s+|at least\s+)?(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", value)
    if match:
        return float(match.group(1)), None
    match = re.search(r"(\d+(?:\.\d+)?)\s*months?", value)
    if match:
        years = float(match.group(1)) / 12.0
        return years, years
    return None, None


def extract_resume_experience_years(text):
    """Extract explicitly stated total experience; do not infer from date ranges."""
    if not text:
        return None
    value = preprocess_text(text)
    patterns = [
        r"(\d+(?:\.\d+)?)\s*\+?\s*years?\s+of\s+(?:total\s+)?experience",
        r"(?:total\s+)?experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*\+?\s*years?",
        r"(\d+(?:\.\d+)?)\s*\+?\s*yrs?\s+of\s+experience",
        r"(\d+(?:\.\d+)?)\s*months?\s+of\s+experience",
    ]
    for pattern in patterns:
        match = re.search(pattern, value)
        if match:
            amount = float(match.group(1))
            if "month" in match.group(0):
                amount /= 12.0
            return amount
    return None


def analyze_job_requirements(resume_text, job_description):
    """
    Separate recognized skill evidence, education qualifications, and
    experience requirements. Absence of a phrase is reported as
    'Not evidenced' or 'Unverified', never as proof the candidate lacks it.
    """
    resume_normalized = preprocess_text(resume_text)
    job_normalized = preprocess_text(job_description)

    skill_evidence_text = str(job_description)
    skill_evidence_text = re.sub(
        r"\b(?:bachelor'?s?|master'?s?|undergraduate|postgraduate)\b"
        r"[^.\n]*(?:degree|field)[^.\n]*[.]?",
        " ",
        skill_evidence_text,
        flags=re.IGNORECASE,
    )
    skill_evidence_text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:-|to)\s*"
        r"\d+(?:\.\d+)?\s*(?:years?|yrs?)[^.\n]*",
        " ",
        skill_evidence_text,
        flags=re.IGNORECASE,
    )
    job_skills = set(extract_skills(skill_evidence_text))
    resume_skills = set(extract_skills(resume_text))
    matched_skills = sorted(job_skills & resume_skills)
    not_evidenced_skills = sorted(job_skills - resume_skills)
    skill_coverage = (
        len(matched_skills) / len(job_skills) * 100
        if job_skills else 0.0
    )

    qualification_items = []

    education_match = re.search(
        r"(?:^|\n)\s*(?:education|academic background|educational qualifications?)\s*"
        r"(.*?)(?=\n\s*[A-Z][A-Z &/]{2,}\s*\n|$)",
        resume_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    education_text = (
        education_match.group(1)
        if education_match and education_match.group(1).strip()
        else resume_text
    )
    education_normalized = preprocess_text(education_text)

    # Degree level: only report evidence when an explicit degree term exists.
    degree_requested = None
    if re.search(r"\b(bachelor'?s?|undergraduate)\b", job_normalized):
        degree_requested = "Bachelor's degree"
        degree_pattern = (
            r"\b(bachelor(?:'s)?(?:\s+of\s+[a-z ]+)?|"
            r"b\.?\s?c\.?\s?a\.?|b\.?\s?sc\.?|"
            r"b\.?\s?com\.?|b\.?\s?tech\.?|b\.?\s?e\.?|b\.?\s?a\.?)\b"
        )
    elif re.search(r"\b(master'?s?|postgraduate)\b", job_normalized):
        degree_requested = "Master's degree"
        degree_pattern = (
            r"\b(master(?:'s)?(?:\s+of\s+[a-z ]+)?|"
            r"m\.?\s?c\.?\s?a\.?|m\.?\s?sc\.?|"
            r"m\.?\s?tech\.?|m\.?\s?b\.?\s?a\.?)\b"
        )
    else:
        degree_pattern = None

    degree_match = re.search(degree_pattern, education_normalized) if degree_pattern else None
    if degree_requested:
        qualification_items.append({
            "requirement": degree_requested,
            "status": "Evidence found" if degree_match else "Not evidenced",
            "resume_evidence": degree_match.group(0) if degree_match else
                "No explicit matching degree wording found",
        })

    # Field alignment is deliberately conservative. A degree title may be
    # related, but the software should not make that academic judgement itself.
    requested_fields = [
        field for field in [
            "data science", "statistics", "business administration",
            "computer science", "computer applications",
            "information technology", "information systems",
        ]
        if contains_phrase(job_normalized, field)
    ]
    resume_fields = [
        field for field in [
            "data science", "statistics", "business administration",
            "computer science", "computer applications",
            "information technology", "information systems",
        ]
        if contains_phrase(education_normalized, field)
    ]

    if requested_fields:
        field_match = sorted(set(requested_fields) & set(resume_fields))
        if field_match:
            field_status = "Evidence found"
            field_evidence = ", ".join(field_match)
        elif degree_match and contains_phrase(job_normalized, "related field"):
            field_status = "Manual review"
            field_evidence = (
                "A degree is mentioned, but the resume's field is not an "
                "exact match to the listed fields"
            )
        else:
            field_status = "Not evidenced"
            field_evidence = "No matching field wording found in the resume"

        qualification_items.append({
            "requirement": "Degree field alignment",
            "status": field_status,
            "resume_evidence": field_evidence,
        })

    # Experience: require an explicit total-years statement in the resume.
    required_min, required_max = parse_experience_range(job_description)
    resume_years = extract_resume_experience_years(resume_text)

    if required_min is not None:
        if resume_years is None:
            experience_status = "Unverified"
            experience_evidence = (
                "The resume does not explicitly state total years of experience"
            )
        elif resume_years >= required_min:
            experience_status = "Meets stated minimum"
            experience_evidence = f"{resume_years:g} years stated in resume"
        else:
            experience_status = "Below stated minimum"
            experience_evidence = f"{resume_years:g} years stated; minimum is {required_min:g}"

        if required_max is not None:
            experience_requirement = (
                f"{required_min:g}–{required_max:g} years"
            )
        else:
            experience_requirement = f"At least {required_min:g} years"
    else:
        experience_status = "Unverified"
        experience_evidence = "No clear experience range detected in the job description"
        experience_requirement = "Experience requirement not parsed"

    # Explicit requirement phrases not covered by degree/experience parsing
    # are represented through the skill vocabulary above.
    return {
        "job_skills": sorted(job_skills),
        "resume_skills": sorted(resume_skills),
        "matched_skills": matched_skills,
        "not_evidenced_skills": not_evidenced_skills,
        "skill_coverage": round(skill_coverage, 1),
        "qualification_items": qualification_items,
        "experience": {
            "requirement": experience_requirement,
            "status": experience_status,
            "resume_evidence": experience_evidence,
            "resume_years": resume_years,
            "required_min": required_min,
            "required_max": required_max,
        },
    }


def score_job_for_resume(model, resume_text, resume_skills, job, details=None,
                         preferred_location=""):
    """Estimate job fit from available evidence; unavailable components are omitted."""
    details = details or {}
    description = (details.get("description") or details.get("job_description")
                   or job.get("description") or job.get("job_description") or "")
    skills_text = details.get("skills") or job.get("skills") or ""
    requirements = (details.get("requirements") or details.get("qualifications")
                    or job.get("requirements") or job.get("qualifications") or "")
    job_text = " ".join(str(x) for x in
                         [job.get("title", ""), description, skills_text, requirements] if x)
    job_skills = set(extract_skills(job_text))
    resume_skills = set(resume_skills)
    matched = sorted(resume_skills & job_skills)
    missing = sorted(job_skills - resume_skills)

    components, component_scores = [], {}
    if job_skills:
        skill_score = len(matched) / len(job_skills) * 100
        components.append((skill_score, 0.55))
        component_scores["skills"] = round(skill_score, 1)

    semantic_score = None
    if len(str(description).strip()) > 40:
        try:
            semantic_score = calculate_semantic_similarity(model, resume_text, str(description))
            components.append((semantic_score, 0.25))
            component_scores["semantic"] = round(semantic_score, 1)
        except Exception:
            semantic_score = None

    resume_years = extract_resume_experience_years(resume_text)
    experience_source = " ".join(str(x) for x in [
        details.get("experience_range", ""), details.get("experience", ""),
        requirements, description
    ] if x)
    required_min, required_max = parse_experience_range(experience_source)
    experience_score = None
    if resume_years is not None and required_min is not None:
        experience_score = 100.0 if resume_years >= required_min else max(
            0.0, resume_years / max(required_min, 0.25) * 100
        )
        components.append((experience_score, 0.10))
        component_scores["experience"] = round(experience_score, 1)

    location_score = None
    job_location = str(job.get("location") or details.get("location") or "")
    if preferred_location.strip() and job_location:
        requested, actual = preprocess_text(preferred_location), preprocess_text(job_location)
        location_score = 100.0 if requested in actual or actual in requested else 0.0
        if requested == "remote" and "remote" in actual:
            location_score = 100.0
        components.append((location_score, 0.10))
        component_scores["location"] = round(location_score, 1)

    total_weight = sum(weight for _, weight in components)
    overall = (sum(score * weight for score, weight in components) / total_weight
               if total_weight else 0.0)
    return {
        "score": round(overall, 2), "matched_skills": matched,
        "missing_skills": missing, "job_skills": sorted(job_skills),
        "semantic_score": semantic_score, "experience_score": experience_score,
        "resume_years": resume_years, "required_experience_min": required_min,
        "required_experience_max": required_max, "location_score": location_score,
        "component_scores": component_scores, "has_description": bool(str(description).strip()),
    }


def calculate_retrieval_metrics(labels_df, relevance_threshold=0.5, top_k=5):
    """Evaluate predictions against independently human-labelled resume/job pairs."""
    import pandas as pd
    required = {"query_id", "item_id", "relevance", "predicted_score"}
    missing = required - set(labels_df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    data = labels_df.copy()
    data["relevance"] = pd.to_numeric(data["relevance"], errors="coerce")
    data["predicted_score"] = pd.to_numeric(data["predicted_score"], errors="coerce")
    data = data.dropna(subset=["query_id", "item_id", "relevance", "predicted_score"])
    if data.empty:
        raise ValueError("The evaluation file has no valid labelled rows.")
    data["actual"] = data["relevance"] >= relevance_threshold
    data["predicted"] = data["predicted_score"] >= 50.0
    tp = int((data.actual & data.predicted).sum())
    fp = int((~data.actual & data.predicted).sum())
    fn = int((data.actual & ~data.predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    p_at_k = []
    for _, group in data.groupby("query_id"):
        ranked = group.sort_values("predicted_score", ascending=False).head(top_k)
        if len(ranked):
            p_at_k.append(float(ranked.actual.sum()) / len(ranked))
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "precision_at_k": sum(p_at_k) / len(p_at_k) if p_at_k else 0.0,
        "rows_evaluated": len(data), "queries_evaluated": int(data.query_id.nunique()),
        "tp": tp, "fp": fp, "fn": fn,
    }



def build_report(
    resume_name,
    semantic_score,
    tfidf_score,
    skill_coverage,
    matched_skills,
    missing_skills,
    resume_skills,
    job_skills,
    requirement_analysis=None,
):
    """Create a downloadable plain-text analysis report."""
    matched_text = (
        "\n".join(f"- {skill.title()}" for skill in matched_skills)
        or "- No matching skills detected."
    )
    missing_text = (
        "\n".join(f"- {skill.title()}" for skill in missing_skills)
        or "- No missing recognized skills."
    )

    resume_skill_text = (
        ", ".join(skill.title() for skill in resume_skills)
        or "No recognized skills"
    )
    job_skill_text = (
        ", ".join(skill.title() for skill in job_skills)
        or "No recognized skills"
    )

    requirement_section = ""
    if requirement_analysis:
        qualification_lines = [
            f"- {item['requirement']}: {item['status']} "
            f"({item['resume_evidence']})"
            for item in requirement_analysis["qualification_items"]
        ] or ["- No explicit education requirement detected."]

        experience = requirement_analysis["experience"]
        requirement_section = (
            "\nREQUIREMENT ANALYSIS\n"
            "---------------------\n"
            f"Recognized skill coverage: {requirement_analysis['skill_coverage']:.1f}%\n"
            "Education qualifications:\n"
            + "\n".join(qualification_lines)
            + "\nExperience: "
            + f"{experience['requirement']} — {experience['status']} "
            + f"({experience['resume_evidence']})\n"
        )

    return f"""AI-BASED RESUME AND JOB DESCRIPTION MATCHING PLATFORM
=====================================================

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}
Resume: {resume_name}

SIMILARITY AND COVERAGE
-----------------------
Semantic similarity: {semantic_score:.2f}%
TF-IDF similarity: {tfidf_score:.2f}%
Recognized skill coverage: {skill_coverage:.1f}%

MATCHING SKILLS
---------------
{matched_text}

SKILLS NOT FOUND IN RESUME
--------------------------
{missing_text}

RECOGNIZED SKILLS IN RESUME
---------------------------
{resume_skill_text}

RECOGNIZED SKILLS IN JOB DESCRIPTION
------------------------------------
{job_skill_text}
{requirement_section}
IMPORTANT NOTES
---------------
Semantic similarity measures embedding similarity between the texts.
TF-IDF measures lexical overlap in word and phrase importance.
Recognized skill coverage is the percentage of terms in the configured
job-skill vocabulary that were also detected in the resume. It does not
measure all job requirements or overall candidate suitability.

These metrics are not probabilities of getting hired. Skill matching
uses a predefined vocabulary and aliases; it can miss context, synonyms,
or qualifications expressed in an unexpected way. Algorithm-related
matching rules are heuristic and should be reviewed manually.
Experience compatibility is calculated only when explicit experience values
can be parsed from the resume and job text; other formats may be missed.

Review all results before making recruitment or career decisions.
"""


# ============================================================
# 9. APPLICATION HEADER
# ============================================================

st.title("📄 NexaMatch")

st.divider()

# ============================================================
# 10. USER INPUTS
# ============================================================

left_col, right_col = st.columns(2)

with left_col:
    st.subheader("📄 Upload Your Resume")
    uploaded_resume = st.file_uploader(
        "Choose your resume",
        type=["pdf", "docx"],
        help="Supported formats: PDF and DOCX. Scanned PDFs may require Tesseract OCR.",
    )

with right_col:
    st.subheader("💼 Job Description")
    job_description = st.text_area(
        "Paste the job description",
        height=260,
        placeholder=(
            "Include responsibilities, required skills, qualifications, "
            "and experience..."
        ),
    )

with st.expander("🌍 Live job search preferences", expanded=True):
    job_location = st.text_input(
        "Preferred job location",
        value="India",
        help="Examples: India, Delhi, Bengaluru, Remote",
    )
    job_sites = st.multiselect(
        "Job boards to search",
        options=["naukri", "linkedin", "indeed", "zip_recruiter", "glassdoor"],
        default=["naukri", "linkedin", "indeed"],
        help="Availability and fields vary by job board.",
    )

st.divider()

# ============================================================
# 11. ANALYZE RESUME
# ============================================================

if st.button("🔍 Analyze Resume", type="primary", use_container_width=True):
    if uploaded_resume is None:
        st.error("Please upload a PDF resume.")
        st.stop()

    if not job_description.strip():
        st.error("Please enter a job description.")
        st.stop()

    try:
        with st.spinner("Extracting resume text..."):
            resume_text = extract_resume_text(uploaded_resume)

        if not resume_text:
            st.error(
                "No readable text was found in this PDF. "
                "Try a text-based PDF instead of a scanned image."
            )
            st.stop()

        resume_clean = preprocess_text(resume_text)
        job_clean = preprocess_text(job_description)

        # TF-IDF similarity
        with st.spinner("Calculating text similarity..."):
            try:
                tfidf_score = calculate_tfidf_similarity(
                    resume_clean,
                    job_clean,
                )
            except ValueError:
                tfidf_score = 0.0
                st.warning(
                    "TF-IDF similarity could not be calculated from the "
                    "provided text, so the displayed score is 0.00%."
                )

        # Semantic AI similarity
        with st.spinner(
            "Loading semantic AI and analyzing meaning. "
            "The first run may take longer..."
        ):
            model = load_semantic_model()
            semantic_score = calculate_semantic_similarity(
                model,
                resume_text,
                job_description,
            )

        # Separate skills, education qualifications, and experience evidence.
        requirement_analysis = analyze_job_requirements(
            resume_text,
            job_description,
        )
        resume_skills = set(requirement_analysis["resume_skills"])
        job_skills = set(requirement_analysis["job_skills"])
        matched_skills = requirement_analysis["matched_skills"]
        missing_skills = requirement_analysis["not_evidenced_skills"]
        skill_coverage = requirement_analysis["skill_coverage"]

        # Results
        st.divider()
        st.header("📊 Resume Analysis Results")

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Semantic Similarity", f"{semantic_score:.2f}%")
        metric2.metric("TF-IDF Similarity", f"{tfidf_score:.2f}%")
        metric3.metric("Recognized Skill Coverage", f"{skill_coverage:.1f}%")

        st.progress(min(max(semantic_score / 100, 0.0), 1.0))
        st.caption(
            "Semantic similarity measures embedding similarity. TF-IDF "
            "measures lexical overlap. Recognized skill coverage includes "
            "only terms found in NexaMatch's skill vocabulary; it does not "
            "represent overall job suitability or predict hiring probability."
        )

        # Skill details
        st.divider()
        skill_col1, skill_col2 = st.columns(2)

        with skill_col1:
            st.subheader("✅ Matching Skills")
            if matched_skills:
                for skill in matched_skills:
                    st.write(f"• {skill.title()}")
            else:
                st.info("No matching skills were detected.")

        with skill_col2:
            st.subheader("📌 Skills Not Evidenced")
            if missing_skills:
                for skill in missing_skills:
                    st.write(f"• {skill.title()}")
                st.caption(
                    "These recognized requirements were not found in the resume text. "
                    "This does not prove the candidate lacks these skills; "
                    "they may be omitted or described differently."
                )
            elif job_skills:
                st.success("All recognized job skills were detected in the resume.")
            else:
                st.info("No recognized skills were found in the job description.")

        # Separate qualification and experience analysis.
        st.divider()
        st.subheader("🎓 Qualification & Experience Analysis")

        qualification_col, experience_col = st.columns(2)

        with qualification_col:
            st.markdown("**Education requirements**")
            if requirement_analysis["qualification_items"]:
                for item in requirement_analysis["qualification_items"]:
                    st.write(f"**{item['requirement']} — {item['status']}**")
                    st.caption(item["resume_evidence"])
            else:
                st.info("No explicit degree requirement was detected.")

        with experience_col:
            experience_item = requirement_analysis["experience"]
            st.markdown("**Experience requirement**")
            st.write(
                f"**{experience_item['requirement']} — "
                f"{experience_item['status']}**"
            )
            st.caption(experience_item["resume_evidence"])

        st.caption(
            "'Not evidenced' means the resume does not explicitly show the "
            "requirement. 'Unverified' means the available text is insufficient; "
            "neither label proves the candidate lacks the qualification."
        )

        # Live jobs matched to skills found in this resume
        st.divider()
        st.header("💼 Live Job Recommendations")
        st.caption(
            "Job listings are retrieved through your local JobSpy MCP server. "
            "Search terms are generated only from the uploaded resume's roles, skills, and experience. "
            "The job description is used for the separate match analysis, not to choose job-search keywords. "
            "Listings can change or expire; verify details on the employer/job-board page."
        )

        if not job_sites:
            st.info("Select at least one job board in Live job search preferences.")
        else:
            search_term = build_job_search_terms(resume_text, resume_skills)
            st.write(f"**Resume-based search:** {search_term}")
            try:
                with st.spinner("Searching job boards and retrieving job details..."):
                    live_job_data = search_jobs_with_jobspy(
                        search_term=search_term,
                        location=job_location.strip() or "India",
                        sites=job_sites,
                        results_wanted=5,
                    )
                st.session_state["nexamatch_live_jobs"] = live_job_data
                st.session_state["nexamatch_live_job_query"] = search_term
                st.session_state["nexamatch_live_job_location"] = job_location
            except Exception as job_error:
                st.error("Live job search could not be completed.")
                st.caption(
                    "Check that JobSpy MCP works in VS Code and that the "
                    "MCP Python package and uvx are available in this environment."
                )
                st.exception(job_error)

            live_job_data = st.session_state.get("nexamatch_live_jobs")
            if live_job_data:
                live_jobs = live_job_data.get("jobs", [])
                details_by_id = {
                    item.get("id"): item
                    for item in live_job_data.get("details", [])
                    if item.get("id")
                }
                if not live_jobs:
                    st.info("No matching vacancies were returned. Try another location or job board.")
                else:
                    st.success(f"Found {len(live_jobs)} job listing(s).")
                    # Rank listings using the same existing Sentence Transformer model
                    # plus recognized skill overlap. No model replacement is performed.
                    ranked_jobs = []
                    for job in live_jobs:
                        details = details_by_id.get(job.get("id"), {})
                        match = score_job_for_resume(
                            model=model,
                            resume_text=resume_text,
                            resume_skills=resume_skills,
                            job=job,
                            details=details,
                            preferred_location=job_location.strip(),
                        )
                        ranked_jobs.append((job, details, match))
                    ranked_jobs.sort(key=lambda item: item[2]["score"], reverse=True)

                    for index, (job, details, match) in enumerate(ranked_jobs, start=1):
                        title = job.get("title") or "Untitled role"
                        company = job.get("company") or "Company not listed"
                        location = job.get("location") or "Location not listed"
                        job_url = details.get("job_url_direct") or job.get("job_url")
                        with st.container(border=True):
                            st.subheader(f"{index}. {title}")
                            st.write(f"**Company:** {company}")
                            st.write(f"**Location:** {location}")
                            st.write(f"**Board:** {(job.get('site') or 'N/A').title()}")
                            st.metric("Estimated resume compatibility", f"{match['score']:.1f}%")
                            st.caption("Estimated compatibility only; this is not a hiring probability. Scores depend on the job details returned by the source.")
                            if match["matched_skills"]:
                                st.write("**Matching skills:** " + ", ".join(match["matched_skills"]))
                            if match["missing_skills"]:
                                st.write("**Other recognized job skills:** " + ", ".join(match["missing_skills"]))
                            if match["semantic_score"] is not None:
                                st.write(f"**Description similarity:** {match['semantic_score']:.1f}%")
                            if match["experience_score"] is not None:
                                st.write(
                                    f"**Experience compatibility:** {match['experience_score']:.1f}% "
                                    f"(resume: {match['resume_years']:.1f} years; "
                                    f"minimum stated: {match['required_experience_min']:.1f} years)"
                                )
                            if match["location_score"] is not None:
                                st.write(f"**Location preference:** {'Match' if match['location_score'] == 100 else 'No exact match'}")
                            if match["component_scores"]:
                                with st.expander("Why this match score?"):
                                    for component, value in match["component_scores"].items():
                                        st.write(f"- {component.title()}: {value:.1f}%")
                            if not match["has_description"]:
                                st.caption("The job source did not provide a full description; this score uses only available job fields.")
                            if job.get("date_posted"):
                                st.write(f"**Posted:** {job['date_posted']}")
                            experience = details.get("experience_range")
                            if experience:
                                st.write(f"**Experience:** {experience}")
                            skills_text = details.get("skills")
                            if skills_text:
                                st.write(f"**Skills mentioned:** {skills_text}")
                            minimum = job.get("min_amount", details.get("min_amount"))
                            maximum = job.get("max_amount", details.get("max_amount"))
                            currency = job.get("currency", details.get("currency", "INR"))
                            interval = job.get("interval", details.get("interval", ""))
                            if minimum is not None or maximum is not None:
                                salary = f"{minimum if minimum is not None else '—'} – {maximum if maximum is not None else '—'} {currency}"
                                if interval:
                                    salary += f" ({interval})"
                                st.write(f"**Salary:** {salary}")
                            if job_url:
                                st.link_button("View / Apply", job_url, use_container_width=False)
                            else:
                                st.caption("No application URL was supplied by the job board.")
            elif "nexamatch_live_jobs" in st.session_state:
                st.info("No live job data is stored yet. Run the search above.")

        # Downloadable report
        st.divider()
        st.subheader("📥 Download Your Analysis")

        report = build_report(
            resume_name=uploaded_resume.name,
            semantic_score=semantic_score,
            tfidf_score=tfidf_score,
            skill_coverage=skill_coverage,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            resume_skills=sorted(resume_skills),
            job_skills=sorted(job_skills),
            requirement_analysis=requirement_analysis,
        )

        st.download_button(
            label="⬇️ Download Analysis Report",
            data=report,
            file_name="resume_analysis_report.txt",
            mime="text/plain",
            use_container_width=True,
        )

        with st.expander("📄 View Extracted Resume Text"):
            st.text(resume_text)

        with st.expander("🧰 View Recognized Skills"):
            st.write("**Skills detected in resume**")
            st.write(", ".join(skill.title() for skill in sorted(resume_skills)) or "None")
            st.write("**Skills detected in job description**")
            st.write(", ".join(skill.title() for skill in sorted(job_skills)) or "None")

    except Exception as error:
        st.error(
            "An error occurred during analysis. Check the error details below."
        )
        st.exception(error)

# ============================================================
# 12. MATCHING MODEL EVALUATION
# ============================================================

with st.expander("🧪 Evaluate matching performance with labelled test data"):
    st.write(
        "Upload a CSV in which a person has manually labelled each "
        "resume–job pair as relevant or not relevant. NexaMatch compares "
        "those labels with its predicted compatibility scores."
    )
    st.caption(
        "Required columns: query_id, item_id, relevance, predicted_score. "
        "Use relevance 1 for relevant and 0 for not relevant; predicted_score "
        "must be a NexaMatch score from 0 to 100. Do not use model scores as labels."
    )
    evaluation_file = st.file_uploader(
        "Upload labelled evaluation CSV", type=["csv"], key="nexamatch_evaluation_csv"
    )
    eval_threshold = st.slider(
        "Relevance label threshold", 0.0, 1.0, 0.5, 0.1,
        key="nexamatch_relevance_threshold"
    )
    eval_top_k = st.number_input(
        "K for Precision@K", min_value=1, max_value=20, value=5, step=1,
        key="nexamatch_eval_top_k"
    )
    if evaluation_file is not None:
        try:
            import pandas as pd
            evaluation_df = pd.read_csv(evaluation_file)
            metrics = calculate_retrieval_metrics(
                evaluation_df, relevance_threshold=eval_threshold, top_k=int(eval_top_k)
            )
            cols = st.columns(4)
            cols[0].metric("Precision", f"{metrics['precision'] * 100:.1f}%")
            cols[1].metric("Recall", f"{metrics['recall'] * 100:.1f}%")
            cols[2].metric("F1-score", f"{metrics['f1'] * 100:.1f}%")
            cols[3].metric(f"Precision@{int(eval_top_k)}", f"{metrics['precision_at_k'] * 100:.1f}%")
            st.caption(
                f"Evaluated {metrics['rows_evaluated']} pairs across "
                f"{metrics['queries_evaluated']} resume/query groups. "
                f"TP: {metrics['tp']} · FP: {metrics['fp']} · FN: {metrics['fn']}."
            )
            st.info(
                "Metrics are meaningful only when relevance labels are assigned "
                "independently by a human reviewer and the test set was not used "
                "to tune the scoring weights."
            )
        except Exception as eval_error:
            st.error(f"Could not evaluate this CSV: {eval_error}")

# ============================================================
# 13. FOOTER
# ============================================================

st.divider()
st.caption("NexaMatch")
