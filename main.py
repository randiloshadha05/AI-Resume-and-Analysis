from __future__ import annotations

import io
import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sklearn.metrics.pairwise import cosine_similarity

from utils.embeddings import embed_texts, load_model
from utils.pdf_parser import extract_text_from_pdf
from utils.section_parser import parse_sections
from utils.preprocessing import clean_text
from utils.recommendations import load_courses, recommend_for_skills
from utils.report_generator import generate_pdf_report
from utils.skill_match import (
    extract_certifications,
    extract_education_level,
    extract_experience_years,
    extract_required_experience,
    load_skills,
    skill_matches_requirement,
)

from utils.skill_extractor import extract_skills
from utils.weighted_score import (
    certification_score,
    education_score,
    experience_score,
    skill_score,
)

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
TEMPLATES_DIR = ROOT / "templates"
UPLOADS_DIR = ROOT / "uploads"
SKILLS_PATH = ROOT / "data" / "skills.json"
COURSES_PATH = ROOT / "data" / "courses.json"

app = FastAPI(title="AI Resume Matcher")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.state.model = None
app.state.skills = []
app.state.courses = {}
app.state.latest_report = None


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def ensure_directories() -> None:
    """Create runtime directories that the app depends on."""
    os.makedirs(UPLOADS_DIR, exist_ok=True)


def to_percentage(value: float) -> float:
    """Convert a 0-1 score into a rounded percentage."""
    return float(np.round(np.clip(value, 0.0, 1.0) * 100.0, 2))


def split_into_sections(text: str) -> List[str]:
    if not text:
        return []

    raw_parts = re.split(r"(?:\n\s*\n+|\r\n\s*\r\n+)", text)
    sections: List[str] = []
    for part in raw_parts:
        cleaned = re.sub(r"\s+", " ", part).strip()
        if len(cleaned) >= 20:
            sections.append(cleaned)

    if sections:
        return sections

    fallback = re.sub(r"\s+", " ", text).strip()
    return [fallback] if fallback else []


def compute_semantic_similarity(model, resume_text: str, job_text: str) -> float:
    resume_sections = split_into_sections(resume_text)
    job_sections = split_into_sections(job_text)

    if not resume_sections or not job_sections:
        return 0.0

    all_sections = resume_sections + job_sections
    section_embeddings = embed_texts(model, all_sections)
    if getattr(section_embeddings, "size", 0) == 0 or len(section_embeddings) < len(all_sections):
        return 0.0

    resume_embeddings = section_embeddings[: len(resume_sections)]
    job_embeddings = section_embeddings[len(resume_sections) :]

    pairwise_scores: List[float] = []
    weighted_scores: List[float] = []
    resume_weights = np.array([max(len(section.split()), 1) for section in resume_sections], dtype=float)
    job_weights = np.array([max(len(section.split()), 1) for section in job_sections], dtype=float)
    pair_weights = np.outer(resume_weights, job_weights)

    for resume_index, resume_embedding in enumerate(resume_embeddings):
        similarities = cosine_similarity([resume_embedding], job_embeddings)[0]
        pairwise_scores.extend(similarities.tolist())
        weighted_scores.extend((similarities * pair_weights[resume_index]).tolist())

    if not pairwise_scores:
        return 0.0

    max_similarity = float(np.max(pairwise_scores))
    average_similarity = float(np.mean(pairwise_scores))
    weighted_similarity = float(np.sum(weighted_scores) / np.sum(pair_weights)) if np.sum(pair_weights) > 0 else average_similarity

    combined_similarity = (0.45 * max_similarity) + (0.30 * average_similarity) + (0.25 * weighted_similarity)
    return combined_similarity


def normalize_label(label: str) -> str:
    return label.strip() if label else "Not identified"


def sanitize_filename(filename: str) -> str:
    base_name = os.path.basename(filename or "resume.pdf")
    return base_name.replace(" ", "_")


def json_error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def load_app_state() -> None:
    """Load heavyweight resources once at startup."""
    ensure_directories()
    print("Loading SentenceTransformer model...")
   # app.state.model = load_model()
    print("Loading skills database...")
    app.state.skills = load_skills(str(SKILLS_PATH))
    print("Loading courses database...")
    app.state.courses = load_courses(str(COURSES_PATH))
    app.state.latest_report = None


def save_upload_file(upload_file: UploadFile) -> Path:
    """Persist the uploaded PDF to the uploads folder."""
    safe_name = sanitize_filename(upload_file.filename or "resume.pdf")
    destination = UPLOADS_DIR / f"{uuid.uuid4().hex}_{safe_name}"
    upload_file.file.seek(0)
    with destination.open("wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)
    return destination


def build_summary(
    ats_score: float,
    semantic_similarity_score: float,
    matching_skills: List[str],
    missing_skills: List[str],
    experience_data: Dict[str, Any],
    education_data: Dict[str, Any],
    certification_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a concise summary payload for the API response and PDF report."""
    compatibility = (
        "Strong Match"
        if ats_score >= 80
        else "Good Match"
        if ats_score >= 60
        else "Moderate Match"
        if ats_score >= 40
        else "Needs Improvement"
    )

    return {
        "compatibility": compatibility,
        "ats_score": ats_score,
        "semantic_similarity": semantic_similarity_score,
        "matching_skill_count": len(matching_skills),
        "missing_skill_count": len(missing_skills),
        "experience": experience_data,
        "education": education_data,
        "certifications": certification_data,
    }


def perform_analysis(file_bytes: bytes, job_description: str, resume_filename: str | None = None) -> Dict[str, Any]:
    """Run complete ATS analysis."""

    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    if not job_description.strip():
        raise ValueError("Please paste a Job Description.")

    # ---------------------------------------------------------
    # Extract Resume Text
    # ---------------------------------------------------------
    resume_text = extract_text_from_pdf(file_bytes)

    if not resume_text.strip():
        raise ValueError("Unable to read the PDF.")

    print("\n==============================")
    print("Resume Successfully Parsed")
    print("==============================\n")

    # ---------------------------------------------------------
    # Parse Resume Sections
    # ---------------------------------------------------------
    sections = parse_sections(resume_text)

    for section_name, section_text in sections.items():
        print(f"\n[{section_name.upper()}]")
        print("-" * 40)
        print(section_text[:300])

    # ---------------------------------------------------------
    # Clean Text
    # ---------------------------------------------------------
    clean_resume = clean_text(resume_text)
    clean_job = clean_text(job_description)

    # ---------------------------------------------------------
    # Load Embedding Model (Only Once)
    # ---------------------------------------------------------
    if app.state.model is None:
        print("Loading SentenceTransformer...")
        app.state.model = load_model()

    model = app.state.model

    # ---------------------------------------------------------
    # Semantic Similarity
    # ---------------------------------------------------------
    semantic_similarity_raw = compute_semantic_similarity(
        model,
        resume_text,
        job_description,
    )

    semantic_similarity_score = to_percentage(
        semantic_similarity_raw
    )

    print(f"Semantic Similarity : {semantic_similarity_score}%")

    # ---------------------------------------------------------
    # Skill Matching
    # ---------------------------------------------------------
    skills_db = app.state.skills or []

    print("Skills Database:", len(skills_db))

    resume_skills = extract_skills(
        clean_resume,
        skills_db,
    )

    job_skills = extract_skills(
        clean_job,
        skills_db,
    )

    matching_skills = sorted(
        skill
        for skill in job_skills
        if any(
            skill_matches_requirement(candidate, skill)
            for candidate in resume_skills
        )
    )

    missing_skills = sorted(
        skill
        for skill in job_skills
        if not any(
            skill_matches_requirement(candidate, skill)
            for candidate in resume_skills
        )
    )

    print(f"Resume Skills : {len(resume_skills)}")
    print(f"Job Skills    : {len(job_skills)}")
    print(f"Matched       : {len(matching_skills)}")
    print(f"Missing       : {len(missing_skills)}")

    # ---------------------------------------------------------
    # Experience
    # ---------------------------------------------------------
    candidate_years = float(
        extract_experience_years(resume_text)
    )

    required_years = float(
        extract_required_experience(job_description)
    )

    # ---------------------------------------------------------
    # Education
    # ---------------------------------------------------------
    candidate_education_raw = extract_education_level(
        resume_text
    )

    required_education_raw = extract_education_level(
        job_description
    )

    candidate_education = normalize_label(
        candidate_education_raw
    )

    required_education = normalize_label(
        required_education_raw
    )

    # ---------------------------------------------------------
    # Certifications
    # ---------------------------------------------------------
    candidate_certifications = sorted(
        extract_certifications(resume_text)
    )

    required_certifications = sorted(
        extract_certifications(job_description)
    )

    # ---------------------------------------------------------
    # Individual Scores
    # ---------------------------------------------------------
    skill_score_value = skill_score(
        set(matching_skills),
        job_skills,
    )

    experience_score_value = experience_score(
        candidate_years,
        required_years,
    )

    education_score_value = education_score(
        candidate_education_raw,
        required_education_raw,
    )

    certification_score_value = certification_score(
        set(candidate_certifications),
        set(required_certifications),
    )

    skill_score_pct = to_percentage(skill_score_value)
    experience_score_pct = to_percentage(experience_score_value)
    education_score_pct = to_percentage(education_score_value)
    certification_score_pct = to_percentage(certification_score_value)

    # ---------------------------------------------------------
    # Final ATS Score
    # ---------------------------------------------------------
    ats_score = round(
        (
            skill_score_pct * 0.40
            + semantic_similarity_score * 0.25
            + experience_score_pct * 0.15
            + education_score_pct * 0.10
            + certification_score_pct * 0.10
        ),
        2,
    )

    # ---------------------------------------------------------
    # Recommendations
    # ---------------------------------------------------------
    recommendations = recommend_for_skills(
        missing_skills,
        app.state.courses,
    )

    # ---------------------------------------------------------
    # Build Response Objects
    # ---------------------------------------------------------
    experience_data = {
        "candidate_years": candidate_years,
        "required_years": required_years,
        "score": experience_score_pct,
    }

    education_data = {
        "candidate_level": candidate_education,
        "required_level": required_education,
        "score": education_score_pct,
    }

    certification_data = {
        "candidate": candidate_certifications,
        "required": required_certifications,
        "score": certification_score_pct,
    }

    summary = build_summary(
        ats_score,
        semantic_similarity_score,
        matching_skills,
        missing_skills,
        experience_data,
        education_data,
        certification_data,
    )

    # ---------------------------------------------------------
    # Save Latest Report
    # ---------------------------------------------------------
    app.state.latest_report = {
        "ats_score": ats_score,
        "semantic_similarity": semantic_similarity_score,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "experience": experience_data,
        "education": education_data,
        "certifications": certification_data,
        "recommendations": recommendations,
        "compatibility": summary["compatibility"],
        "resume_filename": sanitize_filename(resume_filename) if resume_filename else None,
    }

    # ---------------------------------------------------------
    # Return API Response
    # ---------------------------------------------------------
    return {
        "ats_score": ats_score,
        "score_percent": ats_score,
        "semantic_similarity": semantic_similarity_score,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "experience": experience_data,
        "education": education_data,
        "certifications": certification_data,
        "recommendations": recommendations,
        "summary": summary,
        "skill_score": skill_score_pct,
        "experience_score": experience_score_pct,
        "education_score": education_score_pct,
        "certification_score": certification_score_pct,
        "compatibility": summary["compatibility"],
        "resume_filename": sanitize_filename(resume_filename) if resume_filename else None,
    }

# ---------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------
@app.on_event("startup")
def startup_event():

    print("===================================")
    print("Starting AI Resume Matcher")
    print("===================================")

    load_app_state()

    print("Skills Loaded :", len(app.state.skills))
    print("Courses Loaded:", len(app.state.courses))
    print("===================================")

# ---------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )

@app.post("/analyze")
async def analyze(
    resume_file: UploadFile | None = File(None),
    job_description: str | None = Form(None),
) -> JSONResponse:
    try:
        if resume_file is None or not resume_file.filename:
            return json_error("Please upload a resume PDF.")

        if not job_description or not job_description.strip():
            return json_error("Please paste a Job Description.")

        print("Resume uploaded")
        filename = resume_file.filename.lower()
        if not filename.endswith(".pdf") and resume_file.content_type not in {
            "application/pdf",
            "application/x-pdf",
        }:
            return json_error("Invalid PDF file.")

        saved_path = save_upload_file(resume_file)
        try:
            file_bytes = saved_path.read_bytes()
            result = perform_analysis(file_bytes, job_description, resume_file.filename)
        finally:
            try:
                resume_file.file.close()
            except Exception:
                pass
            try:
                if saved_path.exists():
                    saved_path.unlink()
            except Exception:
                pass

        return JSONResponse(content=result)
    except ValueError as exc:
        return json_error(str(exc))
    except HTTPException as exc:
        return json_error(exc.detail, status_code=exc.status_code)
    except Exception as exc:
        return json_error(f"Analysis failed: {exc}", status_code=500)


@app.get("/download-report", response_model=None)
async def download_report():
    try:
        report_data = app.state.latest_report
        if not report_data:
            return json_error("No analysis report available. Please analyze a resume first.", status_code=404)

        pdf_bytes = generate_pdf_report(report_data)
        buffer = io.BytesIO(pdf_bytes)
        headers = {
            "Content-Disposition": 'attachment; filename="resume_match_report.pdf"',
        }
        return StreamingResponse(buffer, media_type="application/pdf", headers=headers)
    except Exception as exc:
        return json_error(f"Unable to generate report: {exc}", status_code=500)

@app.get("/download-json")
async def download_json():

    if app.state.latest_report is None:
        return json_error(
            "No report available.",
            status_code=404,
        )

    return JSONResponse(
        content=app.state.latest_report,
        headers={
            "Content-Disposition":
            'attachment; filename="resume_match_report.json"'
        },
    )