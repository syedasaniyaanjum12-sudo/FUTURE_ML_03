
import re
import html
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Resume Screening System",
    page_icon="📄",
    layout="wide"
)


# 1. SKILL TAXONOMY

SKILL_TAXONOMY = [
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "r",
    "machine learning", "deep learning", "natural language processing", "nlp",
    "data analysis", "data analytics", "data visualization", "statistics",
    "excel", "power bi", "tableau", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "keras", "opencv", "spacy", "nltk",
    "aws", "azure", "google cloud", "docker", "kubernetes", "git",
    "linux", "rest api", "api", "html", "css", "react", "node.js",
    "communication", "leadership", "project management", "agile", "scrum",
    "problem solving", "critical thinking", "teamwork", "sales",
    "marketing", "seo", "content writing", "customer service",
    "recruitment", "talent acquisition", "training", "coaching",
    "financial analysis", "accounting", "budgeting", "forecasting",
    "quality assurance", "testing", "automation", "manufacturing",
    "gmp", "iso", "regulatory compliance", "learning management system",
    "microsoft office", "powerpoint", "word", "communication skills",
    "business development", "journalism", "editing", "reporting",
    "research", "data engineering", "etl", "spark", "hadoop",
    "database management", "mongodb", "postgresql", "mysql"
]

SKILL_TAXONOMY = sorted(
    set(SKILL_TAXONOMY),
    key=len,
    reverse=True
)


# 2. TEXT CLEANING

def clean_text(value):
    if pd.isna(value):
        return ""

    text = str(value).lower()
    text = html.unescape(text)
    text = text.replace("\u00a0", " ").replace("\u2019", "'")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"[^a-z0-9+#./\s'-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# 3. SKILL EXTRACTION

def extract_skills(text, taxonomy=SKILL_TAXONOMY):

    normalized = f" {clean_text(text)} "
    found = []

    for skill in taxonomy:
        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(skill)
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, normalized):
            found.append(skill)

    return sorted(set(found))


# 4. LOAD JOB DESCRIPTION DATASET

def load_jobs(uploaded_file):

    if uploaded_file is not None:
        jobs = pd.read_csv(uploaded_file)

    else:
        default_path = (
            Path(__file__).parent /
            "monster_com-job_sample(in).csv"
        )

        if not default_path.exists():
            return pd.DataFrame()

        jobs = pd.read_csv(default_path)

    jobs.columns = [
        str(c).strip().lower()
        for c in jobs.columns
    ]

    if "job_description" not in jobs.columns:
        st.error(
            "Job CSV must contain a job_description column."
        )
        return pd.DataFrame()

    if "job_title" not in jobs.columns:
        jobs["job_title"] = "Untitled role"

    for col in ["organization", "location", "sector"]:
        if col not in jobs.columns:
            jobs[col] = ""

    jobs["job_description"] = (
        jobs["job_description"].fillna("").astype(str)
    )

    jobs["job_title"] = (
        jobs["job_title"].fillna("Untitled role").astype(str)
    )

    jobs = jobs[
        jobs["job_description"].str.strip().ne("")
    ].copy()

    return jobs.reset_index(drop=True)


# 5. EXTRACT TEXT FROM PDF RESUMES

def extract_pdf_text(uploaded_pdf):

    reader = PdfReader(uploaded_pdf)

    if reader.is_encrypted:
        raise ValueError("This PDF is password protected.")

    extracted_text = ""

    for page in reader.pages:
        extracted_text += (page.extract_text() or "") + "\n"

    return extracted_text.strip()


# 6. CANDIDATE SCORING

def score_candidates(resumes, job_text, must_have, weights):

    job_clean = clean_text(job_text)

    resume_clean = (
        resumes["resume_text"]
        .fillna("")
        .map(clean_text)
        .tolist()
    )

    corpus = [job_clean] + resume_clean

    if not any(corpus):
        return pd.DataFrame()

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        max_features=30000,
        sublinear_tf=True
    )

    try:
        matrix = vectorizer.fit_transform(corpus)

        similarities = cosine_similarity(
            matrix[1:],
            matrix[0]
        ).ravel()

    except ValueError:
        similarities = np.zeros(len(resumes))

    job_skills = set(extract_skills(job_text))

    required = set(must_have) if must_have else job_skills

    rows = []

    for i, (_, candidate) in enumerate(resumes.iterrows()):

        candidate_skills = set(
            extract_skills(candidate["resume_text"])
        )

        matched = sorted(candidate_skills & job_skills)

        missing = sorted(job_skills - candidate_skills)

        required_matched = sorted(
            candidate_skills & required
        )

        skill_coverage = (
            len(required_matched) / len(required)
            if required else 0.0
        )

        similarity = float(similarities[i])

        score = 100 * (
            weights["similarity"] * similarity
            + weights["skills"] * skill_coverage
        )

        rows.append({
            "candidate_name": str(
                candidate["candidate_name"]
            ),
            "score": round(score, 1),
            "similarity": round(similarity * 100, 1),
            "skill_coverage": round(skill_coverage * 100, 1),
            "matched_skills": (
                ", ".join(matched)
                if matched else "None detected"
            ),
            "missing_skills": (
                ", ".join(missing)
                if missing else "None detected"
            ),
            "matched_count": len(matched),
            "resume_text": candidate["resume_text"]
        })

    return pd.DataFrame(rows).sort_values(
        ["score", "matched_count"],
        ascending=False
    ).reset_index(drop=True)


# 7. STREAMLIT DASHBOARD

st.title("📄 Resume / Candidate Screening System")

st.caption(
    "Explainable NLP decision support — "
    "not an automated hiring decision."
)


# SIDEBAR

with st.sidebar:

    st.header("1. Job postings")

    jobs_file = st.file_uploader(
        "Upload job-postings CSV (optional)",
        type=["csv"]
    )

    jobs = load_jobs(jobs_file)

    selected_job_text = ""
    selected_job_title = ""

    if not jobs.empty:

        job_labels = [
            f"{i}: {row['job_title'][:90]} | "
            f"{str(row.get('organization', ''))[:35]}"
            for i, row in jobs.iterrows()
        ]

        selected_label = st.selectbox(
            "Choose a role from the Monster dataset",
            job_labels
        )

        selected_index = int(
            selected_label.split(":")[0]
        )

        selected_job = jobs.iloc[selected_index]

        selected_job_title = selected_job["job_title"]
        selected_job_text = selected_job["job_description"]

        st.caption(
            f"Dataset contains {len(jobs):,} usable job postings."
        )

    else:
        st.info(
            "Upload the Monster CSV or paste a job description below."
        )

    st.divider()

    st.header("2. Scoring weights")

    similarity_weight = st.slider(
        "Text similarity weight",
        0, 100, 55
    )

    skill_weight = 100 - similarity_weight

    st.caption(f"Skill coverage weight: {skill_weight}%")
    st.caption("Weights always total 100%.")


# JOB DESCRIPTION

st.subheader("Job description")

job_text = st.text_area(
    "Review or edit the selected job description",
    value=selected_job_text,
    height=220,
    placeholder="Paste the complete job description here..."
)

if selected_job_title:
    st.caption(f"Selected role: {selected_job_title}")


# JOB SKILLS

job_skills = extract_skills(job_text)

left, right = st.columns([2, 1])

with left:

    st.markdown("**Skills detected in the job description**")

    if job_skills:
        st.write(" · ".join(job_skills))

    else:
        st.warning(
            "No skills detected. Add domain-specific skills "
            "to the taxonomy in app.py."
        )

with right:
    st.metric("Detected job skills", len(job_skills))


# REQUIRED SKILLS

st.subheader("Required skills")

must_have = st.multiselect(
    "Select the skills essential for this role",
    options=job_skills,
    default=job_skills
)

st.caption(
    "Selected skills receive equal weight in the skill-coverage score."
)


# 8. PDF RESUME UPLOAD

st.subheader("Candidate resumes")

st.write(
    "Upload one or multiple candidate resumes in PDF format."
)

resume_files = st.file_uploader(
    "Choose PDF resume files",
    type=["pdf"],
    accept_multiple_files=True,
    key="pdf_resumes"
)

st.caption(
    "Supported format: PDF. Each PDF represents one candidate."
)

resumes = pd.DataFrame(
    columns=["candidate_name", "resume_text"]
)

if resume_files:

    resume_rows = []

    for pdf_file in resume_files:

        try:

            extracted_text = extract_pdf_text(pdf_file)

            if extracted_text.strip():

                candidate_name = Path(
                    pdf_file.name
                ).stem

                resume_rows.append({
                    "candidate_name": candidate_name,
                    "resume_text": extracted_text
                })

                st.success(
                    f"Successfully extracted: {pdf_file.name}"
                )

            else:

                st.warning(
                    f"No readable text found in {pdf_file.name}. "
                    "This may be a scanned PDF and require OCR."
                )

        except Exception as exc:

            st.error(
                f"Could not read {pdf_file.name}: {exc}"
            )

    if resume_rows:

        resumes = pd.DataFrame(resume_rows)

        st.success(
            f"Total readable resumes: {len(resumes)}"
        )


# OPTIONAL MANUAL CANDIDATE ENTRY

with st.expander("Or add candidates manually"):

    manual_text = st.text_area(
        "One candidate per block. Use NAME: before each resume.",
        height=150,
        placeholder=(
            "NAME: Asha\n"
            "Python, SQL and Power BI experience...\n\n"
            "NAME: Ravi\n"
            "Java and project management experience..."
        )
    )

    if manual_text.strip():

        blocks = re.split(
            r"\n\s*\n",
            manual_text.strip()
        )

        manual_rows = []

        for i, block in enumerate(blocks):

            first, sep, rest = block.partition("\n")

            if first.lower().startswith("name:"):

                name = (
                    first.split(":", 1)[1].strip()
                    or f"Candidate {i+1}"
                )

                body = rest if sep else ""

            else:

                name = f"Candidate {i+1}"
                body = block

            if body.strip():

                manual_rows.append({
                    "candidate_name": name,
                    "resume_text": body.strip()
                })

        if manual_rows:

            resumes = pd.concat(
                [resumes, pd.DataFrame(manual_rows)],
                ignore_index=True
            )


# 9. SCREEN AND RANK CANDIDATES

st.divider()

if st.button(
    "🔎 Screen and rank candidates",
    type="primary",
    use_container_width=True
):

    if not job_text.strip():

        st.error(
            "Please select or paste a job description."
        )

    elif resumes.empty:

        st.error(
            "Please upload PDF resumes or add candidates manually."
        )

    else:

        results = score_candidates(
            resumes,
            job_text,
            must_have,
            {
                "similarity": similarity_weight / 100,
                "skills": skill_weight / 100
            }
        )

        st.session_state["screening_results"] = results

        st.session_state["screening_role"] = (
            selected_job_title or "Custom role"
        )


# 10. DISPLAY RESULTS

if "screening_results" in st.session_state:

    results = st.session_state["screening_results"]

    st.header("Screening results")

    st.caption(
        f"Role: {st.session_state.get('screening_role', 'Custom role')} "
        f"· {len(results)} candidates screened"
    )

    if results.empty:

        st.warning("No usable candidate text was found.")

    else:

        top = results.iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "Candidates screened",
            len(results)
        )

        b.metric(
            "Highest score",
            f"{top['score']:.1f}/100"
        )

        c.metric(
            "Top-ranked candidate",
            top["candidate_name"]
        )

        st.markdown("**Candidate ranking**")

        display = results[
            [
                "candidate_name",
                "score",
                "similarity",
                "skill_coverage",
                "matched_count",
                "matched_skills",
                "missing_skills"
            ]
        ].copy()

        display.columns = [
            "Candidate",
            "Overall score",
            "Text similarity (%)",
            "Required skill coverage (%)",
            "Matched skill count",
            "Matched skills",
            "Potential skill gaps"
        ]

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            results.set_index("candidate_name")[
                ["score", "similarity", "skill_coverage"]
            ]
        )

        st.download_button(
            "⬇️ Download ranking as CSV",
            data=results.drop(
                columns=["resume_text"]
            ).to_csv(index=False).encode("utf-8"),
            file_name="candidate_screening_results.csv",
            mime="text/csv"
        )

        st.subheader("Candidate-by-candidate explanation")

        for rank, row in results.iterrows():

            with st.expander(
                f"#{rank+1} {row['candidate_name']} — {row['score']}/100"
            ):

                x, y, z = st.columns(3)

                x.metric(
                    "Overall score",
                    f"{row['score']}/100"
                )

                y.metric(
                    "Text similarity",
                    f"{row['similarity']}%"
                )

                z.metric(
                    "Skill coverage",
                    f"{row['skill_coverage']}%"
                )

                st.markdown(
                    f"**Detected matching skills:** "
                    f"{row['matched_skills']}"
                )

                st.markdown(
                    f"**Potential skill gaps:** "
                    f"{row['missing_skills']}"
                )

                st.write(
                    "A missing skill means it was not detected "
                    "in the submitted resume text. It does not "
                    "prove that the candidate lacks that skill."
                )


# 11. SCORE EXPLANATION

st.divider()

st.subheader("How the score works")

st.latex(
    r"\text{Score} = 100 \times "
    r"(w_t \times \text{TF-IDF similarity} "
    r"+ w_s \times \text{skill coverage})"
)

st.markdown(
    "- **Text similarity:** Compares resume and job description "
    "using TF-IDF and cosine similarity.\n"
    "- **Skill coverage:** Percentage of selected required skills "
    "detected in the resume.\n"
    "- **Skill gaps:** Job skills not detected in the resume.\n"
    "- **Ranking:** Sorts candidates by their combined score."
)

st.warning(
    "**Responsible use:** Do not use this score as the sole basis "
    "for hiring or rejection. Review original resumes, validate "
    "skills through structured assessments, and audit the system "
    "for unfair outcomes."
)
