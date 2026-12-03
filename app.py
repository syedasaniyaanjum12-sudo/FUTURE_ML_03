import re
import html
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Resume Screening System", page_icon="📄", layout="wide")

# Transparent, editable starter taxonomy. Extend this list for your target industry.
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
SKILL_TAXONOMY = sorted(set(SKILL_TAXONOMY), key=len, reverse=True)

def clean_text(value):
    """Normalize unstructured text while preserving useful technical tokens."""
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

def extract_skills(text, taxonomy=SKILL_TAXONOMY):
    """Dictionary/phrase matching with word boundaries; easy to audit and extend."""
    normalized = f" {clean_text(text)} "
    found = []
    for skill in taxonomy:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, normalized):
            found.append(skill)
    return sorted(set(found))

def load_jobs(uploaded_file):
    if uploaded_file is not None:
        jobs = pd.read_csv(uploaded_file)
    else:
        default_path = Path(__file__).parent / "monster_com-job_sample(in).csv"
        if not default_path.exists():
            return pd.DataFrame()
        jobs = pd.read_csv(default_path)
    jobs.columns = [str(c).strip().lower() for c in jobs.columns]
    if "job_description" not in jobs.columns:
        st.error("The job-postings CSV must contain a 'job_description' column.")
        return pd.DataFrame()
    if "job_title" not in jobs.columns:
        jobs["job_title"] = "Untitled role"
    for col in ["organization", "location", "sector"]:
        if col not in jobs.columns:
            jobs[col] = ""
    jobs["job_description"] = jobs["job_description"].fillna("").astype(str)
    jobs["job_title"] = jobs["job_title"].fillna("Untitled role").astype(str)
    jobs = jobs[jobs["job_description"].str.strip().ne("")].copy()
    return jobs.reset_index(drop=True)

def score_candidates(resumes, job_text, must_have, weights):
    """Hybrid decision-support score: TF-IDF similarity + skill coverage."""
    job_clean = clean_text(job_text)
    resume_clean = resumes["resume_text"].fillna("").map(clean_text).tolist()
    corpus = [job_clean] + resume_clean
    if not any(corpus):
        return pd.DataFrame()

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english",
                                 max_features=30000, sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform(corpus)
        similarities = cosine_similarity(matrix[1:], matrix[0]).ravel()
    except ValueError:
        similarities = np.zeros(len(resumes))

    job_skills = set(extract_skills(job_text))
    required = set(must_have) if must_have else set()
    if not required:
        required = job_skills

    rows = []
    for i, (_, candidate) in enumerate(resumes.iterrows()):
        candidate_skills = set(extract_skills(candidate["resume_text"]))
        matched = sorted(candidate_skills & job_skills)
        missing = sorted(job_skills - candidate_skills)
        required_matched = sorted(candidate_skills & required)
        skill_coverage = (len(required_matched) / len(required)) if required else 0.0
        similarity = float(similarities[i])
        score = 100 * (weights["similarity"] * similarity +
                       weights["skills"] * skill_coverage)
        rows.append({
            "candidate_name": str(candidate.get("candidate_name", f"Candidate {i+1}")),
            "score": round(score, 1),
            "similarity": round(similarity * 100, 1),
            "skill_coverage": round(skill_coverage * 100, 1),
            "matched_skills": ", ".join(matched) if matched else "None detected",
            "missing_skills": ", ".join(missing) if missing else "None detected",
            "matched_count": len(matched),
            "resume_text": candidate["resume_text"]
        })
    return pd.DataFrame(rows).sort_values(
        ["score", "matched_count"], ascending=False
    ).reset_index(drop=True)

st.title("📄 Resume / Candidate Screening System")
st.caption("Explainable NLP decision support — not an automated hiring decision.")

with st.sidebar:
    st.header("1. Job postings")
    jobs_file = st.file_uploader("Upload job-postings CSV (optional)", type=["csv"])
    jobs = load_jobs(jobs_file)
    selected_job_text = ""
    selected_job_title = ""
    if not jobs.empty:
        job_labels = [
            f"{i}: {row['job_title'][:90]} | {str(row.get('organization', ''))[:35]}"
            for i, row in jobs.iterrows()
        ]
        selected_label = st.selectbox("Choose a role from the Monster dataset", job_labels)
        selected_index = int(selected_label.split(":")[0])
        selected_job = jobs.iloc[selected_index]
        selected_job_title = selected_job["job_title"]
        selected_job_text = selected_job["job_description"]
        st.caption(f"Dataset contains {len(jobs):,} usable job postings.")
    else:
        st.info("Upload the supplied Monster CSV, or paste a job description below.")

    st.divider()
    st.header("2. Scoring weights")
    similarity_weight = st.slider("Text similarity weight", 0, 100, 55)
    skill_weight = 100 - similarity_weight
    st.caption(f"Skill coverage weight: {skill_weight}%")
    st.caption("Weights always total 100%.")

st.subheader("Job description")
default_jd = selected_job_text
job_text = st.text_area(
    "Review or edit the selected job description",
    value=default_jd,
    height=220,
    placeholder="Paste the complete job description here..."
)
if selected_job_title:
    st.caption(f"Selected role: **{selected_job_title}**")

job_skills = extract_skills(job_text)
left, right = st.columns([2, 1])
with left:
    st.markdown("**Skills detected in the job description**")
    if job_skills:
        st.write(" · ".join(job_skills))
    else:
        st.warning("No skills were detected from the current starter taxonomy. Add domain-specific skills or edit the taxonomy in app.py.")
with right:
    st.metric("Detected job skills", len(job_skills))

st.subheader("Required skills")
must_have = st.multiselect(
    "Select the skills that are essential for this role (optional)",
    options=job_skills,
    default=job_skills
)
st.caption("Selected skills receive equal weight in the skill-coverage component. This is an editable rule, not a learned judgement.")

st.subheader("Candidate resumes")
resume_file = st.file_uploader("Upload candidate CSV", type=["csv"], key="resumes")
st.caption("Required columns: candidate_name, resume_text. One row per candidate.")
resumes = pd.DataFrame(columns=["candidate_name", "resume_text"])
if resume_file is not None:
    try:
        resumes = pd.read_csv(resume_file)
        resumes.columns = [str(c).strip().lower() for c in resumes.columns]
        if "resume_text" not in resumes.columns:
            st.error("Candidate CSV needs a 'resume_text' column.")
            resumes = pd.DataFrame(columns=["candidate_name", "resume_text"])
        else:
            if "candidate_name" not in resumes.columns:
                resumes["candidate_name"] = [f"Candidate {i+1}" for i in range(len(resumes))]
            resumes["resume_text"] = resumes["resume_text"].fillna("").astype(str)
            resumes["candidate_name"] = resumes["candidate_name"].fillna("Unnamed").astype(str)
    except Exception as exc:
        st.error(f"Could not read candidate CSV: {exc}")

with st.expander("Or add candidates manually"):
    manual_text = st.text_area(
        "One candidate per block. Format each block as NAME: followed by resume text.",
        height=150,
        placeholder="NAME: Asha\nPython, SQL and Power BI experience...\n\nNAME: Ravi\nJava and project management experience..."
    )
    if manual_text.strip():
        blocks = re.split(r"\n\s*\n", manual_text.strip())
        manual_rows = []
        for i, block in enumerate(blocks):
            first, sep, rest = block.partition("\n")
            if first.lower().startswith("name:"):
                name = first.split(":", 1)[1].strip() or f"Candidate {i+1}"
                body = rest if sep else ""
            else:
                name, body = f"Candidate {i+1}", block
            if body.strip():
                manual_rows.append({"candidate_name": name, "resume_text": body.strip()})
        if manual_rows:
            resumes = pd.concat([resumes, pd.DataFrame(manual_rows)], ignore_index=True)

st.divider()
if st.button("🔎 Screen and rank candidates", type="primary", use_container_width=True):
    if not job_text.strip():
        st.error("Please select or paste a job description.")
    elif resumes.empty:
        st.error("Please upload a candidate CSV or add candidates manually.")
    else:
        results = score_candidates(
            resumes, job_text, must_have,
            {"similarity": similarity_weight / 100, "skills": skill_weight / 100}
        )
        st.session_state["screening_results"] = results
        st.session_state["screening_role"] = selected_job_title or "Custom role"
        st.session_state["screening_job_skills"] = job_skills

if "screening_results" in st.session_state:
    results = st.session_state["screening_results"]
    st.header("Screening results")
    st.caption(f"Role: {st.session_state.get('screening_role', 'Custom role')} · "
               f"{len(results)} candidates screened")
    if results.empty:
        st.warning("No usable candidate text was found.")
    else:
        top = results.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Candidates screened", len(results))
        b.metric("Highest score", f"{top['score']:.1f}/100")
        c.metric("Top-ranked candidate", top["candidate_name"])
        st.markdown("**Candidate ranking**")
        display = results[["candidate_name", "score", "similarity", "skill_coverage",
                           "matched_count", "matched_skills", "missing_skills"]].copy()
        display.columns = ["Candidate", "Overall score", "Text similarity (%)",
                           "Required skill coverage (%)", "Matched skill count",
                           "Matched skills", "Potential skill gaps"]
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.bar_chart(results.set_index("candidate_name")[["score", "similarity", "skill_coverage"]])
        st.download_button(
            "⬇️ Download ranking as CSV",
            data=results.drop(columns=["resume_text"]).to_csv(index=False).encode("utf-8"),
            file_name="candidate_screening_results.csv",
            mime="text/csv"
        )
        st.subheader("Candidate-by-candidate explanation")
        for rank, row in results.iterrows():
            with st.expander(f"#{rank+1} {row['candidate_name']} — {row['score']}/100"):
                x, y, z = st.columns(3)
                x.metric("Overall score", f"{row['score']}/100")
                y.metric("Text similarity", f"{row['similarity']}%")
                z.metric("Skill coverage", f"{row['skill_coverage']}%")
                st.markdown(f"**Detected matching skills:** {row['matched_skills']}")
                st.markdown(f"**Potential skill gaps:** {row['missing_skills']}")
                st.write("**How to interpret:** The score combines TF-IDF text similarity and detected skill coverage using the weights selected in the sidebar. A missing skill means it was not detected in the submitted text; it does not prove the candidate lacks that skill.")

st.divider()
st.subheader("How the score works")
st.latex(r"\text{Score} = 100 \times (w_t \times \text{TF-IDF similarity} + w_s \times \text{skill coverage})")
st.markdown(
    "- **Text similarity:** compares the vocabulary and phrases in the resume with the job description using TF-IDF and cosine similarity.\n"
    "- **Skill coverage:** proportion of selected required skills detected in the resume.\n"
    "- **Skill gaps:** required/job skills not detected in the resume text.\n"
    "- **Ranking:** sorts candidates by the combined score; it is a prioritization aid, not a hiring verdict."
)
st.warning(
    "**Responsible use:** Do not use this score as the sole basis for hiring, rejection, or interview decisions. "
    "Resume wording, parsing errors, career breaks, disability-related information, names, age, gender, race, "
    "and other protected or irrelevant characteristics must not be used to rank candidates. "
    "Review original resumes, validate skills with structured assessments, and audit the system for disparate impact."
)
