# Resume / Candidate Screening System

A practical, explainable NLP decision-support project built with Python and Streamlit.

## Dataset supplied

The provided `monster_com-job_sample(in).csv` contains 22,000 job postings and 14 columns. It is a **job-postings dataset**, not a resume dataset. The app uses its `job_title`, `job_description`, `organization`, `location`, and `sector` fields to select a role. Candidate resumes are supplied separately.

## Features

- Text cleaning and normalization
- Dictionary/phrase-based skill extraction
- Job-description skill parsing
- TF-IDF unigram/bigram representation
- Cosine similarity between each resume and the job description
- Weighted skill-coverage score
- Candidate ranking
- Matched-skill and potential-skill-gap explanations
- Candidate comparison chart and CSV export
- Editable required skills and scoring weights

## Project structure

```
resume_screening_system/
├── app.py
├── requirements.txt
├── README.md
├── monster_com-job_sample(in).csv
└── sample_candidates.csv
```

## Setup

Python 3.9+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. Select a job from the Monster dataset, review its description, upload `sample_candidates.csv` or your own candidate CSV, then click **Screen and rank candidates**.

## Candidate CSV format

Your candidate CSV must have these columns:

| candidate_name | resume_text |
|---|---|
| Asha | Python, SQL, data analysis... |
| Ravi | Java, APIs, project management... |

One row represents one candidate. The app also supports manually pasted candidate text.

## Scoring methodology

Let `S` be TF-IDF cosine similarity and `C` be required-skill coverage.

`Score = 100 × (w_text × S + w_skills × C)`

The default weights are 55% text similarity and 45% skill coverage. The user can change the weights in the sidebar. The weights always total 100%.

Required-skill coverage is:

`C = number of selected required skills detected in resume / number of selected required skills`

If no required skills are selected, the app uses all skills detected in the job description. Skill matching uses a transparent, editable phrase dictionary in `app.py`; it is not a complete understanding of a person's abilities.

## Important limitations

1. The provided dataset contains job ads, not resumes. Candidate resume data must be provided separately.
2. Skill extraction uses a starter taxonomy and phrase matching. Add synonyms, abbreviations, and domain-specific terms for your use case.
3. TF-IDF is lexical similarity, not semantic understanding. A resume may describe equivalent experience using different wording.
4. Scores depend on resume length, formatting, taxonomy coverage, selected required skills, and chosen weights.
5. A skill gap means the skill was not detected in the submitted text; it does not prove the candidate lacks it.
6. Do not use the score as an automatic hiring/rejection decision. Human review, structured interviews, job-related assessments, accessibility, privacy, and bias audits are required.

## Suggested extensions

- Add synonym normalization (e.g. NLP ↔ natural language processing).
- Add spaCy named-entity/rule-based extraction or a validated domain-specific skill ontology.
- Add sentence-transformer embeddings for semantic similarity and compare them with TF-IDF.
- Extract years of relevant experience only where explicitly stated and validate manually.
- Add unit tests, model monitoring, score calibration, and subgroup fairness audits where lawful and appropriate.
