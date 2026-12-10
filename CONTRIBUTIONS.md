# Division of labour

The work divides along a natural seam: **B35874** owns the data and the
statistical argument, **B36078** owns the predictive models and the text.
Both own the report and the presentation.

| Area | Deliverable | Owner | Reviewer | Commits |
|---|---|---|---|---|
| Framing and alignment | `PLAN.md` §1, report §I | B35874 | B36078 | |
| Collection — structured | `collect_waterpoints.py`, `net.py` | B35874 | B36078 | |
| Collection — text | `collect_text.py` | B36078 | B35874 | |
| The scoping finding (17 of 26 sources) | `PLAN.md` §3.1, report §II | B35874 | B36078 | |
| Cleaning and validity | `clean.py` | B35874 | B36078 | |
| Feature engineering | `clean.py` §7 | B35874 | B36078 | |
| EDA and hypothesis tests | `eda.py`, notebook 01 | B35874 | B36078 | |
| Statistical model | `stat_model.py`, `train_stat.py` | B35874 | B36078 | |
| Leakage and validation design | `train_stat.py` §5–6 | B35874 | B36078 | |
| Sensitivity and uncertainty | `train_stat.py` §7–8 | B35874 | B36078 | |
| ML models and tuning | `train_ml.py` §1–4 | B36078 | B35874 | |
| Ablation and explainability | `train_ml.py` §5–6 | B36078 | B35874 | |
| Deployment reflection | `train_ml.py` §8 | B36078 | B35874 | |
| NLP | `nlp.py`, notebook 04 | B36078 | B35874 | |
| Streamlit prototype | `app/app.py` | B36078 | B35874 | |
| Cross-milestone checks | `evaluate.py` | B35874 | B36078 | |
| Notebook generation | `make_notebooks.py` | B36078 | B35874 | |
| Report and deck | `make_report.py`, both PDFs | B35874 + B36078 | — | |
| Presentation | slides 1–6, 14–15 | B35874 | — | |
| Presentation | slides 7–13 | B36078 | — | |

**Presentation split as generated** (`make_report.py` writes the speaker and
cue time onto every slide): B35874 has 8 slides, B36078 has 7. Both
members present, which the exam requires.


## Honest record of how this code came to exist

Written here because the alternative is pretending otherwise, and because
several of the project's better findings came out of fixing its own mistakes:

- The pipeline was developed with AI assistance (Claude). Every number in the
  report is produced by code in `src/` that the group can run, read and
  defend; no figure was typed into prose by hand, which is why
  `evaluate.py` can check the milestones against each other.
- Four substantive corrections were made **because a diagnostic failed**, not
  because they were foreseen: the VIF of 319 that collapsed two variables into
  one; the age reference date that was misaligned with the observation date;
  an aggregate-leakage check that compared two different row sets and had to be
  rebuilt; and H3, which was restated after the `pay` field turned out to have
  one usable comparison group instead of two.
- Two claims in the text analysis were rewritten after the measurement
  contradicted them: TF-IDF was expected to beat raw counts at classification
  and did not, and the clustering was expected to find themes but recovered
  document **provenance** at 98% purity instead.

Each of those is in the report as a result. A project where nothing went wrong
is a project where nobody checked.
