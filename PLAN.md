# DSC8203 Data Science Lifecycle — Implementation Plan (Group P)

**Project:** *Which rural water points are broken?* — predicting water point
functionality in Uganda to schedule repair crews.

**Plan status:** both data sources were pulled live on **2026-12-07** and every
number below is measured, not estimated. 


## 0. The three rules that decide the grade

1. **Every output needs a justification cell.** The paper requires, after each
   activity, a markdown cell stating *(a)* why this method rather than the
   alternatives, backed by facts from the data, diagnostics or literature;
   *(b)* what the output demonstrates; *(c)* the deduction for the stakeholder.
   **Outputs without this explanation earn no marks.** No code cell ships
   without it.
2. **Four techniques must stay distinct.** Sensitivity analysis changes the
   **assumptions**; ablation removes **features**; feature importance measures
   **contribution**; explainability describes **how a prediction was formed**.
   Marks are lost for conflating them, so each has its own section and the
   report carries a table of the distinctions.
3. **Format is assessed.** Report 8–12 pages excluding code, Trebuchet MS 12 pt,
   1.5 spacing, justified, IEEE references. Slides ≤ 15, 15 minutes, **both
   members present, and those 15 marks are awarded individually.** Zip named
   `ACCESSNOS_PROGRAM_COURSE&YEAR_COURSE UNIT NAME`.

---

## 1. Problem, stakeholder and alignment

A hand pump that fails in a Ugandan village is not reported by a dashboard; it
is discovered by the women who walk to it. District water offices learn about
failures late, from whoever complains loudest, and they hold a repair budget
that covers a fraction of their points each quarter. The decision is therefore
not *"is this water point working?"* — it is **"of the hundreds of points in
this district, which ones should the crew visit first?"**

**Stakeholder: a District Water Officer** who must build a repair schedule each
planning cycle and defend it to the district council. That choice drives three
design consequences that run through the whole project:

- The officer acts on a **ranked list**, not a probability, so the model is
  judged on **precision and recall at the capacity they actually have**
  (`CREW_CAPACITY_PCT = 10%` of a district's points), not at a default 0.5
  threshold.
- A missed broken point leaves a community without safe water until the next
  survey; a wasted visit costs fuel and a crew-day. Those are **not equal
  costs** (`COST_FALSE_NEGATIVE = 5 × COST_FALSE_POSITIVE`), and the threshold
  is chosen against that ratio and stated.
- The officer must justify the list aloud, so an **interpretable coefficient
  beats an opaque gain**, and the recommendation may well not be the most
  accurate model.

**SDG alignment: SDG 6 (Clean Water and Sanitation), target 6.1**  By 2030, achieve universal and equitable access to safe and affordable drinking water for all.
**target 6.b** Empowering local communities, water users, and local stakeholders to actively shape, govern, and maintain water and sanitation systems.

**National alignment: Uganda's Fourth National Development Plan (NDP IV,
FY2025/26–2029/30 Programme 3.0, objective 1 page 5 )**, under its water, sanitation and natural-resources
programme, whose access and functionality targets depend precisely on keeping
installed assets working rather than on installing more of them.

### Hypotheses, stated before modelling

| | Null **H₀** | Alternative **H₁** |
|---|---|---|
| **H1** | Non-functionality does not differ by **management arrangement** (community water user committee, private operator, government, NGO) | It does differ |
| **H2** | Non-functionality is independent of **water technology** (hand pump, mechanised borehole, tapstand, …) | It is associated with technology |
| **H3** | Non-functionality does not differ between points with a **recorded fee-collecting water committee** and points with no tariff arrangement recorded | Points with a recorded committee are less often broken |

**H3 was restated after measuring the variable, and the restatement is part of
the result.** It was first written as *paying versus non-paying*. The census
cannot test that: `pay` takes two non-missing values, "Water Committee Collects
Fees" (28,601 points) and "No tarrif" (one point, misspelled), with 48,446
blank. There is no does-not-pay group, and the first run of `eda.py` crashed
comparing 28,601 observations against 1. The variable is now named
`fee_committee` for what it observes, and the caveat travels with every number
derived from it: the comparison group mixes *no tariff* with *the surveyor did
not ask*, so part of the gap is water management and part is survey
completeness.

A fourth relationship — **asset age** — is treated as a continuous covariate
rather than a hypothesis, because the direction is not in doubt; what matters
is the *shape*, and whether it is linear in the logit.

---

## 2. Data, measured live on 2026-12-07

### 2.1 Structured — water point observations

| | |
|---|---|
| **Publisher** | Water Point Data Exchange (WPdx), *WPdx+* enriched release |
| **Access route** | Socrata Open Data API, resource id resolved through the catalogue API |
| **Licence** | **CC BY 4.0** — reuse with attribution |
| **Collected** | 2026-12-07 (SHA-256 and UTC timestamp in `data/raw/provenance.json`) |
| **Volume** | **97,285 observations × 29 variables** (exam minima: 4,000 and 8) |
| **Coverage** | 4 regions, 135 districts, 200 district–sub-county pairs, 26 survey sources, report dates 2005–2025 |
| **Keys required** | **None** |

**The resource id is resolved, not hard-coded.** The first id tried,
`jfkt-jmqv`, returned `{"error": true, "code": "dataset.missing"}` — Socrata ids
change when a publisher re-publishes. The collector asks the catalogue API which
datasets the domain currently serves and matches on title, which is why a
marker running this in three weeks still gets data.

### 2.2 Text — WASH literature and project documents

| | |
|---|---|
| **Sources** | World Bank Documents & Reports (WDS API); Europe PMC |
| **Collected** | 2026-12-07 |
| **Volume** | **997 documents** retained (exam minimum 300), median 1,822 characters |
| **Audit** | 1,112 unique collected → 115 dropped as neither Ugandan nor WASH → **997**; 56.8% name Uganda in the stored text (93.9% of the World Bank subset, 40.0% of Europe PMC) |
| **Privacy** | Minimisation at collection: only `doc_id, source, date, title, text`. Residual e-mails, URLs and telephone numbers tokenised; **all four residual counts are zero** |

Two implementation notes worth keeping, because both were failures first:

- The World Bank WDS API serves valid JSON with `Content-Type: text/plain`, so a
  content-type guard rejects a working source. The guard checks the **first
  bytes of the body** for markup instead — which is what an error page actually
  looks like.
- `qterm` behaves as an **AND** over terms, so *"Uganda rural water supply
  functionality handpump"* returns **0** documents while *"Uganda rural water
  supply"* returns **1,266**. Every query in the collector carries its verified
  total in a comment.

### 2.3 The link between the two datasets

The join key is **water technology and management type**, not geography:
measured on the corpus, technology and management terms (hand pump, borehole,
tapstand, water user committee, community management) appear far more often than
Ugandan district names. Part C therefore builds **technology-level** theme
features and states the collinearity caveat openly — such features are constant
within technology and so compete with the technology term already in the model.
**[MEASURE this before relying on it, as the price project learned the hard
way: assert nothing about corpus coverage that has not been counted.]**

---

## 3. The four findings that shaped the design

All four were discovered by measurement rather than by reading documentation,
and each one changed the code. They belong in Part A, not in a limitations
appendix. The first two came out of collection, before any model existed; the
second two came out of running the model and reading its diagnostics, which is
the only reason a diagnostic is worth printing. The second finding changed
shape once the first was acted on, and the corrected version is the stronger
argument.

### 3.1 Most "surveys" in this dataset are repair lists

Failure rate by survey source, for every source with more than 500 rows:

| Source | Rows | Non-functional | Districts | Years |
|---|---:|---:|---:|---|
| **Ministry of Water and Environment, Uganda** | **77,048** | **17.4%** | 134 | 2010–2015 |
| Evidence Action | 5,635 | **100.0%** | 17 | 2012–2015 |
| The Water Trust | 3,580 | 25.9% | 5 | 2022 |
| Water For People | 1,905 | 24.7% | 7 | 2005–2021 |
| C & D | 1,562 | **100.0%** | 11 | 2011–2012 |
| Ugandan Water Project | 1,330 | **100.0%** | 62 | 2016–2023 |
| Lifeline | 879 | **100.0%** | 3 | 2014 |
| OCHA ROSEA | 846 | **100.0%** | 8 | 2010 |
| World Vision | 573 | **100.0%** | 16 | 2013–2014 |

**17 of the 26 sources report exactly 100% non-functional.** They are
not samples of
the water point population; they are registries of points an organisation
identified *for repair*. Pooling them with a census would train the model to
recognise which organisation filed the report — the strongest predictor in the
pooled data would be `source`, and it would be useless in deployment, because a
point the officer wants to rank has no filer.

**Decision: the modelling frame is the Ministry of Water and Environment
census** — 77,048 observations, 134 districts, 17.4% failure, which clears the
exam minimum seventeen-fold. The excluded sources are reported with this table
as a selection-bias finding, and the four plausible-survey sources (The Water
Trust, Water For People, IRC, YouthMappers) are kept for a **sensitivity
variant**, not for the main fit.

### 3.2 The target exists three times, and the copies disagree

`status_id` (3 levels), `status_clean` (6 levels) and `status` (463 free-text
values) all encode functionality. In the **raw download** they contradict each
other on **11,610 rows**, including 8,615 marked `Non-Functional` by
`status_clean` and `Yes` by `status_id`.

**Inside the census frame they agree on every single row** — 13,433 broken
either way, 17.43% either way, zero disagreements. Every contradiction in the
download sits in a source excluded by section 3.1. That is not a loose end
tidied away: it is **independent corroboration of the scoping decision**,
arrived at by a different route. A frame assembled from repair lists cannot
keep its own status fields consistent; the national census can.

The target definition below therefore does not depend on which encoding is
trusted. It is still stated explicitly, because the *level mapping* is a real
decision even when the encodings agree:

**Decision: the target is derived from `status_clean`**, which is granular
enough to separate the stakeholder's decision from a maintenance wish-list:

```
is_broken = 1  if status_clean in {Non-Functional,
                                   Non-Functional dry season,
                                   Abandoned/Decommissioned}
          = 0  if status_clean in {Functional,
                                   Functional needs repair,
                                   Functional not in use}
```

`Functional, needs repair` stays **0**. It is 80% of the Ministry census, and
calling it broken would both flip the class balance and answer a different
question — preventive maintenance, not "is water coming out today".
`status`, `status_id` and `water_point_history` are then **dropped as leakage**,
and the disagreement is reported as a data-quality limitation rather than
hidden by picking whichever encoding gives the nicer number.

---

### 3.3 Technology and source are one variable wearing two hats

The first specification of the GLM used `water_tech_clean` and
`water_source_clean` as separate predictors, which is what the column names
invite. The diagnostics rejected it: **variance inflation factors of 319**,
and a coefficient table reporting an odds ratio of **7.2 [2.8, 18.4]** for
hand pumps offset by **0.24 [0.09, 0.61]** for boreholes — two huge, wide,
opposing estimates standing in for one physical fact. The cross-tab says why:

| technology | implied source | share |
|---|---|---|
| Afridev hand pump | Borehole/Tubewell | 24,530 / 24,572 = **99.8%** |
| Public tapstand | source "Unknown" | 13,772 / 13,880 = **99.2%** |
| Kiosk | source "Unknown" | 817 / 823 = **99.3%** |
| technology "Unknown" | Protected well 62.7% or Rainwater 37.3%, never a borehole | — |

`clean.py` now builds one `supply_type` with five levels from the pair, losing
only the 158 rows (0.21%) whose combination contradicts the pattern. **VIF fell
from 319 to 2.2 and hold-out PR-AUC moved +0.03%** — the fix bought
interpretability, not accuracy, and that is precisely the claim being made. The
superseded parameterisation is refitted in `collinearity_fix()` and kept as a
sensitivity row, so the reader can check the trade rather than take it on
trust.

**Deduction for the stakeholder:** the earlier table would have told a water
officer that hand pumps are seven times more likely to fail. The corrected one
says 1.73× — still the worst supply type, but a number that survives being
quoted.

### 3.4 There is no "functional" water point in this census

The target was defined from `status_clean`, and `status_clean` turns out to
take only three values here:

| level | rows | share |
|---|---|---|
| Functional, needs repair | 61,824 | 80.2% |
| Non-Functional | 13,433 | 17.4% |
| Functional, not in use | 1,791 | 2.3% |

**There is no plain `Functional` level at all.** 97.2% of the points counted as
working were recorded as *needing repair*. So the model does not separate
failure from health; it separates **total failure from degraded-but-working**.
Calling needs-repair broken is not an option either — it would make the target
97.7% positive and leave nothing to predict.

The alternative that *can* be tested is `is_broken_or_unused` (19.8%), which
counts "functional but not in use" as a failure on the grounds that no water is
being drunk. `train_stat.py` refits on it and compares the two **by the only
question the stakeholder has**: would the crew visit the same points? The
rankings correlate **0.993** and the work lists at crew capacity overlap
**84.4%**.

**Deduction for the stakeholder:** the definitional argument does not have to be
won before the model is useful — 84% of Tuesday's visits are the same either
way. But it must be won before a failure rate is quoted to a funder, because
17.4% and 19.8% are different headlines; and the triage list silently
de-prioritises 61,824 points a surveyor had already flagged.

---

## 4. Deliverables → marks map

| # | Milestone | Artefacts assessed | Marks |
|---|---|---|---|
| 1 | Part A: framing, acquisition, cleaning, EDA | NB01, `_raw.csv`, `_text.csv`, `_clean.csv` | 20 |
| 2 | Part B: statistical modelling | NB02, `_Stat_model.pkl` | 20 |
| 3 | Part B: ML + comparison | NB03, `_ML_model.pkl`, `_recommended_model.pkl` | 20 |
| 4 | Part C: NLP + decision support | NB04, `_text.csv`, Streamlit app | 20 |
| 5 | Part C: report, presentation, defence | PDF (5), presentation (**15, individual**), repo | 20 |

Internal budget — Part A `5+4+5+6`; Part B statistical `6+3+3+3+5`; Part B ML
`5+3+3+4+5`; Part C `5+3+3+5+4` then `5+15`.

---

## 5. Technical design

### Part A — cleaning and EDA (NB01, Milestone 1)

Ordered cleaning stages, each logged with a before/after count:

1. **Scope to the census** (§3.1) — before anything else, because every later
   diagnostic computed on the pooled frame would describe a mixture.
2. **Deduplicate.** 711 rows carry the publisher's own `is_duplicate` flag;
   `is_latest` is `True` for every row and therefore carries no information and
   is dropped. Deduplicate on `wpdx_id`, keeping the most recent `report_date`.
3. **Define the target** (§3.2) and record the three-way disagreement.
4. **Validity checks.** `install_year` contains **2040, 2043, 2045 and 2050**
   in the raw download — impossible, so flagged rather than clipped. Measured
   on the census frame the check fires **zero** times, and missing install
   years fall from 12,557 to **4,676**: like the encoding disagreement, the
   impossible dates were an artefact of the excluded sources. The check stays
   in the pipeline, because a check that only fires on bad data is doing its
   job when it reports nothing. Coordinates are coded against Uganda's
   bounding box (**0 outside**) and negative distances rejected (**0 found**).
5. **Missingness as information, not as a defect.** `water_tech_clean` is
   52% present, `pay` 33%, `subjective_quality` 3.5%. The sparse one is
   dropped; the others become explicit `Unknown` categories, because *whether
   a surveyor recorded the tariff* is itself informative and dropping those
   rows would discard two-thirds of the data.
6. **Failed-merge check** on the district-to-region mapping, asserting that no
   row loses its region and that district names survive the join — the exam
   asks for this explicitly.
7. **Feature engineering**, in named groups so the ablation can remove them as
   groups: *age* (years since install, plus a missing-age indicator),
   *technology*, *management and tariff*, *accessibility* (distances to city,
   town, primary and tertiary road, log-transformed), *context* (urban flag,
   spatial cluster size, district failure rate **computed on training districts
   only** — see the leakage register).

EDA: class balance, failure rate by every categorical feature with confidence
intervals, age-versus-failure shape in the logit, spatial failure maps by
district, and the three hypothesis tests — **χ² and Cramér's V** for H1 and H2,
**two-proportion z-test and Fisher's exact** for H3, each repeated **clustered
by district** because 77,048 points in 134 districts are not 77,048 independent
observations. The parametric/non-parametric disagreement the exam requires is
sought between **χ² on the full frame and a permutation test on district-level
rates**, where the sample size falls from 77,048 to 134.

### Part B — statistical model (NB02, Milestone 2)

**Family: binomial GLM with a logit link**, justified on four properties of the
outcome: it is binary; the fitted value must stay in (0, 1), which linear
probability models do not guarantee; `exp(β)` is an **odds ratio**, which is the
only effect measure that transfers across districts with different base rates;
and the variance function `np(1−p)` is the mean–variance relationship of a
binary outcome rather than an assumption imposed on it. A **linear probability
model** is fitted alongside purely to show it predicts probabilities outside
(0, 1) on this data, and **probit** is reported as a sensitivity variant whose
coefficients are not odds ratios.

- **Interaction:** `management × age`. A community committee's performance is
  expected to decay differently from a privately operated point, so the
  seasonal-style question "does the effect of one variable depend on another"
  has a concrete mechanism here. Supported or rejected on three criteria that
  do not share a weakness: likelihood-ratio test, cluster-robust Wald test, and
  AIC.
- **Dependence:** **cluster-robust standard errors by district**. Water points
  in one district share a water table, a maintenance budget, a survey team and
  a water office. The naive-to-robust standard error ratio is reported as a
  number, because that ratio *is* the finding about dependence.
- **Diagnostics:** binned residuals (not raw ones — raw residuals from a binary
  outcome are 1−p or −p by construction, so plotting them shows two curves and
  nothing else), Hosmer–Lemeshow with its sample-size caveat *stated*, VIF, and
  separation checks on sparse categorical levels.
  **Influence is measured at the cluster, not the row.** Cook's distance was
  planned and is the wrong tool here: it asks which of 64,987 rows moved the
  fit, and none can. Each of the ten largest districts is dropped and the model
  refitted instead, because dependence pools influence at the cluster.
- **Uncertainty:** cluster-robust Wald intervals on odds ratios **and** a
  **cluster bootstrap resampling whole districts** rather than rows, with the
  two reported side by side — where they agree, the uncertainty belongs to the
  data rather than to the estimator.
- **Sensitivity — nine variants, and the list changed for stated reasons.**
  Dropped from the plan: the NGO-survey variants, because §3.1 scoped those
  sources out altogether, and "treat `Functional, needs repair` as broken",
  because §3.4 shows it would make the target 97.7% positive. What replaced
  them: age measured from 2026 instead of the survey date; probit; complete
  cases; only rows with a recorded technology; no region effects; clustering at
  sub-county; a harder rare-level floor; without the four largest districts;
  and the two-variable parameterisation §3.3 rejected.
  **The target definition is tested separately and deliberately not in that
  table**, because changing the outcome changes the prevalence and PR-AUC is
  bounded below by prevalence — so the two targets are compared on ranking
  agreement and work-list overlap instead.

**Results as built** (seed 7, 107 training districts, 27 held out):

| Quantity | Value |
|---|---|
| Interaction `management × age` | **retained** — cluster-robust joint Wald p = 1.7×10⁻⁹, AIC −82.7 |
| Private-operator ageing | OR **1.041 [1.024, 1.058]** per year *faster* than a community point |
| Baseline ageing | OR **1.024 [1.020, 1.028]** per year |
| Private management, at mean age | OR **0.334 [0.244, 0.457]** |
| Fee-collecting committee recorded | OR **0.286 [0.240, 0.340]** |
| Cluster-robust SE inflation | **2.96×** the naive SEs (max 6.9×) |
| Residual ICC | 0.024 by district, 0.029 by sub-county |
| Hold-out PR-AUC | **0.3116** against prevalence 0.1702 and "oldest first" 0.2175 |
| Recall at 10% crew capacity | **21.6%** of broken points found, precision 36.3% = **2.13× lift** |
| Cost-optimal threshold (5:1) | **0.185**, saving 30.2% of expected cost against 0.5 |
| Grouped vs random CV | 0.3102 (SD 0.031) vs 0.3230 (SD 0.006) — the wrong splitter is 4.1% optimistic and understates spread **4.9-fold** |
| Availability leakage | survey vintage would lift PR-AUC **+8.3%**, and is barred from the predictive model |
| Aggregate leakage | undefined for **27 of 27** hold-out districts — a stronger reason to omit it than optimism |

The honest headline is the "oldest first" row: a sorted spreadsheet already
gets 0.2175, so the model's contribution is **+43%** on PR-AUC over what the
district can do for free, not the 1.83× over chance.

### Part B — machine learning (NB03, Milestone 3)

Four models, each testing a different assumption rather than padding a count:
**penalised logistic regression** (linear in the logit), **decision tree**
(interpretable non-linear), **random forest** (bagging) and **histogram
gradient boosting** (boosting). All inside scikit-learn pipelines so that
imputation, encoding and scaling refit **inside every fold**.

- **Class imbalance is handled explicitly and compared:** class weights versus
  threshold tuning versus nothing. Resampling the minority class is *rejected
  with a reason* — it distorts the calibration the stakeholder's ranking
  depends on.
- **Metrics the decision actually needs:** **PR-AUC** as the headline because
  the positive class is the 17% minority and ROC-AUC flatters a majority
  baseline; **precision and recall at the 10% crew capacity**; **Brier score
  and calibration** because the officer ranks; ROC-AUC reported for
  comparability. Accuracy is shown once, next to the 82.6% majority-class
  baseline, to demonstrate why it is not used.
- **Feature selection:** one **filter** (mutual information) and one
  **embedded** (`SelectFromModel`), with before/after scores on the same
  hold-out and the operational trade-off stated.
- **Hyperparameter search** on training districts only, with **grouped CV by
  district**, reporting the search space, best parameters, gain and the
  bias–variance reading of the train-versus-validation gap.
- **Ablation by feature group** — age, technology, management, accessibility,
  context — refitting each time; group-wise, not column-wise, because dropping
  one distance column alone lets the correlated ones absorb its signal.
- **Explainability, kept separate from importance:** permutation importance on
  the hold-out, partial dependence for age, and a per-point explanation in the
  prototype so the officer can see *why* a point is ranked high.
- **Final comparison** on the identical hold-out districts against two
  baselines: majority class, and **"oldest first"** — the rule a water office
  would plausibly use without any model. Beating the model-free rule is the
  bar that matters.

### Part C — NLP and decision support (NB04, Milestone 4)

- **Preprocessing:** lower-case, strip markup, tokenise, stop-words **with
  negations retained** (a WASH corpus is full of *not functional*, *no
  improved source*), **lemmatisation over stemming** so theme labels are
  readable in a council meeting, with a before/after passage chosen to contain
  a negation.
- **TF-IDF over Bag of Words, shown rather than asserted — and the
  measurement went against the textbook.** Both representations were fitted to
  the same classification task and **raw counts won**, by 0.017 macro F1. The
  reason is instructive: IDF suppresses exactly the high-frequency repository
  boilerplate (*project*, *percent*, *bank*) that identifies a repository, and
  L2 normalisation discards document length, which differs measurably between
  the sources (median 2,177 characters for Europe PMC against 1,389 for the
  World Bank). So the representation is chosen **per task**: counts classify,
  TF-IDF drives the clustering and the term tables, where the goal is
  distinctive content rather than provenance. Reporting the result that
  contradicts the default choice is the only thing that makes the choice mean
  anything.
- **K-means themes** on an SVD-reduced matrix (Euclidean distance is
  near-meaningless in 5,000 sparse dimensions), with k justified by
  **silhouette** rather than by eye — *"we tried k=5 and the themes looked
  sensible"* is unfalsifiable, because themes always look sensible. Two
  results, both reported: the silhouette is **0.06**, which is weak and is
  described as weak; and the clustering, told nothing about provenance,
  **recovered the repository split at 98% purity**. Provenance, not subject,
  is the dominant axis of variation in this corpus — and anyone shown those two
  clusters without the source composition would have called them two themes.
- **Integration — THIS PART OF THE PLAN WAS ABANDONED, AND THE REASON IS A
  RESULT.** The plan was to merge technology-level theme shares onto the panel,
  refit, and report the change with a paired multi-seed test. A relevance
  audit run *before* any vectoriser killed the premise: only **4.2%** of the
  997 documents name any of the five supply technologies in the structured
  data, and **two of the five — tapstands and kiosks — appear in no document
  at all**. There is nothing to join on and nothing relevant to join. A
  merged theme share would still have produced a number, which is precisely
  why producing one would have been wrong.
  What replaced it are **two tests of the link that were built so they could
  fail**:
  1. *District mentions against district failure rates.* Both corpus and
     census name Ugandan districts, so this is the only quantitative bridge
     available. It **failed**: Spearman ρ = +0.04, p = 0.61. What mentions do
     track is the size of a district's water point stock (ρ = +0.25,
     p = 0.004) — attention follows population and project money, not
     failure. Kampala makes the point by being unusable: 63 documents name it
     and the census holds 4 rural points there.
  2. *Mechanism corroboration.* Keyword vocabularies for each mechanism the
     GLM ranked were **fixed in writing before the counts were run**, so a
     mechanism the model ranked highly could return zero. The sources agree on
     maintenance and management arrangement and **disagree on supply
     technology** — the model's strongest predictor and the literature's
     thinnest subject. That is a gap in the literature, not an error in the
     model, and it is the sharpest recommendation this project can give a
     researcher.
- **Streamlit prototype — a repair triage list, not a probability box:** the
  officer picks a district, sets the crew capacity, and gets a ranked list of
  points with a predicted failure probability, the reasons for each, the
  relevant literature theme, and an explicit statement of expected hits and
  misses at that capacity.

**Part C results as built:**

| Quantity | Value |
|---|---|
| Documents | 997 (Europe PMC 666, World Bank 331), median 1,951 characters |
| Relevance audit | **4.2%** name any supply technology; tapstands and kiosks **0** |
| Vocabulary | 5,123 terms, unigrams + bigrams, min_df 5, max_df 0.6 |
| Negations retained | 35 retained terms contain one |
| Classification (repository) | macro F1 **0.980** raw counts vs 0.963 TF-IDF |
| Clustering | k = 2 by silhouette (**0.061**); **98%** pure by source |
| District mentions vs failure | ρ = **+0.04**, p = **0.61** — no signal |
| District mentions vs stock size | ρ = +0.25, p = 0.004 |
| Text features used in any model | **none**, for the reason above |

### Part C — communication (Milestone 5)

Report and slides generated from the pipeline's JSON output so prose cannot
drift from code; 8–12 pages with a measured page budget; 15 slides split so
that **each member covers a result and a limitation**, with rehearsed answers
to the defence questions.

---

## 6. Validation design and the leakage register

**Hold-out: whole districts, not random rows.** 20% of districts are held out
entirely. A random split would put neighbouring points — same survey team, same
water table, same installation campaign — on both sides, and the score would
answer a question nobody asks. The cost of getting this wrong is **measured**
and reported, exactly as the price project measured its own: fit once with a
random split, once with a district split, and report both.

| Risk | Mechanism | Control |
|---|---|---|
| **Target leakage** | `status`, `status_id`, `water_point_history` are copies of the target | named in `config.LEAKY_COLUMNS`, dropped at source, and an audit **raises** if any column correlates above 0.95 with the target |
| **Export-artefact leakage** | `staleness_score` and `days_since_report` are derived from the report that recorded the status | dropped; they are properties of the export, not of the asset |
| **Availability leakage** | `report_date` is unknown for a point the officer has never surveyed | excluded from the **predictive** model; allowed in the **explanatory** model to control survey vintage, and the distinction is stated |
| **Spatial leakage** | neighbouring points share everything | district-level hold-out and grouped CV |
| **Aggregate leakage** | a district failure-rate feature computed on all data encodes the hold-out's answer | computed **inside the pipeline on training districts only** |
| **Preprocessing leakage** | imputation and scaling fitted on all data | inside the pipeline, refitted per fold |

---

## 7. Build status — 2026-12-07

| | State |
|---|---|
| `src/config.py`, `src/net.py` | built |
| `src/collect_waterpoints.py` | built and run — 97,285 × 29, SHA-256 recorded |
| `src/collect_text.py` | built and run — 997 documents, audit recorded |
| `src/clean.py` | built and run — 77,048 x 38, 17.43% broken, 134 districts; now also builds `age_at_report`, `supply_type` and the alternative target |
| `src/eda.py` | built and run — H1/H2 reject at both levels; H3 restated; 3 of 19 comparisons flip verdict between units of analysis |
| `src/stat_model.py` | built — the GLM in its own module so the pickle loads outside `__main__` |
| `src/train_stat.py` | built and run — interaction retained, SE inflation 2.96×, hold-out PR-AUC 0.3116; VIF 319 → 2.2 after §3.3; 9 sensitivity variants + a separate target-definition test |
| `src/train_ml.py` | built — 4 models, grouped-CV tuning, group ablation, permutation importance + PDP + a local explanation, deployment reflection |
| `src/nlp.py` | built and run — audit first (4.2% relevance), counts beat TF-IDF, clusters recovered provenance at 98%, both link tests reported including the negative one |
| `src/evaluate.py` | built — cross-milestone consistency checks; refits nothing; splits 8 measured claims from 4 reasoned ones |
| `app/app.py` | built — per-district work list, rank-and-band not bare probability, never ranks across districts, states the 2010–2015 vintage on every screen |
| `src/make_notebooks.py` | built — generates **and executes** 4 notebooks; compiles every cell before writing; **fails the build** if any activity lacks its why/what/so-what cell |
| `src/make_report.py` | built and run - **10 pages measured**, 14 slides; every string passes a glyph check, because Trebuchet MS has no arrow and one printed as an empty box |
| `src/make_submission.py` | built - packages the archive, and refuses while any of evaluate.py's ten checks fails, a notebook cell is empty or errored, a `[VERIFY]` remains, or the access numbers are placeholders |
| `README.md`, `CONTRIBUTIONS.md`, `requirements.txt` | written |

**Both policy citations are resolved** against primary sources, with the page
or URL each came from: SDG targets 6.1 and 6.b quoted verbatim from the UN
goal page, and NDP IV paragraph 63 under section 3.6.6, printed page 37 -
"improving maintenance and functionality of WASH facilities", which is this
study's subject stated in the national plan's own words. Neither was written
from memory.

