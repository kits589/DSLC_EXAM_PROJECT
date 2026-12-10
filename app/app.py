"""Repair triage for a District Water Officer - the Part C prototype.

The officer has one repair crew and roughly ten times more water points than
it can visit in a planning cycle, so the app answers one question: given this
district and this crew, which points do they visit this cycle?

Three things it deliberately does not do:

  * It does not show a bare probability as the headline. Calibration was
    measured in Milestone 2 and the worst decile was out by about 5
    percentage points, which is fine for ordering a list and not for telling
    a funder a pump has a 31% chance of being broken. The headline is a rank
    and a band; the number is secondary.
  * It does not rank across districts. Capacity is per district because a
    crew cannot cross a district boundary, and a national ranking would send
    every crew to the worst-off districts. It is also a fairness control:
    districts with sparse survey data cannot lose resources to districts with
    good data.
  * It does not hide that the data is historical. Every status in the census
    was recorded between 2010 and 2015, and the app says so on every screen.

Run:  streamlit run app/app.py
"""

from __future__ import annotations

import json
import pathlib
import pickle
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config                                        # noqa: E402

st.set_page_config(page_title="Water Point Repair Triage",
                   page_icon="◎", layout="wide")

# The two levels of fee_committee as clean.py encodes them, and the words a
# water officer would actually use for them. See the note in `tab_point`.
FEE_LABEL = {"fee_committee": "Committee recorded",
             "no_record": "No committee recorded"}


def fee_label(value):
    return FEE_LABEL.get(value, value)


BAND_EDGES = [0.0, 0.10, 0.20, 0.35, 1.01]
BAND_NAMES = ["Low", "Moderate", "High", "Very high"]


# ---------------------------------------------------------------------------
# loading, cached - a district office laptop should not refit anything
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_points() -> pd.DataFrame:
    frame = pd.read_csv(config.CLEAN_CSV, low_memory=False)
    for column in frame.columns:
        if frame[column].dtype == bool:
            frame[column] = frame[column].astype(float)
    return frame


@st.cache_resource(show_spinner=False)
def load_model():
    """Load whichever model Milestone 3 recommended for deployment.

    Read from disk rather than hard-coded, so re-running train_ml.py changes
    what the app serves. If the ML stage has not been run it falls back to the
    GLM and says so rather than failing to start.
    """
    with open(config.STAT_MODEL_PKL, "rb") as handle:
        glm = pickle.load(handle)
    recommended = {"name": "binomial GLM (Milestone 2)", "use_stat_model": True,
                   "pipeline": None, "columns": None}
    if config.RECOMMENDED_MODEL_PKL.exists():
        try:
            with open(config.RECOMMENDED_MODEL_PKL, "rb") as handle:
                recommended = pickle.load(handle)
        except Exception:
            pass
    return glm, recommended


@st.cache_data(show_spinner=False)
def load_results() -> dict:
    out = {}
    for key, name in (("stat", "stat_results.json"), ("ml", "ml_results.json"),
                      ("nlp", "nlp_results.json"),
                      ("cleaning", "cleaning_report.json")):
        path = config.DATA_PROCESSED / name
        if path.exists():
            out[key] = json.loads(path.read_text(encoding="utf-8"))
    return out


def score(frame: pd.DataFrame, glm, recommended) -> tuple[np.ndarray, dict]:
    """Risk for every row, with a report of anything that had to be coerced."""
    if recommended.get("use_stat_model", True) or recommended.get("pipeline") is None:
        probability, report = glm.predict_proba(frame, report=True)
        return np.asarray(probability), report
    columns = recommended["columns"]
    probability = recommended["pipeline"].predict_proba(frame[columns])[:, 1]
    return np.asarray(probability), {"unseen_levels": {}, "imputed_numeric": {}}


def band(values: np.ndarray) -> pd.Categorical:
    return pd.cut(values, bins=BAND_EDGES, labels=BAND_NAMES, right=False)


# ---------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------
points = load_points()
glm, recommended = load_model()
results = load_results()

st.title("Water Point Repair Triage")
st.caption(
    f"{config.INSTITUTION} · {config.COURSE_CODE} {config.COURSE_UNIT} · "
    f"{config.SEMESTER} · group {config.ACCESS}")

holdout_districts = set(
    results.get("stat", {}).get("split", {}).get("holdout_districts", []))

# -- sidebar ---------------------------------------------------------------
st.sidebar.header("Your district and crew")
districts = sorted(points[config.DISTRICT_COL].unique())
district = st.sidebar.selectbox("District", districts,
                                index=districts.index("Kasese")
                                if "Kasese" in districts else 0)
capacity = st.sidebar.slider(
    "Crew capacity this cycle (% of the district's points)",
    min_value=1.0, max_value=30.0, value=float(config.CREW_CAPACITY_PCT),
    step=1.0,
    help="How many of your points one crew can actually reach. This is what "
         "turns a risk score into a work list.")
show_all = st.sidebar.checkbox("Show every point, not just the work list",
                               value=False)

st.sidebar.divider()
st.sidebar.subheader("What you are looking at")
st.sidebar.write(f"**Model served:** {recommended.get('name', 'binomial GLM')}")
if results.get("ml"):
    rule = results["ml"]["final_comparison"]["decision_rule"]
    st.sidebar.caption(f"Chosen by the rule: {rule}")
else:
    st.sidebar.caption("Milestone 3 has not been run; serving the GLM.")

subset = points[points[config.DISTRICT_COL] == district].copy()
probability, coercion = score(subset, glm, recommended)
subset["risk"] = probability
subset["band"] = band(probability)
subset = subset.sort_values("risk", ascending=False).reset_index(drop=True)
subset.insert(0, "rank", np.arange(1, len(subset) + 1))
k = max(1, int(np.ceil(len(subset) * capacity / 100)))
subset["on_work_list"] = subset["rank"] <= k

# -- the honest banner, on every screen ------------------------------------
st.warning(
    "**This is a prioritisation prior, not a live status feed.** Every status "
    "in this census was recorded between 2010-03-31 and 2015-03-13, so the "
    "ranking reflects what makes a water point *likely* to fail, not what is "
    "broken today. Use it to order inspections; replace it with your own "
    "inspection results as they arrive.")

if district in holdout_districts:
    st.info(
        f"**{district} was held out of training.** Every score you see here "
        f"was produced for a district the model had never seen, which is the "
        f"honest case. Districts used in training will look slightly better "
        f"than they would in reality.")

# -- headline --------------------------------------------------------------
left, middle, right, far = st.columns(4)
left.metric("Water points in district", f"{len(subset):,}")
middle.metric("Crew can visit", f"{k:,}", f"{capacity:.0f}% of the district")
flagged = int((subset["band"].isin(["High", "Very high"])).sum())
right.metric("Rated High or Very high", f"{flagged:,}")
if results.get("stat"):
    operating = results["stat"]["evaluation"]["capacity_operating_point"]
    far.metric("Expected hit rate", f"{operating['precision_pct']:.0f}%",
               help="Precision measured on held-out districts at 10% capacity. "
                    "Of every 10 points the crew visits from the top of this "
                    "list, this many were actually non-functional in the "
                    "census.")

if coercion.get("unseen_levels"):
    st.error(
        f"**{sum(coercion['unseen_levels'].values())} points in this district "
        f"have an attribute the model never saw in training** "
        f"({coercion['unseen_levels']}). They were scored as if they had the "
        f"most common value. Treat their rank as unreliable and inspect them "
        f"on local knowledge instead.")

tab_list, tab_point, tab_why, tab_trust = st.tabs(
    ["Work list", "Score one point", "Why these points", "How far to trust it"])

# -- 1. the work list ------------------------------------------------------
with tab_list:
    st.subheader(f"Inspection order for {district}")
    display = subset if show_all else subset[subset["on_work_list"]]
    columns = ["rank", "band", "risk", "supply_type", "management_clean",
               "fee_committee", "age_years", config.SUBCOUNTY_COL,
               "lat_deg", "lon_deg", "wpdx_id"]
    columns = [c for c in columns if c in display.columns]
    table = display[columns].copy()
    if "fee_committee" in table.columns:
        table["fee_committee"] = table["fee_committee"].map(fee_label)
    table = table.rename(columns={
        "band": "Priority", "risk": "Modelled risk", "supply_type": "Supply type",
        "management_clean": "Management", "fee_committee": "Fee committee",
        "age_years": "Age today (yrs)", config.SUBCOUNTY_COL: "Sub-county",
        "lat_deg": "Latitude", "lon_deg": "Longitude", "wpdx_id": "WPDx id"})
    st.dataframe(
        table, width="stretch", hide_index=True,
        column_config={"Modelled risk": st.column_config.ProgressColumn(
            "Modelled risk", min_value=0.0, max_value=1.0, format="%.3f")})

    st.download_button(
        "Download this work list as CSV",
        table.to_csv(index=False).encode("utf-8"),
        file_name=f"{config.ACCESS}_{district}_worklist.csv", mime="text/csv",
        help="This is the delivery mechanism the deployment plan assumes: a "
             "monthly CSV per district, not a dashboard somebody has to visit.")

    if {"lat_deg", "lon_deg"} <= set(display.columns):
        st.map(display.rename(columns={"lat_deg": "latitude",
                                       "lon_deg": "longitude"})
               [["latitude", "longitude"]], size=60)

    st.caption(
        "Priority bands are fixed cut-points on the modelled risk "
        f"({BAND_EDGES[1]:.0%}, {BAND_EDGES[2]:.0%}, {BAND_EDGES[3]:.0%}), not "
        "quantiles of this district. Two districts with the same bands "
        "therefore mean the same thing, which quantile bands would not.")

# -- 2. a hypothetical point ------------------------------------------------
with tab_point:
    st.subheader("Score a water point that is not in the census")
    st.caption(
        "For a point built since the survey, or one whose details have "
        "changed. The model needs six facts.")
    form = st.columns(3)
    entry = {}
    entry["supply_type"] = form[0].selectbox(
        "Supply type", sorted(points["supply_type"].dropna().unique()))
    entry["management_clean"] = form[0].selectbox(
        "Management", sorted(points["management_clean"].dropna().unique()))
    entry["fee_committee"] = form[1].selectbox(
        "Fee-collecting committee recorded?",
        sorted(points["fee_committee"].dropna().unique()),
        format_func=fee_label)
    install_year = form[1].number_input(
        "Year installed", min_value=1960, max_value=2026, value=2008, step=1)
    entry["is_urban_flag"] = float(form[2].checkbox("Urban location", value=False))
    distance_km = form[2].number_input(
        "Distance to the nearest town (km)", min_value=0.0, max_value=200.0,
        value=12.0, step=1.0)

    row = subset.iloc[[0]].copy()          # a real row, so every column exists
    row["supply_type"] = entry["supply_type"]
    row["management_clean"] = entry["management_clean"]
    row["fee_committee"] = entry["fee_committee"]
    row["is_urban_flag"] = entry["is_urban_flag"]
    # Fitted on age at observation, served age as of today. See the note in
    # clean.py, which is why both age columns exist.
    row["age_at_report"] = float(config.INSTALL_YEAR_MAX - install_year)
    row["age_years"] = float(config.INSTALL_YEAR_MAX - install_year)
    row["age_missing"] = 0.0
    for column in ("log_distance_to_town", "log_distance_to_city",
                   "log_distance_to_primary", "log_distance_to_tertiary"):
        if column in row.columns:
            row[column] = float(np.log1p(distance_km))

    one, report = score(row, glm, recommended)
    value = float(one[0])
    label = str(band(np.array([value]))[0])
    peers = int((subset["risk"] < value).sum())

    result = st.columns(3)
    result[0].metric("Modelled risk", f"{value:.1%}")
    result[1].metric("Priority band", label)
    result[2].metric(f"Would rank above", f"{peers:,} of {len(subset):,}",
                     help=f"Where this point would sit in {district}'s "
                          f"inspection order.")
    if value >= 0.20:
        st.warning("This point would reach the work list in most districts.")
    st.caption(
        "Distance is applied to all four accessibility measures at once "
        "because a single figure is all an officer will have to hand. The "
        "ablation in Milestone 3 found the accessibility block to be the "
        "least load-bearing group, so the simplification costs little.")

# -- 3. why -----------------------------------------------------------------
with tab_why:
    st.subheader("What drives the ranking")
    served = recommended.get("name", "binomial GLM (Milestone 2)")
    if not served.startswith("binomial GLM"):
        # Without this the tab would show one model's rankings explained by
        # another model's coefficients.
        st.info(
            f"**Two models, two jobs.** The work list is ranked by "
            f"**{served}**, which won on out-of-district PR-AUC by more than "
            f"the fold-to-fold spread. The odds ratios below come from the "
            f"**binomial GLM**, which is retained as the *explanatory* model "
            f"because a forest has no coefficient to quote. They describe the "
            f"same water points and the same associations, so they tell you "
            f"what generally drives failure - but they are not the arithmetic "
            f"behind any individual rank in the Work list tab. For that, use "
            f"the per-point attribution recorded in "
            f"`data/processed/ml_results.json`.")
    if results.get("stat"):
        coefficients = pd.DataFrame(results["stat"]["coefficients"])
        coefficients = coefficients[(coefficients["term"] != "const")
                                    & (coefficients["p_value"] < 0.05)].copy()
        coefficients["Effect"] = np.where(coefficients["odds_ratio"] > 1,
                                          "raises risk", "lowers risk")
        coefficients["distance"] = (coefficients["odds_ratio"] - 1).abs()
        shown = coefficients.nlargest(10, "distance")[
            ["term", "odds_ratio", "or_ci_low", "or_ci_high", "Effect"]]
        st.dataframe(
            shown.rename(columns={"term": "Attribute",
                                  "odds_ratio": "Odds ratio",
                                  "or_ci_low": "95% low",
                                  "or_ci_high": "95% high"}),
            width="stretch", hide_index=True)
        st.caption(
            "Odds ratios with cluster-robust 95% intervals, relative to the "
            "most common value of each attribute. An odds ratio of 1.7 means "
            "the odds of failure are 1.7 times higher, holding the rest "
            "constant. The intervals are **2.96 times wider** than a naive "
            "model would report, because water points in one district are not "
            "independent observations.")

    if results.get("ml"):
        st.markdown("**What the district could stop collecting**")
        ablation = pd.DataFrame(results["ml"]["ablation"]["rows"])
        st.dataframe(
            ablation[["removed", "cv_pr_auc", "holdout_pr_auc",
                      "holdout_recall_at_capacity_pct"]].rename(columns={
                          "removed": "Data group removed",
                          "cv_pr_auc": "Cross-validated PR-AUC",
                          "holdout_pr_auc": "Held-out PR-AUC",
                          "holdout_recall_at_capacity_pct": "Recall at capacity (%)"}),
            width="stretch", hide_index=True)
        st.caption(results["ml"]["ablation"].get("reading", ""))

# -- 4. trust ---------------------------------------------------------------
with tab_trust:
    st.subheader("How far to trust this")
    if results.get("stat"):
        evaluation = results["stat"]["evaluation"]
        board = pd.DataFrame(evaluation["scoreboard"])[["model", "pr_auc"]]
        board["recall at capacity (%)"] = [
            row.get("recall_at_capacity", {}).get("recall_pct")
            for row in evaluation["scoreboard"]]
        st.markdown("**Measured on 27 districts the model never saw**")
        st.dataframe(board.rename(columns={"model": "Approach",
                                           "pr_auc": "PR-AUC"}),
                     width="stretch", hide_index=True)
        st.caption(
            "The row that matters is *oldest first*. That is what a district "
            "office can already do with a sorted spreadsheet, and the model "
            "has to beat it to be worth anything. It does, by "
            f"{evaluation['beats_oldest_first_pr_auc_pct']:.0f}% of PR-AUC.")

        st.markdown("**Known limitations, in full**")
        for item in results["stat"]["limitations"]:
            st.markdown(f"- {item}")

    if results.get("nlp"):
        st.markdown("**On the published literature**")
        mentions = results["nlp"]["district_mention_test"]
        st.markdown(
            f"- The WASH literature was tested as a signal and failed: "
            f"district mentions do not correlate with district failure rates "
            f"(Spearman rho = {mentions['spearman_rho_vs_failure_rate']:+.2f}, "
            f"p = {mentions['spearman_p_vs_failure_rate']:.2f}). "
            f"Attention follows population and project money, not failure, so "
            f"nothing in this app is derived from the text corpus.")

    if results.get("ml"):
        st.markdown("**If this were deployed**")
        reflection = results["ml"]["deployment_reflection"]
        st.markdown(f"- **Feedback-loop hazard.** "
                    f"{reflection['feedback_loop_hazard']}")
        st.markdown(f"- **Fairness.** {reflection['fairness']}")
        st.markdown("- **Monitoring.** " + " ".join(reflection["monitoring"][:2]))

st.divider()
st.caption(
    "Built from the WPdx+ Uganda national census (Ministry of Water and "
    "Environment). Reproduce with: python src/collect_waterpoints.py, "
    "clean.py, eda.py, train_stat.py, train_ml.py, nlp.py. No personally "
    "identifiable data is used, collected or displayed.")
