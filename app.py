"""
StartupRisk — Early-Stage Startup Failure Risk Prediction System
================================================================
Streamlit web prototype (UiTM CSP600 Final Year Project) styled with the
StartupRisk indigo-violet executive UI while keeping the exact founder-friendly
input structure and locked 22-feature XGBoost inference backend.

Backend integrity (AGENTS.md / fyp_agent_rules.md):
- Inference-only using the pre-test locked 22-feature XGBoost pipeline
  (`13_selected_model_FOR_STREAMLIT_SCHEMA_REVIEW.joblib`).
- Strict 22-feature schema validation against `13_Streamlit_input_schema_REVIEW.csv`.
- Verified class order (`0 = Closed`, `1 = Acquired`, `p_Closed = 1 - p_Acquired`).
- Silent MYR-to-USD conversion using fixed dated BNM benchmark (`4.2390`, `30 May 2025`).
- Automatic derivation of all 10 `is_*` industry binary flags from `category_code`.
- `Total Investors So Far` mapped silently to
  `avg_participants = total_investors / funding_rounds` (or `0.0` if `funding_rounds == 0`).
- Local probability-space Tree SHAP attribution reconciled within `1e-6`,
  presented to users in plain business English.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from hashlib import sha256
from html import escape
from io import BytesIO
import json
import logging
from math import fsum, isclose
from pathlib import Path
from typing import Any

import joblib
from joblib.numpy_pickle import NumpyUnpickler
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
import streamlit as st
import streamlit.components.v1 as components
from xgboost import Booster
from xgboost.core import XGBoostError

from shap_explainer import EFFECT_COLUMN, ClosureExplainer


LOGGER = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
RESULTS_DIR = (
    APP_DIR
    if (APP_DIR / "13_selected_model_FOR_STREAMLIT_SCHEMA_REVIEW.joblib").exists()
    else (
        APP_DIR / "Machine Learning" / "FYP_DEFENSIBLE_FINAL_RESULTS"
        if (APP_DIR / "Machine Learning" / "FYP_DEFENSIBLE_FINAL_RESULTS").exists()
        else PROJECT_DIR / "Machine Learning" / "FYP_DEFENSIBLE_FINAL_RESULTS"
    )
)
DATASET_PATH = (
    APP_DIR / "Startup data (Original).csv"
    if (APP_DIR / "Startup data (Original).csv").exists()
    else (
        APP_DIR / "Dataset" / "Startup data (Original).csv"
        if (APP_DIR / "Dataset" / "Startup data (Original).csv").exists()
        else PROJECT_DIR / "Dataset" / "Startup data (Original).csv"
    )
)

# Fixed historical MYR/USD benchmark (converted silently in background)
FX_MYR_PER_USD = 4.2390
FX_DATE = "30 May 2025"
FX_SOURCE = (
    "https://www.bnm.gov.my/exchange-rates?"
    "_bnm_exchange_rate_display_portlet_monthStart=2&"
    "_bnm_exchange_rate_display_portlet_yearStart=2022&"
    "p_p_id=bnm_exchange_rate_display_portlet&p_p_lifecycle=0&"
    "p_p_mode=view&p_p_state=normal"
)

# Observed ranges in the historical training records (advisory only)
TRAINING_RANGES = {
    "funding_total_usd": (11_000, 5_700_000_000),
    "funding_rounds": (1, 8),
    "avg_participants": (1, 16),
}

FIELDS = {
    "relationships": "Business relationships",
    "avg_participants": "Average participants",
    "milestones": "Milestones achieved",
    "funding_total_usd": "Total funding",
    "funding_rounds": "Funding rounds",
}

BUSINESS_FACTOR_LABELS = {
    "Business relationships": "Number of Professional Relationships",
    "Milestones achieved": "Key Milestones Reached",
    "Total funding": "Total Funding Raised",
    "Funding rounds": "Number of Funding Rounds",
    "Average participants": "Average Investors per Round",
    "Industry": "Industry Sector",
    "Venture capital (VC)": "Venture Capital Investor",
    "Angel investment": "Angel Investor",
    "Series A": "Series A Funding",
    "Series B": "Series B Funding",
    "Series C": "Series C Funding",
    "Series D": "Series D Funding",
}

INDUSTRY_FLAGS = (
    "is_software",
    "is_web",
    "is_mobile",
    "is_enterprise",
    "is_advertising",
    "is_gamesvideo",
    "is_ecommerce",
    "is_biotech",
    "is_consulting",
    "is_othercategory",
)

FUNDING_TYPES = {
    "has_angel": "Angel investment",
    "has_VC": "Venture capital (VC)",
    "has_roundA": "Series A",
    "has_roundB": "Series B",
    "has_roundC": "Series C",
    "has_roundD": "Series D",
}

# Funding source checkboxes mapped independently to has_angel and has_VC
INVESTOR_SOURCE_OPTIONS: list[tuple[str, str, str]] = [
    (
        "has_angel",
        "Angel Investor",
        "An individual who invests their personal money in a startup, usually in exchange for ownership (equity).",
    ),
    (
        "has_VC",
        "Venture Capital (VC) Investor",
        "A professional investment firm or fund that invests in startups, usually in exchange for ownership (equity).",
    ),
]
INVESTOR_TYPES_TOOLTIP = (
    "Ordinary business loans and government grants are not automatically considered angel or VC investments."
)

# Series A-D official investment round options (mapped 1:1 to has_roundA..has_roundD)
SERIES_ROUND_OPTIONS: list[tuple[str, str, str]] = [
    (
        "has_roundA",
        "Series A",
        "First major investment round to grow a startup with an established product or customer base.",
    ),
    (
        "has_roundB",
        "Series B",
        "Additional investment to scale operations, expand the team and reach more customers.",
    ),
    (
        "has_roundC",
        "Series C",
        "Later-stage investment for major business expansion or entering new markets.",
    ),
    (
        "has_roundD",
        "Series D",
        "Further late-stage investment to support continued expansion or other major business goals.",
    ),
]

NO_SERIES_LABEL = "No Series A–D funding received"
NO_SERIES_HELPER = (
    "Select this if your startup has not received any formally classified Series A–D investment, "
    "including startups funded only through personal savings, ordinary business loans, grants or "
    "other non-Series funding."
)
SERIES_TOOLTIP = (
    "Series A–D are formal investment rounds, not general business growth stages. "
    "Select only the rounds officially recorded in your startup's funding history."
)

NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("Overview", "▦   Overview"),
    ("Risk Assessment", "▤   Risk Assessment"),
    ("About", "ⓘ   About"),
)

SHORT_DISCLAIMER = (
    "This assessment is based on historical US startup closed-versus-acquired patterns and is not a "
    "validated 5-year failure forecast for Malaysian businesses. It is intended as a planning guide, "
    "not financial or investment advice."
)


class SnapshotBooster(Booster):
    """Fallback loader for UBJSON-wrapped XGBoost snapshots from Colab exports."""

    def __setstate__(self, state):
        snapshot = state["handle"]
        config_key = b"{L" + (6).to_bytes(8, "big") + b"Config{"
        model_key = b"L" + (5).to_bytes(8, "big") + b"Model{"
        model_start = snapshot.find(model_key)
        if not snapshot.startswith(config_key) or model_start < 0 or not snapshot.endswith(b"}}"):
            raise ValueError("The saved XGBoost snapshot format was unexpected.")
        self.__dict__.update({key: value for key, value in state.items() if key != "handle"})
        super().__init__()
        self.load_model(snapshot[model_start + len(model_key) - 1 : -1])


class SnapshotUnpickler(NumpyUnpickler):
    def find_class(self, module, name):
        if (module, name) == ("xgboost.core", "Booster"):
            return SnapshotBooster
        return super().find_class(module, name)


def load_model_artifact() -> dict[str, Any]:
    """Load and verify the locked 22-feature XGBoost pipeline, schema, and industry mapping."""
    model_path = RESULTS_DIR / "13_selected_model_FOR_STREAMLIT_SCHEMA_REVIEW.joblib"
    try:
        artifact = joblib.load(model_path)
    except XGBoostError as error:
        if "input stream corrupted" not in str(error):
            raise
        with model_path.open("rb") as model_file:
            artifact = SnapshotUnpickler(
                str(model_path), model_file, ensure_native_byte_order=True
            ).load()

    schema = pd.read_csv(RESULTS_DIR / "13_Streamlit_input_schema_REVIEW.csv")
    pipeline = artifact["pipeline"]
    features = list(artifact["features"])
    expected = set(FIELDS) | set(INDUSTRY_FLAGS) | set(FUNDING_TYPES) | {"category_code"}
    if (
        features != schema["feature"].tolist()
        or set(features) != expected
        or features != list(pipeline.feature_names_in_)
    ):
        raise ValueError("The saved model and input schema do not match the expected 22 features.")

    classes = list(pipeline.classes_)
    if set(classes) != set(artifact["classes"]) or set(artifact["classes"].values()) != {
        "Closed",
        "Acquired",
    }:
        raise ValueError("The saved model does not match the expected Closed/Acquired classes.")

    closed_col = next(
        idx for idx, label in enumerate(classes) if artifact["classes"][label] == "Closed"
    )
    acquired_col = next(
        idx for idx, label in enumerate(classes) if artifact["classes"][label] == "Acquired"
    )
    artifact["closed_column"] = closed_col
    artifact["acquired_column"] = acquired_col
    artifact["schema_df"] = schema

    # Reconstruct exact training partition (seed=42) for verified industry flags & SHAP background
    csv_bytes = DATASET_PATH.read_bytes()
    if sha256(csv_bytes).hexdigest() != artifact["original_CSV_SHA256"]:
        raise ValueError("The source dataset checksum does not match the saved model export.")
    source = pd.read_csv(BytesIO(csv_bytes), low_memory=False).replace("?", float("nan"))
    source.columns = source.columns.str.strip()
    labels = pd.to_numeric(source["labels"], errors="raise").astype(int)
    training, held_out = train_test_split(
        source[features], test_size=0.2, stratify=labels, random_state=42
    )
    if (len(training), len(held_out)) != (artifact["training_rows"], artifact["test_rows"]):
        raise ValueError("Recreated partition sizes do not match the saved model artifact.")

    categories = (
        pipeline.named_steps["prep"]
        .named_transformers_["cat"]
        .named_steps["encode"]
        .categories_[0]
    )
    industry_groups = training.groupby("category_code")[list(INDUSTRY_FLAGS)]
    flags = industry_groups.first()
    if (
        set(categories) != set(flags.index)
        or not flags.isin([0, 1]).all().all()
        or industry_groups.nunique(dropna=False).ne(1).any().any()
    ):
        raise ValueError("Training records do not provide a consistent mapping for industry flags.")

    artifact["industry_flags"] = flags.reindex(categories).astype(int).to_dict(orient="index")
    artifact["explanation_background"] = training.sample(n=25, random_state=42)
    return artifact


@st.cache_resource
def load_model() -> dict[str, Any]:
    return load_model_artifact()


def create_shap_explainer(artifact: dict[str, Any]) -> ClosureExplainer:
    labels = {**FIELDS, **FUNDING_TYPES, **dict.fromkeys(INDUSTRY_FLAGS, "Industry")}
    labels["category_code"] = "Industry"
    return ClosureExplainer(artifact, labels)


@st.cache_resource
def load_shap_explainer() -> ClosureExplainer:
    return create_shap_explainer(load_model())


@st.cache_data
def load_study_artifacts() -> dict[str, Any]:
    return {
        "nested_cv": pd.read_csv(RESULTS_DIR / "10_nested_cv_comparison.csv"),
        "holdout": pd.read_csv(RESULTS_DIR / "12_final_holdout.csv"),
        "mi_screening": pd.read_csv(RESULTS_DIR / "05_MI_screening.csv"),
        "ablation": pd.read_csv(RESULTS_DIR / "09_ablation.csv"),
        "schema": pd.read_csv(RESULTS_DIR / "13_Streamlit_input_schema_REVIEW.csv"),
        "mi_cutoff": json.loads((RESULTS_DIR / "05_MI_cutoff_rule.json").read_text(encoding="utf-8")),
        "pretest_lock": json.loads((RESULTS_DIR / "11_PRETEST_LOCK.json").read_text(encoding="utf-8")),
    }


def calculate_avg_participants_from_rounds(
    round_investor_counts: Sequence[int], funding_rounds: int
) -> float:
    """Compute avg_participants = sum(investors per round) / funding_rounds (0.0 if 0 rounds)."""
    rounds = int(funding_rounds)
    if rounds < 0:
        raise ValueError("Number of funding rounds must be non-negative.")
    if rounds == 0:
        return 0.0
    if len(round_investor_counts) != rounds:
        raise ValueError(
            f"Expected {rounds} per-round investor count(s), got {len(round_investor_counts)}."
        )
    counts = [int(c) for c in round_investor_counts]
    if any(c < 0 for c in counts):
        raise ValueError("Investor counts in each round must be non-negative.")
    return float(sum(counts)) / float(rounds)


def validate_and_map_series_selection(
    *,
    has_round_a: bool,
    has_round_b: bool,
    has_round_c: bool,
    has_round_d: bool,
    no_series_funding: bool,
    funding_rounds: int,
) -> tuple[dict[str, int], list[str]]:
    """Validate Series A–D checkbox selections and map directly to binary model attributes."""
    series_flags = {
        "has_roundA": int(bool(has_round_a)),
        "has_roundB": int(bool(has_round_b)),
        "has_roundC": int(bool(has_round_c)),
        "has_roundD": int(bool(has_round_d)),
    }
    selected_count = sum(series_flags.values())
    errors: list[str] = []

    if not no_series_funding and selected_count == 0:
        errors.append(
            "Please select at least one option under **B. Series Funding Rounds** "
            "(either one or more Series A–D rounds, or **No Series A–D funding received**)."
        )
    if no_series_funding and selected_count > 0:
        errors.append(
            "**No Series A–D funding received** cannot be selected together with Series A–D rounds. "
            "Please keep only one consistent selection."
        )
    if not no_series_funding and int(funding_rounds) < selected_count:
        errors.append(
            f"Number of Funding Rounds ({int(funding_rounds)}) cannot be lower than the "
            f"{selected_count} distinct Series funding round{'s' if selected_count != 1 else ''} "
            f"selected. Please update Number of Funding Rounds to at least {selected_count} or "
            "adjust your Series selections."
        )

    if no_series_funding:
        return {"has_roundA": 0, "has_roundB": 0, "has_roundC": 0, "has_roundD": 0}, errors
    return series_flags, errors


def combine_funding_flags(
    *,
    has_angel: bool,
    has_vc: bool,
    series_map: dict[str, int],
) -> list[str]:
    """Combine independent Angel/VC checkboxes and validated Series A–D binary flags."""
    flags: list[str] = []
    if has_angel:
        flags.append("has_angel")
    if has_vc:
        flags.append("has_VC")
    for key in ("has_roundA", "has_roundB", "has_roundC", "has_roundD"):
        if int(series_map.get(key, 0)) == 1:
            flags.append(key)
    return flags


def format_series_summary(series_map: dict[str, int], no_series_funding: bool) -> str:
    if no_series_funding:
        return NO_SERIES_LABEL
    chosen = [label for key, label, _ in SERIES_ROUND_OPTIONS if series_map.get(key) == 1]
    return ", ".join(chosen) if chosen else NO_SERIES_LABEL


def _on_series_round_change() -> None:
    if any(
        st.session_state.get(f"chk_{key}", False)
        for key, _, _ in SERIES_ROUND_OPTIONS
    ):
        st.session_state["chk_no_series_ad"] = False


def _on_no_series_change() -> None:
    if st.session_state.get("chk_no_series_ad", False):
        for key, _, _ in SERIES_ROUND_OPTIONS:
            st.session_state[f"chk_{key}"] = False


def build_model_input(
    artifact: dict[str, Any],
    *,
    industry: str,
    funding_myr: float,
    funding_rounds: int,
    funding_types: list[str] | tuple[str, ...] | set[str],
    milestones: int,
    relationships: int,
    round_investors: Sequence[int] | None = None,
    avg_participants: float | None = None,
    fx_rate: float = FX_MYR_PER_USD,
) -> pd.DataFrame:
    """Map founder-facing inputs cleanly into the exact 22-column model DataFrame."""
    if industry not in artifact["industry_flags"]:
        raise ValueError(f"Unknown industry category: {industry}")
    if float(funding_myr) < 0 or int(funding_rounds) < 0 or int(milestones) < 0 or int(relationships) < 0:
        raise ValueError("All numeric inputs must be non-negative.")
    selected_funding = set(funding_types)
    unknown_flags = selected_funding - set(FUNDING_TYPES)
    if unknown_flags:
        raise ValueError(f"Unknown funding flags: {sorted(unknown_flags)}")

    if avg_participants is None:
        if round_investors is None:
            raise ValueError("Provide either round_investors or avg_participants.")
        computed_avg_participants = calculate_avg_participants_from_rounds(
            round_investors, int(funding_rounds)
        )
    else:
        if float(avg_participants) < 0:
            raise ValueError("Average participants must be non-negative.")
        computed_avg_participants = float(avg_participants)

    values: dict[str, Any] = {
        "category_code": industry,
        "funding_total_usd": float(funding_myr) / float(fx_rate),
        "funding_rounds": int(funding_rounds),
        "milestones": int(milestones),
        "relationships": int(relationships),
        "avg_participants": computed_avg_participants,
    }
    values.update(artifact["industry_flags"][industry])
    values.update({flag: int(flag in selected_funding) for flag in FUNDING_TYPES})
    return pd.DataFrame([values], columns=artifact["features"])


def predict_closure_score(artifact: dict[str, Any], row: pd.DataFrame) -> float:
    """Compute p_Closed(x) verifying class order so p_Closed(x) = 1 - p_Acquired(x)."""
    pipeline = artifact["pipeline"]
    ordered = row[artifact["features"]]
    probs = pipeline.predict_proba(ordered)[0]
    p_closed = float(probs[artifact["closed_column"]])
    p_acquired = float(probs[artifact["acquired_column"]])
    if not isclose(p_closed, 1.0 - p_acquired, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("Model probabilities for Closed and Acquired do not sum to 1.")
    return p_closed


def format_score_pct(score: float) -> tuple[str, str]:
    outcome = "Closed" if score >= 0.5 else "Acquired"
    displayed = f"{score * 100.0:.1f}%"
    if outcome == "Acquired" and displayed == "50.0%":
        displayed = "<50%"
    return displayed, outcome


def classify_risk_band(score: float) -> tuple[str, str, str]:
    """Return (css_class, badge_label, hex_color) for illustrative traffic-light score bands."""
    pct = round(score * 100.0, 1)
    if pct < 40.0:
        return "band-low", "Lower Risk Pattern", "#15803d"
    if pct < 70.0:
        return "band-mod", "Moderate Risk Pattern", "#c2410c"
    return "band-high", "High Risk Pattern", "#b91c1c"


def compute_relative_influences(
    factors: pd.DataFrame | None, top_n: int = 5
) -> tuple[list[dict[str, Any]], str]:
    """Compute ranked top-N relative feature influences using ALL model features in denominator.

    Expects `factors` from ClosureExplainer where transformed columns belonging to the same
    input (e.g., category_code + all 10 is_* flags) are already signed-aggregated for the
    Closed outcome class (+ = Higher Score, - = Lower Score).

    Returns (items, status) where status is one of: "ok", "unavailable", "all_zero".
    """
    if factors is None or factors.empty or EFFECT_COLUMN not in factors.columns:
        return [], "unavailable"

    signed_effects = [float(v) for v in factors[EFFECT_COLUMN]]
    if any(pd.isna(v) for v in signed_effects):
        return [], "unavailable"

    total_abs = fsum(abs(v) for v in signed_effects)
    if total_abs <= 1e-12:
        return [], "all_zero"

    ranked_rows = factors.assign(_abs_eff=factors[EFFECT_COLUMN].abs()).sort_values(
        "_abs_eff", ascending=False, kind="mergesort"
    )
    items: list[dict[str, Any]] = []
    for row_data in ranked_rows.head(top_n).itertuples(index=False):
        raw_factor = str(row_data.Factor)
        signed = float(row_data[1])
        rel_pct = (abs(signed) / total_abs) * 100.0
        items.append(
            {
                "raw_factor": raw_factor,
                "label": business_label(raw_factor),
                "relative_pct": rel_pct,
                "display_pct": f"{rel_pct:.1f}%",
            }
        )
    return items, "ok"


def format_whatif_comparison(orig_score: float, sim_score: float) -> tuple[str, str]:
    """Return easy-to-read comparison sentence and subtle directional tag for What-If."""
    orig_disp, _ = format_score_pct(orig_score)
    sim_disp, _ = format_score_pct(sim_score)
    if orig_disp == sim_disp:
        return f"Your estimated score stayed at {orig_disp}.", "No change"
    sentence = f"Your estimated score changed from {orig_disp} to {sim_disp}."
    if sim_score < orig_score:
        return sentence, "↓ Lower estimated score"
    return sentence, "↑ Higher estimated score"


def format_industry(code: str) -> str:
    pretty_overrides = {
        "ecommerce": "E-Commerce",
        "gamesvideo": "Games & Video",
        "games_video": "Games & Video",
        "cleantech": "Clean Tech",
        "public_relations": "Public Relations",
        "real_estate": "Real Estate",
        "semiconductor": "Semiconductors",
        "web": "Web & Online Services",
        "biotech": "Biotechnology",
        "other": "Other Industry",
    }
    if code in pretty_overrides:
        return pretty_overrides[code]
    return code.replace("_", " ").title()


def business_label(internal_factor: str) -> str:
    return BUSINESS_FACTOR_LABELS.get(internal_factor, internal_factor)


def friendly_range_advisories(row: pd.DataFrame, funding_myr: float) -> list[str]:
    values = row.iloc[0]
    min_myr, max_myr = (
        round(usd * FX_MYR_PER_USD, 2) for usd in TRAINING_RANGES["funding_total_usd"]
    )
    notes: list[str] = []
    if not min_myr <= funding_myr <= max_myr:
        notes.append("Your total funding amount is outside the range of most startups in our historical benchmark.")
    if not TRAINING_RANGES["funding_rounds"][0] <= values["funding_rounds"] <= TRAINING_RANGES["funding_rounds"][1]:
        notes.append("Your number of funding rounds is outside the typical benchmark range (1 to 8 rounds).")
    if not TRAINING_RANGES["avg_participants"][0] <= values["avg_participants"] <= TRAINING_RANGES["avg_participants"][1]:
        notes.append("Your average investors per round is outside the typical benchmark range.")
    return notes


def review_suggestions(
    row: pd.DataFrame,
    funding_myr: float,
    score: float,
    factors: pd.DataFrame | None = None,
    series_summary: str = NO_SERIES_LABEL,
) -> list[tuple[str, str]]:
    """Return 4 concise, practical, non-causal next-step recommendations tailored to user inputs.

    Adjusts tone/urgency using the illustrative score band (low/moderate/high) and prioritizes
    topics related to verified top local factors when available, while never inventing financial
    figures (cash balance, expenses, revenue, profitability, or customers) or claiming guaranteed
    risk reduction.
    """
    values = row.iloc[0]
    industry = format_industry(str(values["category_code"]))
    rounds = int(values["funding_rounds"])
    milestones = int(values["milestones"])
    relationships = int(values["relationships"])
    avg_part = float(values["avg_participants"])
    has_angel = int(values["has_angel"]) == 1
    has_vc = int(values["has_VC"]) == 1
    has_series = bool(series_summary and series_summary != NO_SERIES_LABEL)

    band_cls, _, _ = classify_risk_band(score)
    urgency = {"band-low": "low", "band-mod": "mod", "band-high": "high"}[band_cls]

    candidates: dict[str, tuple[str, str]] = {}

    # 1. Cash Runway / Funding Records (Total Funding Raised)
    if funding_myr == 0 and rounds == 0:
        if urgency == "high":
            candidates["funding_cash"] = (
                "Review Your Cash Runway",
                "Prioritise checking your available cash and monthly expenses to estimate how long "
                "your startup can operate while self-funded. Review essential spending first before "
                "taking on new commitments.",
            )
        elif urgency == "mod":
            candidates["funding_cash"] = (
                "Review Your Cash Runway",
                "Check your available cash and monthly expenses to estimate how long your startup "
                "can operate without external funding. Review your budget regularly so spending "
                "stays aligned with your plans.",
            )
        else:
            candidates["funding_cash"] = (
                "Monitor Your Cash Runway",
                "Continue checking your available cash and planned spending periodically so your "
                "self-funded operations stay comfortable as activities grow.",
            )
    elif funding_myr == 0 and rounds > 0:
        candidates["funding_cash"] = (
            "Confirm Your Funding Records",
            "Check your total MYR funding amount across completed rounds so your financial summary "
            "is accurate before reviewing your runway or planning next steps.",
        )
    else:
        if urgency == "high":
            candidates["funding_cash"] = (
                "Review Your Cash Runway",
                "Prioritise checking your available cash and monthly expenses to estimate how long "
                "your startup can operate without additional funding. Identify which planned costs "
                "can be paced if needed.",
            )
        elif urgency == "mod":
            candidates["funding_cash"] = (
                "Review Your Cash Runway",
                "Check your available cash and monthly expenses to estimate how long your startup "
                "can operate without additional funding. Keep a clear view of upcoming commitments.",
            )
        else:
            candidates["funding_cash"] = (
                "Schedule Regular Runway Checks",
                "Keep reviewing your available cash and planned spending on a regular schedule so "
                "your existing funding continues to support upcoming business plans.",
            )

    # 2. Funding Strategy (Funding Rounds & Series Stage)
    if rounds == 0:
        if urgency == "high":
            candidates["funding_strategy"] = (
                "Review Your Funding Options",
                "Decide early whether continuing self-funded fits your near-term plans or whether "
                "preparing for an initial funding round, grant, or financing option makes sense.",
            )
        elif urgency == "mod":
            candidates["funding_strategy"] = (
                "Plan Your Funding Path",
                "Check whether your upcoming goals fit a self-funded approach, or list what "
                "records and milestones you would need before approaching outside investors.",
            )
        else:
            candidates["funding_strategy"] = (
                "Keep Future Funding Options Ready",
                "Keep your operating records and goals well organised so you are prepared if you "
                "later decide to explore external funding or Malaysian startup programmes.",
            )
    else:
        if urgency == "high":
            candidates["funding_strategy"] = (
                "Review Your Funding Strategy",
                "Check closely how your existing funding supports your immediate business goals "
                "before planning another fundraising round. Prepare key milestones and timelines "
                "well ahead of any new raise.",
            )
        elif urgency == "mod":
            candidates["funding_strategy"] = (
                "Review Your Funding Strategy",
                "Check how your existing funding supports your upcoming business goals before "
                "planning another fundraising round. Clarify what progress you want to show before "
                "starting investor conversations.",
            )
        else:
            stage_hint = (
                "your next stage of expansion"
                if has_series
                else "future growth stages"
            )
            candidates["funding_strategy"] = (
                "Plan Ahead for Future Funding",
                f"Review how your existing funding supports {stage_hint} and map out fundraising "
                "timelines well before additional capital is needed.",
            )

    # 3. Key Milestones Reached
    if milestones == 0:
        if urgency == "high":
            candidates["milestones"] = (
                "Set Your First Business Milestone",
                "Prioritise choosing one concrete, measurable goal—such as completing a product "
                "release or pilot—and set a clear target date to review progress.",
            )
        elif urgency == "mod":
            candidates["milestones"] = (
                "Set Your Next Business Milestone",
                "Identify a clear, measurable business goal and set a target date so your team "
                "can track execution step by step.",
            )
        else:
            candidates["milestones"] = (
                "Document Your Upcoming Milestones",
                "Write down your next measurable operational goal and target date so progress "
                "remains easy to monitor over time.",
            )
    elif milestones <= 2:
        if urgency == "high":
            candidates["milestones"] = (
                "Focus on One Priority Milestone",
                "Choose the single most important measurable goal for your startup right now and "
                "set a firm target date to review progress.",
            )
        elif urgency == "mod":
            candidates["milestones"] = (
                "Set Your Next Business Milestone",
                "Identify your next measurable business goal and set a target date to track "
                "progress consistently.",
            )
        else:
            candidates["milestones"] = (
                "Track Your Next Business Milestone",
                "Set a clear target date for your next measurable goal and review completed "
                "deliverables regularly to keep momentum steady.",
            )
    else:
        if urgency == "high":
            candidates["milestones"] = (
                "Prioritise Essential Milestones",
                "Review your upcoming goals and focus team effort on the most critical deliverables "
                "with realistic target dates.",
            )
        elif urgency == "mod":
            candidates["milestones"] = (
                "Set Your Next Business Milestone",
                "Define clear success criteria and a target date for your next measurable business "
                "goal so progress stays on track.",
            )
        else:
            candidates["milestones"] = (
                "Keep Tracking Upcoming Milestones",
                "Continue setting measurable goals and reviewing completed milestones periodically "
                "to sustain steady operational progress.",
            )

    # 4. Team & Professional Relationships
    if relationships == 0:
        if urgency == "high":
            candidates["team_network"] = (
                "Clarify Core Roles & Advisors",
                "Prioritise confirming who handles essential operations, product, and compliance "
                "tasks, and consider bringing in formal advisors where specialist support is needed.",
            )
        elif urgency == "mod":
            candidates["team_network"] = (
                "Check Core Roles & Support",
                "Review how key operational tasks are covered and consider whether formal advisors "
                "or mentors could help fill important skill gaps.",
            )
        else:
            candidates["team_network"] = (
                "Map Your Core Roles & Advisors",
                "Keep a clear view of core responsibilities and consider structured advisory "
                "support as your startup expands.",
            )
    elif relationships <= 5:
        if urgency == "high":
            candidates["team_network"] = (
                "Check Team Responsibilities",
                "Prioritise reviewing whether key tasks and decision-making roles are clearly "
                "assigned among your team members and advisors so nothing critical is missed.",
            )
        elif urgency == "mod":
            candidates["team_network"] = (
                "Check Team Responsibilities",
                "Review whether important responsibilities and decision-making roles are clearly "
                "assigned among your team members.",
            )
        else:
            candidates["team_network"] = (
                "Keep Team Responsibilities Clear",
                "Periodically check that responsibilities and decision-making roles remain clearly "
                "defined among your team members and advisors.",
            )
    else:
        if urgency == "high":
            candidates["team_network"] = (
                "Review Team Roles & Coordination",
                "Prioritise checking decision-making roles and reporting lines across your team, "
                "directors, and advisors so everyone stays focused on top priorities.",
            )
        elif urgency == "mod":
            candidates["team_network"] = (
                "Check Team Responsibilities",
                "Review whether important responsibilities and decision-making roles remain "
                "clearly assigned across your growing team and advisors.",
            )
        else:
            candidates["team_network"] = (
                "Keep Team Responsibilities Clear",
                "Continue reviewing role clarity and regular coordination across founders, staff, "
                "directors, and advisors as operations evolve.",
            )

    # 5. Investor Alignment (when external funding rounds or Angel/VC investors are recorded)
    if rounds > 0 or has_angel or has_vc:
        if rounds > 0 and avg_part == 0:
            candidates["investors"] = (
                "Verify Your Investor Records",
                "Double-check the number of investors in each completed round so your shareholder "
                "and funding records are complete and accurate.",
            )
        else:
            backer_names = [
                name
                for flag, name in ((has_angel, "angel"), (has_vc, "VC"))
                if flag
            ]
            backer_label = (
                f"{' and '.join(backer_names)} investors"
                if backer_names
                else "investors"
            )
            if urgency == "high":
                candidates["investors"] = (
                    "Align Early With Your Investors",
                    f"Schedule a focused check-in with your {backer_label} to share clear progress "
                    "updates and align on key business priorities.",
                )
            elif urgency == "mod":
                candidates["investors"] = (
                    "Keep Investor Updates Consistent",
                    f"Set a simple update routine with your {backer_label} covering goals, "
                    "timelines, and key decisions so expectations stay clear.",
                )
            else:
                candidates["investors"] = (
                    "Keep Investor Updates Regular",
                    f"Continue sharing concise periodic updates with your {backer_label} to keep "
                    "long-term alignment strong.",
                )

    # 6. Industry Sector Planning & Compliance
    if urgency == "high":
        candidates["industry_ops"] = (
            f"Review {industry} Sector Risks",
            f"Prioritise checking key operational, licensing, and competitive risks in the "
            f"{industry} sector before committing to major new spending.",
        )
    elif urgency == "mod":
        candidates["industry_ops"] = (
            f"Review Your {industry} Sector Plan",
            f"Check key market expectations, regulatory requirements, and operational risks in "
            f"the {industry} sector as part of your regular business review.",
        )
    else:
        candidates["industry_ops"] = (
            f"Monitor {industry} Sector Changes",
            f"Keep reviewing market shifts, compliance updates, and Malaysian support programmes "
            f"relevant to the {industry} sector.",
        )

    # Prioritise topics thoughtfully:
    # 1) Immediate data-consistency checks if present
    ordered_keys: list[str] = []
    if funding_myr == 0 and rounds > 0:
        ordered_keys.append("funding_cash")
    if rounds > 0 and avg_part == 0 and "investors" in candidates:
        ordered_keys.append("investors")

    # 2) Topics related to verified top local influencing factors (when available)
    factor_to_bucket = {
        "Total funding": "funding_cash",
        "Funding rounds": "funding_strategy",
        "Series A": "funding_strategy",
        "Series B": "funding_strategy",
        "Series C": "funding_strategy",
        "Series D": "funding_strategy",
        "Milestones achieved": "milestones",
        "Business relationships": "team_network",
        "Venture capital (VC)": "investors",
        "Angel investment": "investors",
        "Average participants": "investors",
        "Industry": "industry_ops",
    }
    influences, inf_status = compute_relative_influences(factors, top_n=5)
    if inf_status == "ok":
        for item in influences:
            bucket = factor_to_bucket.get(item["raw_factor"])
            if bucket and bucket in candidates and bucket not in ordered_keys:
                ordered_keys.append(bucket)

    # 3) Input-driven fallback order (also used when feature influence cannot be verified)
    fallback_order = (
        ["funding_cash", "milestones", "team_network", "funding_strategy", "industry_ops"]
        if rounds == 0
        else ["funding_cash", "funding_strategy", "milestones", "team_network", "investors", "industry_ops"]
    )
    for bucket in fallback_order:
        if bucket in candidates and bucket not in ordered_keys:
            ordered_keys.append(bucket)

    return [candidates[k] for k in ordered_keys[:4]]


def format_round_investors_summary(round_investors: Sequence[int]) -> str:
    if not round_investors:
        return "None (0 completed rounds)"
    return ", ".join(f"Round {idx}: {int(cnt)}" for idx, cnt in enumerate(round_investors, 1))


def build_summary_csv(assessment: dict[str, Any]) -> bytes:
    displayed_score, _ = format_score_pct(assessment["score"])
    _, band_label, _ = classify_risk_band(assessment["score"])
    investor_sources = ", ".join(
        label for key, label, _ in INVESTOR_SOURCE_OPTIONS if key in assessment["funding_types"]
    ) or "None selected"
    series_summary = assessment.get("series_summary", NO_SERIES_LABEL)
    rounds_summary = format_round_investors_summary(assessment.get("round_investors", []))
    influences, inf_status = compute_relative_influences(assessment.get("factors"), top_n=5)
    if inf_status == "ok":
        top_drivers = "; ".join(
            f"{item['label']}: {item['display_pct']}"
            for item in influences
        )
    elif inf_status == "all_zero":
        top_drivers = "All model factors had neutral influence for this entry."
    else:
        top_drivers = "Factor influence details unavailable."

    review_summary = " | ".join(
        f"{topic}: {advice}" for topic, advice in assessment.get("suggestions", [])
    )

    record = {
        "Assessment Date": assessment["timestamp"],
        "Startup Name": assessment["startup_name"] or "Not specified",
        "Startup Age (Years)": (
            assessment["startup_age"] if assessment["startup_age"] is not None else "Not specified"
        ),
        "Location": assessment["location"] or "Not specified",
        "Industry": format_industry(assessment["industry"]),
        "Total Funding Raised (MYR)": round(assessment["funding_myr"], 2),
        "Number of Funding Rounds": assessment["funding_rounds"],
        "Investors in Each Funding Round": rounds_summary,
        "Average Investors per Round": round(float(assessment["avg_participants"]), 2),
        "Types of Investors": investor_sources,
        "Series Funding Rounds": series_summary,
        "Key Milestones Reached": assessment["milestones"],
        "Number of Professional Relationships": assessment["relationships"],
        "Estimated Closure Risk Score": displayed_score,
        "Illustrative Risk Category": f"{band_label} (illustrative only)",
        "Top 5 Influencing Factors": top_drivers,
        "What Should You Review Next": review_summary,
        "Disclaimer": SHORT_DISCLAIMER,
    }
    return pd.DataFrame([record]).to_csv(index=False).encode("utf-8")


def build_printable_html_report(assessment: dict[str, Any]) -> bytes:
    displayed_score, _ = format_score_pct(assessment["score"])
    _, band_label, _ = classify_risk_band(assessment["score"])
    investor_sources = ", ".join(
        label for key, label, _ in INVESTOR_SOURCE_OPTIONS if key in assessment["funding_types"]
    ) or "None selected"
    series_summary = assessment.get("series_summary", NO_SERIES_LABEL)
    rounds_summary = format_round_investors_summary(assessment.get("round_investors", []))

    influences, inf_status = compute_relative_influences(assessment.get("factors"), top_n=5)
    if inf_status == "ok":
        factor_rows = "".join(
            "<tr>"
            f"<td>{escape(item['label'])}</td>"
            f"<td style='color:#5b48b5;font-weight:700;text-align:right'>{escape(item['display_pct'])}</td>"
            "</tr>"
            for item in influences
        )
    elif inf_status == "all_zero":
        factor_rows = (
            "<tr><td colspan='2'>All model factors had neutral influence for this entry.</td></tr>"
        )
    else:
        factor_rows = (
            "<tr><td colspan='2'>Factor influence details are unavailable for this assessment.</td></tr>"
        )

    review_items = "".join(
        f"<li><strong>{escape(topic)}:</strong> {escape(advice)}</li>"
        for topic, advice in assessment["suggestions"]
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>StartupRisk — Assessment Report</title>
<style>
  body {{ font-family: 'DM Sans', Arial, sans-serif; color: #25263e; max-width: 780px; margin: 2rem auto; padding: 0 1.25rem; line-height: 1.6; }}
  .header {{ background: linear-gradient(116deg, #24233d, #3b3467 57%, #7865c3); color: #fff; padding: 1.5rem; border-radius: 16px; }}
  .header h1 {{ margin: 0 0 0.25rem; font-size: 1.45rem; }}
  .header p {{ margin: 0; color: #dcd7f5; font-size: 0.9rem; }}
  .score-box {{ margin: 1.25rem 0; padding: 1.25rem; border: 1px solid #e2d9ff; border-radius: 14px; background: #f3efff; }}
  .score-num {{ font-size: 2.5rem; font-weight: 800; color: #6951d9; }}
  .sub-note {{ font-size: 0.85rem; color: #5b6078; margin-top: 0.4rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 0.75rem 0 1rem; }}
  th, td {{ border-bottom: 1px solid #e8e8f1; padding: 0.55rem 0.6rem; text-align: left; font-size: 0.92rem; }}
  th {{ background: #f7f8fc; }}
  .disclaimer {{ background: #fff8ed; border: 1px solid #f0dfc0; color: #856029; padding: 0.9rem 1rem; border-radius: 10px; font-size: 0.9rem; margin-top: 1.5rem; }}
</style>
</head>
<body>
  <div class="header">
    <h1>StartupRisk — Business Risk Assessment Report</h1>
    <p>Business Risk Intelligence &middot; Generated {escape(assessment['timestamp'])}</p>
  </div>
  <div class="score-box">
    <div><strong>Estimated Closure Risk Score</strong></div>
    <div class="score-num">{escape(displayed_score)}</div>
    <div>Illustrative Category: <strong>{escape(band_label)}</strong> (illustrative visual guide only, not a validated risk threshold)</div>
    <div class="sub-note">This score shows how closely your startup matches patterns of businesses that closed in the historical dataset.</div>
  </div>
  <h2>Your Startup Snapshot</h2>
  <table>
    <tr><th>Item</th><th>Entered Details</th></tr>
    <tr><td>Startup Name</td><td>{escape(assessment['startup_name'] or 'Not specified')}</td></tr>
    <tr><td>Startup Age</td><td>{escape(str(assessment['startup_age']) + ' years' if assessment['startup_age'] is not None else 'Not specified')}</td></tr>
    <tr><td>Location</td><td>{escape(assessment['location'] or 'Not specified')}</td></tr>
    <tr><td>Industry Sector</td><td>{escape(format_industry(assessment['industry']))}</td></tr>
    <tr><td>Total Funding Raised</td><td>MYR {assessment['funding_myr']:,.2f}</td></tr>
    <tr><td>Number of Funding Rounds</td><td>{assessment['funding_rounds']}</td></tr>
    <tr><td>Investors in Each Funding Round</td><td>{escape(rounds_summary)}</td></tr>
    <tr><td>Average Investors per Round</td><td>{float(assessment['avg_participants']):.2f}</td></tr>
    <tr><td>Types of Investors</td><td>{escape(investor_sources)}</td></tr>
    <tr><td>Series Funding Rounds</td><td>{escape(series_summary)}</td></tr>
    <tr><td>Key Milestones Reached</td><td>{assessment['milestones']}</td></tr>
    <tr><td>Number of Professional Relationships</td><td>{assessment['relationships']}</td></tr>
  </table>
  <h2>What Influenced Your Risk Score?</h2>
  <table>
    <tr><th>Business Factor</th><th style="text-align:right">Relative Influence</th></tr>
    {factor_rows}
  </table>
  <p class="sub-note">These percentages show each factor's relative influence on your model prediction, not the percentage chance of business failure.</p>
  <h2>What Should You Review Next?</h2>
  <p class="sub-note">Practical steps to help you review potential business risks. These prompts are general planning guides and do not guarantee lower business failure risk.</p>
  <ul>{review_items}</ul>
  <div class="disclaimer">
    <strong>Important Note:</strong> {escape(SHORT_DISCLAIMER)}
  </div>
</body>
</html>
"""
    return html.encode("utf-8")


def build_whatif_funding_options(funding_myr_val: float) -> list[float]:
    """Build clean MYR funding slider options with exact baseline included and <= 1002 steps."""
    baseline = round(max(0.0, float(funding_myr_val)), 2)
    max_val = max(10_000_000.0, round(baseline * 2.5, -4))
    step = 10_000.0 if max_val <= 10_000_000.0 else max(10_000.0, round(max_val / 500.0, -4))
    n_steps = int(max_val // step)
    opts = {float(i * step) for i in range(n_steps + 1)}
    opts.add(float(max_val))
    opts.add(baseline)
    return sorted(opts)


def format_myr_slider_value(val: float) -> str:
    return f"MYR {val:,.0f}" if float(val).is_integer() else f"MYR {val:,.2f}"


def build_whatif_avg_options(avg_part_val: float) -> list[float]:
    """Build 0.5-step investor-per-round options while preserving exact fractional baseline."""
    baseline = max(0.0, float(avg_part_val))
    max_val = max(16.0, float(int(baseline) + 6))
    n_steps = int(round(max_val * 2.0))
    opts = {round(i * 0.5, 4) for i in range(n_steps + 1)}
    opts.add(baseline)
    return sorted(opts)


def format_avg_slider_value(val: float) -> str:
    v = float(val)
    if isclose(v * 2.0, round(v * 2.0), abs_tol=1e-9):
        return f"{v:.1f}"
    return f"{v:.2f}"


def _reset_whatif_sliders(
    funding_myr_val: float,
    milestones_val: int,
    relationships_val: int,
    rounds_val: int,
    avg_part_val: float,
) -> None:
    st.session_state["whatif_funding_myr"] = round(max(0.0, float(funding_myr_val)), 2)
    st.session_state["whatif_milestones"] = int(milestones_val)
    st.session_state["whatif_relationships"] = int(relationships_val)
    st.session_state["whatif_rounds"] = int(rounds_val)
    st.session_state["whatif_avg_participants"] = float(avg_part_val)


def _navigate_to(page: str) -> None:
    prev = st.session_state.get("active_page")
    st.session_state["active_page"] = page
    if page == "Risk Assessment" and prev != "Risk Assessment":
        st.session_state["inp_startup_age"] = 0
        st.session_state["inp_funding_myr"] = 0.0
        st.session_state.pop("last_baseline_signature", None)


def _ensure_assess_defaults(industries: list[str]) -> None:
    default_ind = "software" if "software" in industries else industries[0]
    defaults: dict[str, Any] = {
        "inp_startup_name": "",
        "inp_industry": default_ind,
        "inp_startup_age": 0,
        "inp_location": "",
        "inp_funding_myr": 0.0,
        "inp_funding_rounds": 1,
        "chk_has_angel": False,
        "chk_has_VC": False,
        "chk_has_roundA": False,
        "chk_has_roundB": False,
        "chk_has_roundC": False,
        "chk_has_roundD": False,
        "chk_no_series_ad": False,
        "inp_milestones": 2,
        "inp_relationships": 0,
    }
    for key, val in defaults.items():
        st.session_state.setdefault(key, val)
    if st.session_state.get("inp_industry") not in industries:
        st.session_state["inp_industry"] = default_ind


def render_hero(tag: str, title: str, subtitle: str) -> None:
    st.html(
        f'<section class="sr-hero">'
        f'<div class="tag">{escape(tag)}</div>'
        f"<h1>{title}</h1>"
        f"<p>{escape(subtitle)}</p>"
        f"</section>"
    )


def render_overview_page() -> None:
    render_hero(
        "EARLY-STAGE BUSINESS INTELLIGENCE",
        "Understand startup risk,<br/>backed by data.",
        "Evaluate your startup's financial and operational health in minutes—get an instant "
        "risk score, clear business drivers, and interactive scenario planning.",
    )

    st.html(
        '<div class="sr-stats">'
        '<div class="sr-stat"><div class="hint">Speed</div><div class="num" style="font-size:24px;color:#6f5ce7">Fast</div><div class="sub">Complete in under 3 minutes</div></div>'
        '<div class="sr-stat"><div class="hint">Clarity</div><div class="num" style="font-size:24px;color:#6f5ce7">Clear</div><div class="sub">Easy-to-read risk score &amp; drivers</div></div>'
        '<div class="sr-stat"><div class="hint">Planning</div><div class="num" style="font-size:24px;color:#6f5ce7">Interactive</div><div class="sub">Test What-If growth scenarios</div></div>'
        '<div class="sr-stat"><div class="hint">Privacy</div><div class="num" style="font-size:24px;color:#6f5ce7">Private</div><div class="sub">No account or login needed</div></div>'
        "</div>"
    )

    st.html(
        '<div class="sr-section-title">'
        "<h2>How StartupRisk works</h2>"
        "<small>Three simple steps · Instant business insights</small>"
        "</div>"
    )

    with st.container(key="layout-overview-steps"):
        c1, c2, c3 = st.columns(3, gap="medium")
        c1.html(
            '<div class="sr-panel">'
            '<span class="sr-chip">01 / BUSINESS PROFILE</span>'
            '<h3 class="sr-panel-title">Share Your Startup Basics</h3>'
            '<p class="sr-panel-desc" style="margin-bottom:0">Enter everyday details about your industry, '
            "funding raised in MYR, completed milestones, and total investors—or enter 0 if you are self-funded.</p>"
            "</div>"
        )
        c2.html(
            '<div class="sr-panel">'
            '<span class="sr-chip">02 / INSTANT RISK SCORE</span>'
            '<h3 class="sr-panel-title">See Your Risk Pattern</h3>'
            '<p class="sr-panel-desc" style="margin-bottom:0">Get a clear, color-coded Estimated Closure '
            "Risk Score alongside plain-English drivers showing what helps or hurts your profile.</p>"
            "</div>"
        )
        c3.html(
            '<div class="sr-panel">'
            '<span class="sr-chip">03 / GROWTH SCENARIOS</span>'
            '<h3 class="sr-panel-title">Plan What-If Scenarios</h3>'
            '<p class="sr-panel-desc" style="margin-bottom:0">Move simple sliders to explore how reaching '
            "new milestones, growing your network, or raising capital shifts your score, then export a summary.</p>"
            "</div>"
        )

    st.write("")
    with st.container(border=True, key="panel-overview-cta"):
        left, right = st.columns([2.5, 1.3], vertical_alignment="center")
        left.html(
            '<h3 class="sr-panel-title" style="margin-bottom:4px">Ready to check your business?</h3>'
            '<p class="sr-panel-desc" style="margin-bottom:0">No account or sign-up required. Your '
            "numbers stay strictly in your current browser session.</p>"
        )
        right.button(
            "GENERATE ASSESSMENT  →",
            type="primary",
            use_container_width=True,
            on_click=_navigate_to,
            args=("Risk Assessment",),
        )

    st.html(
        '<div class="sr-footer-line">StartupRisk · Business Risk Intelligence · For planning and decision support only</div>'
    )


def render_assess_page(artifact: dict[str, Any]) -> None:
    render_hero(
        "BUSINESS RISK ASSESSMENT",
        "Startup Risk Assessment",
        "Answer a few straightforward questions about your business to see your Estimated Closure "
        "Risk Score, key business drivers, and What-If scenarios update live in real time.",
    )

    industries = list(artifact["industry_flags"])
    _ensure_assess_defaults(industries)

    # Card 1: About Your Startup (EXACT SAME INPUTS KEPT)
    with st.container(border=True, key="panel-profile"):
        st.html(
            '<span class="sr-chip">01 / ABOUT YOUR STARTUP</span>'
            '<h3 class="sr-panel-title">About Your Startup</h3>'
            '<p class="sr-panel-desc">Basic details about your company. Name, age, and location '
            "only appear on your summary report and do not affect your score.</p>"
        )
        c1, c2 = st.columns(2, gap="medium")
        startup_name = c1.text_input(
            "Startup Name (Optional)",
            max_chars=100,
            placeholder="e.g. KedaiCloud Sdn Bhd",
            help="Optional name to label your downloadable report.",
            key="inp_startup_name",
        )
        c1.html('<p class="field-hint">Only used to personalize your summary report.</p>')

        industry = c2.selectbox(
            "Industry",
            industries,
            format_func=format_industry,
            help="Choose the sector that best describes what your startup builds or sells.",
            key="inp_industry",
        )
        c2.html('<p class="field-hint">Pick the closest match to your main product or service.</p>')

        startup_age = c1.number_input(
            "Startup Age in Years (0–5, Optional)",
            min_value=0,
            max_value=5,
            step=1,
            help="For your own reference—enter 0 if under 1 year old. Early-stage focus is typically up to 5 years.",
            key="inp_startup_age",
        )
        c1.html('<p class="field-hint">How many years your startup has been operating (for reference only).</p>')

        location = c2.text_input(
            "Location (Optional)",
            max_chars=100,
            placeholder="e.g. Shah Alam, Selangor",
            help="Optional city or state shown on your downloadable report.",
            key="inp_location",
        )
        c2.html('<p class="field-hint">City or state where your startup is based.</p>')

    # Card 2: Funding & Investors
    with st.container(border=True, key="panel-funding"):
        st.html(
            '<span class="sr-chip">02 / FUNDING &amp; INVESTORS</span>'
            '<h3 class="sr-panel-title">Funding &amp; Investors</h3>'
            '<p class="sr-panel-desc">Tell us about the funding you have actually raised so far. '
            "Leave amounts at 0 if you are self-funded or bootstrapped.</p>"
        )
        f1, f2 = st.columns(2, gap="medium")
        funding_myr = f1.number_input(
            "Total Funding Raised (MYR)",
            min_value=0.0,
            step=1.0,
            format="%.2f",
            help=(
                "Enter total funding received to date in Malaysian Ringgit (MYR). "
                f"Converted to USD before scoring at the fixed benchmark rate of "
                f"MYR {FX_MYR_PER_USD:.4f} per USD (Bank Negara Malaysia, {FX_DATE})."
            ),
            key="inp_funding_myr",
        )
        f1.html(
            '<p class="field-hint">Total funding received by your startup so far in Malaysian Ringgit (MYR).</p>'
        )

        funding_rounds = f2.number_input(
            "Number of Funding Rounds",
            min_value=0,
            step=1,
            help="Count each completed fundraising round, including Seed and Series funding. Enter 0 if self-funded.",
            key="inp_funding_rounds",
        )
        f2.html(
            '<p class="field-hint">Total number of completed fundraising rounds, including Seed and Series funding. '
            "Enter 0 if self-funded.</p>"
        )

        # Investors in Each Funding Round (dynamically matches funding_rounds; hidden when 0)
        round_investors: list[int] = []
        if int(funding_rounds) > 0:
            n_rounds = int(funding_rounds)
            with st.expander(
                f"Investors in Each Funding Round ({n_rounds} round{'s' if n_rounds != 1 else ''})",
                expanded=True,
            ):
                st.html(
                    '<p class="field-hint" style="margin-top:0;margin-bottom:0.65rem">'
                    "Enter the number of investors who participated in each completed funding round. "
                    "Count investors participating in each round, even if the same investor participated in multiple rounds."
                    "</p>"
                )
                for pair_start in range(1, n_rounds + 1, 2):
                    r_cols = st.columns(2, gap="medium")
                    for offset in range(2):
                        r_num = pair_start + offset
                        if r_num <= n_rounds:
                            r_key = f"round_inv_{r_num}"
                            st.session_state.setdefault(r_key, 0)
                            cnt = r_cols[offset].number_input(
                                f"Round {r_num} — Number of Investors",
                                min_value=0,
                                step=1,
                                key=r_key,
                            )
                            round_investors.append(int(cnt))
            avg_participants_preview = calculate_avg_participants_from_rounds(
                round_investors, n_rounds
            )
            st.html(
                f'<div class="avg-readonly-pill">Calculated average investors per round: '
                f"{avg_participants_preview:.2f}</div>"
            )
        else:
            avg_participants_preview = 0.0
            st.html(
                '<div class="avg-readonly-pill">Calculated average investors per round: 0.00 '
                "(no funding rounds)</div>"
            )

        # A. Types of Investors (independent Angel Investor & VC Investor checkboxes)
        st.html(
            '<div class="optional-stage-box">'
            '<div class="series-title-row">'
            '<strong style="font-size:12.5px;color:#25263e">A. Types of Investors '
            "(Optional — select all that apply)</strong>"
            '<span class="sr-tip-wrap">'
            f'<span class="sr-tip-icon" tabindex="0" title="{escape(INVESTOR_TYPES_TOOLTIP)}" '
            'aria-label="Types of investors info">?</span>'
            f'<span class="sr-tip-pop">{escape(INVESTOR_TYPES_TOOLTIP)}</span>'
            "</span>"
            "</div>"
            '<p class="field-hint" style="margin-top:0.2rem;margin-bottom:0.45rem">'
            "Select the types of investors who have invested in your startup. Leave blank if none apply."
            "</p></div>"
        )
        has_angel_investor = st.checkbox(
            f"**{INVESTOR_SOURCE_OPTIONS[0][1]}**",
            key="chk_has_angel",
        )
        st.html(f'<p class="source-desc">{escape(INVESTOR_SOURCE_OPTIONS[0][2])}</p>')

        has_vc_investor = st.checkbox(
            f"**{INVESTOR_SOURCE_OPTIONS[1][1]}**",
            key="chk_has_VC",
        )
        st.html(f'<p class="source-desc">{escape(INVESTOR_SOURCE_OPTIONS[1][2])}</p>')

        # B. Series Funding Rounds — compact 2-column checkbox cards + mutually exclusive None option
        st.html(
            '<div class="series-section-head">'
            '<div class="series-title-row">'
            '<span class="series-section-title">B. Series Funding Rounds</span>'
            '<span class="sr-tip-wrap">'
            f'<span class="sr-tip-icon" tabindex="0" title="{escape(SERIES_TOOLTIP)}" aria-label="Series funding info">?</span>'
            f'<span class="sr-tip-pop">{escape(SERIES_TOOLTIP)}</span>'
            "</span>"
            "</div>"
            '<p class="series-question">Which Series funding rounds has your startup received?</p>'
            "<p class=\"series-helper\">Select all completed Series funding rounds based on your startup's official investment records.</p>"
            "</div>"
        )

        r1_left, r1_right = st.columns(2, gap="small")
        with r1_left:
            with st.container(border=True, key="series-card-a"):
                has_round_a = st.checkbox(
                    f"**{SERIES_ROUND_OPTIONS[0][1]}**",
                    key="chk_has_roundA",
                    on_change=_on_series_round_change,
                )
                st.html(f'<p class="series-card-desc">{escape(SERIES_ROUND_OPTIONS[0][2])}</p>')
        with r1_right:
            with st.container(border=True, key="series-card-b"):
                has_round_b = st.checkbox(
                    f"**{SERIES_ROUND_OPTIONS[1][1]}**",
                    key="chk_has_roundB",
                    on_change=_on_series_round_change,
                )
                st.html(f'<p class="series-card-desc">{escape(SERIES_ROUND_OPTIONS[1][2])}</p>')

        r2_left, r2_right = st.columns(2, gap="small")
        with r2_left:
            with st.container(border=True, key="series-card-c"):
                has_round_c = st.checkbox(
                    f"**{SERIES_ROUND_OPTIONS[2][1]}**",
                    key="chk_has_roundC",
                    on_change=_on_series_round_change,
                )
                st.html(f'<p class="series-card-desc">{escape(SERIES_ROUND_OPTIONS[2][2])}</p>')
        with r2_right:
            with st.container(border=True, key="series-card-d"):
                has_round_d = st.checkbox(
                    f"**{SERIES_ROUND_OPTIONS[3][1]}**",
                    key="chk_has_roundD",
                    on_change=_on_series_round_change,
                )
                st.html(f'<p class="series-card-desc">{escape(SERIES_ROUND_OPTIONS[3][2])}</p>')

        with st.container(border=True, key="series-card-none"):
            no_series_funding = st.checkbox(
                f"**{NO_SERIES_LABEL}**",
                key="chk_no_series_ad",
                on_change=_on_no_series_change,
            )
            st.html(f'<p class="series-card-desc">{escape(NO_SERIES_HELPER)}</p>')

    # Card 3: Traction & Business Network (EXACT SAME INPUTS KEPT)
    with st.container(border=True, key="panel-progress"):
        st.html(
            '<span class="sr-chip">03 / TRACTION &amp; NETWORK</span>'
            '<h3 class="sr-panel-title">Traction &amp; Business Network</h3>'
            '<p class="sr-panel-desc">Share your completed business achievements and key '
            "professional connections supporting your startup.</p>"
        )
        p1, p2 = st.columns(2, gap="medium")
        milestones = p1.number_input(
            "Key Milestones Reached",
            min_value=0,
            step=1,
            help="Count major completed milestones such as launching a product, finishing a pilot, or winning key clients.",
            key="inp_milestones",
        )
        p1.html(
            '<p class="field-hint">Completed achievements (e.g., product launch, pilot, key partnership).</p>'
        )

        relationships = p2.number_input(
            "Number of Professional Relationships",
            min_value=0,
            step=1,
            help=(
                "Count people with a formal role in your startup, including current and former members. "
                "Do not include customers, social media followers, casual contacts, or informal business connections."
            ),
            key="inp_relationships",
        )
        p2.html(
            '<p class="field-hint">Total individuals formally associated with your startup, such as founders, '
            "employees, directors, or official advisors. Count each person once.</p>"
        )

    # ===================== REAL-TIME LIVE VALIDATION & SCORING =====================
    series_map, validation_errors = validate_and_map_series_selection(
        has_round_a=has_round_a,
        has_round_b=has_round_b,
        has_round_c=has_round_c,
        has_round_d=has_round_d,
        no_series_funding=no_series_funding,
        funding_rounds=int(funding_rounds),
    )
    has_any_series_choice = no_series_funding or any(
        (has_round_a, has_round_b, has_round_c, has_round_d)
    )

    if validation_errors:
        if not has_any_series_choice:
            st.info(
                "Select your **Series Funding Rounds** status in Section 02 (e.g., **Series A–D** or "
                "**No Series A–D funding received**) to see your risk score and insights update automatically."
            )
        else:
            for err in validation_errors:
                st.error(err)
        return

    selected_funding_flags = combine_funding_flags(
        has_angel=has_angel_investor,
        has_vc=has_vc_investor,
        series_map=series_map,
    )
    avg_part = calculate_avg_participants_from_rounds(round_investors, int(funding_rounds))
    baseline_signature = (
        industry,
        float(funding_myr),
        int(funding_rounds),
        tuple(round_investors),
        tuple(selected_funding_flags),
        int(milestones),
        int(relationships),
    )

    if (
        st.session_state.get("last_baseline_signature") != baseline_signature
        or "last_assessment" not in st.session_state
    ):
        row = build_model_input(
            artifact,
            industry=industry,
            funding_myr=float(funding_myr),
            funding_rounds=int(funding_rounds),
            funding_types=selected_funding_flags,
            milestones=int(milestones),
            relationships=int(relationships),
            round_investors=round_investors,
        )
        score = predict_closure_score(artifact, row)

        baseline_shap: float | None = None
        factors: pd.DataFrame | None = None
        try:
            baseline_shap, factors = load_shap_explainer().explain(row, score)
        except Exception:
            LOGGER.exception("Failed to compute factor breakdown.")

        series_summary_str = format_series_summary(series_map, no_series_funding)
        suggestions = review_suggestions(
            row,
            float(funding_myr),
            score,
            factors=factors,
            series_summary=series_summary_str,
        )
        assessment = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "startup_name": startup_name.strip(),
            "startup_age": int(startup_age) if startup_age is not None else None,
            "location": location.strip(),
            "industry": industry,
            "funding_myr": float(funding_myr),
            "funding_rounds": int(funding_rounds),
            "round_investors": list(round_investors),
            "avg_participants": avg_part,
            "funding_types": list(selected_funding_flags),
            "series_summary": series_summary_str,
            "milestones": int(milestones),
            "relationships": int(relationships),
            "row": row,
            "score": score,
            "baseline_shap": baseline_shap,
            "factors": factors,
            "suggestions": suggestions,
        }
        st.session_state["last_assessment"] = assessment
        st.session_state["last_baseline_signature"] = baseline_signature
        st.session_state["whatif_funding_myr"] = float(funding_myr)
        st.session_state["whatif_milestones"] = int(milestones)
        st.session_state["whatif_relationships"] = int(relationships)
        st.session_state["whatif_rounds"] = int(funding_rounds)
        st.session_state["whatif_avg_participants"] = float(avg_part)
    else:
        assessment = st.session_state["last_assessment"]
        assessment["startup_name"] = startup_name.strip()
        assessment["startup_age"] = int(startup_age) if startup_age is not None else None
        assessment["location"] = location.strip()

    row = assessment["row"]
    score = assessment["score"]
    factors = assessment["factors"]
    displayed_score, _ = format_score_pct(score)
    funding_myr_val = assessment["funding_myr"]
    closed_pct = score * 100.0
    band_cls, band_label, _ = classify_risk_band(score)

    # Restore What-If slider keys safely if returning from another page
    for sk, sval in (
        ("whatif_funding_myr", float(funding_myr_val)),
        ("whatif_milestones", int(assessment["milestones"])),
        ("whatif_relationships", int(assessment["relationships"])),
        ("whatif_rounds", int(assessment["funding_rounds"])),
        ("whatif_avg_participants", float(assessment["avg_participants"])),
    ):
        if sk not in st.session_state:
            st.session_state[sk] = sval

    # ===================== RESULT PAGE LAYOUT (ORDERED 1 -> 5) =====================
    profile_bits = [
        bit
        for bit in (
            assessment["startup_name"] or "Your Startup",
            f"{assessment['startup_age']} yrs" if assessment["startup_age"] else "",
            assessment["location"],
        )
        if bit
    ]
    st.html(
        '<div class="sr-section-title">'
        f'<h2>Assessment Results · {escape(" · ".join(profile_bits))} '
        '<span class="sr-live-badge"><span class="sr-live-dot"></span>Live</span></h2>'
        f'<small>{escape(format_industry(assessment["industry"]))} · MYR {funding_myr_val:,.0f} raised</small>'
        "</div>"
    )

    advisories = friendly_range_advisories(row, funding_myr_val)
    if advisories:
        st.warning(
            "**Heads-up:** " + " ".join(advisories) + " Your score still uses the exact numbers you entered."
        )

    # 1. Estimated Closure Risk Score & 2. What Influenced Your Risk Score? (Primary Visual Emphasis)
    with st.container(key="layout-results-grid"):
        res_col, ins_col = st.columns([1.0, 1.15], gap="medium")

        res_col.html(
            '<div class="sr-panel">'
            '<span class="sr-chip">01 / RISK ASSESSMENT RESULT</span>'
            '<h3 class="sr-panel-title">Estimated Closure Risk Score</h3>'
            f'<div class="sr-score-box {band_cls}">'
            '<div class="label">Estimated Closure Risk Score</div>'
            f'<div class="value">{escape(displayed_score)}</div>'
            f'<div><span class="sr-risk-pill {band_cls}">{escape(band_label)}</span></div>'
            '<div class="sr-band-caption">'
            "Risk categories (&lt;40% Lower, 40–69.9% Moderate, ≥70% High) are illustrative categories "
            "rather than validated risk thresholds, and this score is not a guaranteed probability of "
            "future startup failure.</div>"
            "</div>"
            '<p class="sr-score-explainer">'
            "This score shows how closely your startup matches patterns of businesses that closed in the "
            "historical dataset."
            "</p>"
            '<div class="sr-note">'
            f"<strong>Important limitation</strong><br/>{escape(SHORT_DISCLAIMER)}"
            "</div>"
            "</div>"
        )

        # 2. What Influenced Your Risk Score? — Single ranked purple horizontal bar chart (Top 5)
        influences, inf_status = compute_relative_influences(factors, top_n=5)
        if inf_status == "ok":
            bars_html: list[str] = []
            for item in influences:
                bar_width = min(100.0, max(0.0, float(item["relative_pct"])))
                bars_html.append(
                    '<div class="sr-inf-item">'
                    '<div class="sr-inf-head">'
                    f'<span class="sr-inf-name">{escape(item["label"])}</span>'
                    f'<span class="sr-inf-pct">{escape(item["display_pct"])}</span>'
                    "</div>"
                    '<div class="sr-track sr-inf-track">'
                    f'<div class="sr-fill sr-inf-fill" style="width:{bar_width:.1f}%"></div>'
                    "</div>"
                    "</div>"
                )
            ins_col.html(
                '<div class="sr-panel">'
                '<span class="sr-chip">02 / KEY FACTORS</span>'
                '<h3 class="sr-panel-title">What Influenced Your Risk Score?</h3>'
                '<p class="sr-panel-desc">See how much each business factor contributed to your assessment.</p>'
                f'<div class="sr-inf-list">{"".join(bars_html)}</div>'
                '<div class="sr-inf-footnote">'
                "These percentages show each factor's relative influence on your model prediction, "
                "not the percentage chance of business failure."
                "</div>"
                "</div>"
            )
        elif inf_status == "all_zero":
            ins_col.html(
                '<div class="sr-panel">'
                '<span class="sr-chip">02 / KEY FACTORS</span>'
                '<h3 class="sr-panel-title">What Influenced Your Risk Score?</h3>'
                '<p class="sr-panel-desc">See how much each business factor contributed to your assessment.</p>'
                '<div class="sr-inf-footnote">'
                "All business factors had neutral influence for this entry, so no single factor stood out."
                "</div>"
                "</div>"
            )
        else:
            ins_col.html(
                '<div class="sr-panel">'
                '<span class="sr-chip">02 / KEY FACTORS</span>'
                '<h3 class="sr-panel-title">What Influenced Your Risk Score?</h3>'
                '<p class="sr-panel-desc">See how much each business factor contributed to your assessment.</p>'
                '<div class="sr-inf-footnote">'
                "Factor influence details are currently unavailable for this assessment."
                "</div>"
                "</div>"
            )

    st.write("")
    # 3. What Should You Review Next? (Practical, personalised next steps)
    with st.container(border=True, key="panel-review"):
        review_cards_html = "".join(
            '<div class="sr-review-item">'
            f'<div class="sr-review-title">{escape(topic)}</div>'
            f'<p class="sr-review-body">{escape(advice)}</p>'
            "</div>"
            for topic, advice in assessment["suggestions"]
        )
        st.html(
            '<span class="sr-chip">03 / NEXT STEPS</span>'
            '<h3 class="sr-panel-title">What Should You Review Next?</h3>'
            '<p class="sr-panel-desc">Practical steps to help you review potential business risks.</p>'
            f'<div class="sr-review-grid">{review_cards_html}</div>'
            '<p class="sr-review-footnote">'
            "These practical steps are general planning prompts tailored to your profile and "
            "illustrative risk category. They are not proven solutions to the model's score and "
            "do not guarantee lower business failure risk."
            "</p>"
        )

    st.write("")
    # 4. Explore What-If Scenarios (Optional — Collapsible & Collapsed by Default)
    min_sim_rounds = sum(
        1
        for k in ("has_roundA", "has_roundB", "has_roundC", "has_roundD")
        if k in assessment["funding_types"]
    )
    if int(st.session_state.get("whatif_rounds", assessment["funding_rounds"])) < min_sim_rounds:
        st.session_state["whatif_rounds"] = int(min_sim_rounds)

    with st.expander("Explore What-If Scenarios (Optional)", expanded=False):
        with st.container(key="layout-whatif-body"):
            wh_l, wh_r = st.columns([2.6, 1.15], vertical_alignment="center")
            wh_l.html(
                '<p class="sr-whatif-desc">Try changing your business information to see how the '
                "estimated score changes.</p>"
            )
            wh_r.button(
                "Reset to My Answers",
                key="btn_reset_whatif",
                use_container_width=True,
                on_click=_reset_whatif_sliders,
                args=(
                    float(funding_myr_val),
                    int(assessment["milestones"]),
                    int(assessment["relationships"]),
                    int(assessment["funding_rounds"]),
                    float(assessment["avg_participants"]),
                ),
            )

            funding_opts = build_whatif_funding_options(funding_myr_val)
            cur_wf_funding = round(
                max(0.0, float(st.session_state.get("whatif_funding_myr", funding_myr_val))), 2
            )
            if cur_wf_funding not in funding_opts:
                cur_wf_funding = min(funding_opts, key=lambda x: abs(x - cur_wf_funding))
            st.session_state["whatif_funding_myr"] = cur_wf_funding

            avg_opts = build_whatif_avg_options(float(assessment["avg_participants"]))
            cur_wf_avg = max(
                0.0, float(st.session_state.get("whatif_avg_participants", assessment["avg_participants"]))
            )
            if cur_wf_avg not in avg_opts:
                cur_wf_avg = min(avg_opts, key=lambda x: abs(x - cur_wf_avg))
            st.session_state["whatif_avg_participants"] = cur_wf_avg

            max_milestones_slider = max(12, int(assessment["milestones"]) + 6)
            max_rel_slider = max(40, int(assessment["relationships"]) + 15)
            max_rounds_slider = max(10, int(assessment["funding_rounds"]) + 4)

            w_left, w_right = st.columns([1.2, 1.0], gap="large")
            with w_left:
                sim_funding_myr = st.select_slider(
                    "Total Funding Raised (MYR)",
                    options=funding_opts,
                    format_func=format_myr_slider_value,
                    key="whatif_funding_myr",
                )
                sim_milestones = st.slider(
                    "Key Milestones Reached",
                    min_value=0,
                    max_value=int(max_milestones_slider),
                    step=1,
                    key="whatif_milestones",
                )
                sim_relationships = st.slider(
                    "Number of Professional Relationships",
                    min_value=0,
                    max_value=int(max_rel_slider),
                    step=1,
                    key="whatif_relationships",
                )
                sim_rounds = st.slider(
                    "Number of Funding Rounds",
                    min_value=int(min_sim_rounds),
                    max_value=int(max_rounds_slider),
                    step=1,
                    key="whatif_rounds",
                )
                sim_avg_participants = st.select_slider(
                    "Average Investors per Round",
                    options=avg_opts,
                    format_func=format_avg_slider_value,
                    disabled=(sim_rounds == 0),
                    key="whatif_avg_participants",
                )
                if sim_rounds == 0:
                    st.caption("Treated as 0.0 automatically when Number of Funding Rounds is 0.")

            effective_sim_avg = 0.0 if sim_rounds == 0 else sim_avg_participants
            sim_row = build_model_input(
                artifact,
                industry=assessment["industry"],
                funding_myr=float(sim_funding_myr),
                funding_rounds=sim_rounds,
                funding_types=assessment["funding_types"],
                milestones=sim_milestones,
                relationships=sim_relationships,
                avg_participants=effective_sim_avg,
            )
            sim_score = predict_closure_score(artifact, sim_row)
            sim_displayed, _ = format_score_pct(sim_score)
            sim_pct = sim_score * 100.0
            comparison_sentence, comparison_dir = format_whatif_comparison(score, sim_score)

            with w_right:
                st.html(
                    '<div class="sr-whatif-card">'
                    '<div class="sr-whatif-summary-row">'
                    '<div>'
                    '<div class="sr-whatif-sub">Original Estimated Score</div>'
                    f'<div class="sr-whatif-num muted">{escape(displayed_score)}</div>'
                    "</div>"
                    '<div style="text-align:right">'
                    '<div class="sr-whatif-sub">Simulated Score</div>'
                    f'<div class="sr-whatif-num primary">{escape(sim_displayed)}</div>'
                    "</div>"
                    "</div>"
                    '<div class="sr-whatif-bars">'
                    '<div class="sr-whatif-bar-item">'
                    f'<div class="sr-whatif-bar-label"><span>Original</span><strong>{escape(displayed_score)}</strong></div>'
                    f'<div class="sr-track"><div class="sr-fill sr-whatif-orig" style="width:{min(100.0, closed_pct):.1f}%"></div></div>'
                    "</div>"
                    '<div class="sr-whatif-bar-item">'
                    f'<div class="sr-whatif-bar-label"><span>Simulated</span><strong>{escape(sim_displayed)}</strong></div>'
                    f'<div class="sr-track"><div class="sr-fill sr-inf-fill" style="width:{min(100.0, sim_pct):.1f}%"></div></div>'
                    "</div>"
                    "</div>"
                    f'<div class="sr-whatif-sentence">{escape(comparison_sentence)}</div>'
                    f'<div class="sr-whatif-dir">{escape(comparison_dir)}</div>'
                    '<div class="sr-whatif-note">'
                    "These scenarios show changes in model predictions, not guaranteed improvements in "
                    "actual business outcomes. Adjusting sliders here does not change your original form inputs."
                    "</div>"
                    "</div>"
                )

    st.write("")
    # 5. Download Assessment Report
    with st.container(border=True, key="panel-export"):
        st.html(
            '<span class="sr-chip">05 / EXPORT REPORT</span>'
            '<h3 class="sr-panel-title">Download Assessment Report</h3>'
            '<p class="sr-panel-desc">Save a copy of your startup details, estimated closure risk '
            "score, top influencing factors, and suggested review areas.</p>"
        )
        dl1, dl2 = st.columns(2, gap="medium")
        dl1.download_button(
            label="⬇  Download Summary (CSV)",
            data=build_summary_csv(assessment),
            file_name="startup_risk_assessment_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl2.download_button(
            label="📄  Download Printable Report (HTML)",
            data=build_printable_html_report(assessment),
            file_name="startup_risk_assessment_report.html",
            mime="text/html",
            use_container_width=True,
        )

    st.html(
        '<div class="sr-footer-line">StartupRisk · Business Risk Intelligence · For planning and decision support only</div>'
    )


def render_about_page(study: dict[str, Any]) -> None:
    render_hero(
        "ABOUT STARTUPRISK",
        "About StartupRisk",
        "What StartupRisk does, how to read your risk score, and important planning considerations.",
    )

    with st.container(border=True, key="panel-about"):
        st.html(
            '<span class="sr-chip">FOUNDER GUIDE</span>'
            '<h3 class="sr-panel-title">What StartupRisk Does</h3>'
        )
        st.write(
            "StartupRisk helps early-stage founders and business owners quickly review key "
            "financial and operational health signals. By comparing your funding, business "
            "milestones, industry sector, and investor support against patterns from historical "
            "startup outcomes, it generates an Estimated Closure Risk Score and highlights the "
            "main drivers behind that result."
        )

        st.markdown("**How to Read Your Score**")
        st.markdown(
            "- **Lower Risk Pattern (under 40%):** Your profile aligns more closely with historical "
            "businesses that sustained growth or achieved an exit rather than closing.\n"
            "- **Moderate Risk Pattern (40% to 69.9%):** Your profile shows mixed signals—use the "
            "**What Influenced Your Risk Score?** chart to see which factors contributed most to your score.\n"
            "- **High Risk Pattern (70% and above):** Your profile shares stronger similarities with "
            "historical businesses that closed; use the optional **Explore What-If Scenarios** section to see how different inputs affect the estimate.\n"
            "- *Note: Color bands are an illustrative visual guide only, not externally validated thresholds.*"
        )

        st.html(
            '<div class="sr-note">'
            f"<strong>Planning Disclaimer</strong><br/>{escape(SHORT_DISCLAIMER)}"
            "</div>"
        )

    st.write("")
    with st.expander("Technical Model & Evaluation Reference", expanded=False):
        lock = study["pretest_lock"]
        nested_cv = study["nested_cv"]
        holdout = study["holdout"]
        mi_df = study["mi_screening"]
        ablation = study["ablation"]
        mi_cutoff = float(study["mi_cutoff"]["MI_max_null_95th_pct_cutoff"])

        st.markdown(
            "**Project Title:** Early-Stage Startup Failure Risk Prediction System Using Machine Learning "
            "(UiTM CSP600 FYP · Supervisor: Puan Zuriati binti Ismail @ Khori)\n\n"
            f"- **Locked Model (Pre-Test Selection):** `{lock['model']}` (`{lock['procedure']}`, "
            f"`{int(lock['n_features'])}` eligible features; inference-only from "
            "`13_selected_model_FOR_STREAMLIT_SCHEMA_REVIEW.joblib`).\n"
            "- **Dataset & Split:** Kaggle *Startup Success Prediction* (`923` records, `49` columns; "
            "`labels`: `0 = Closed` [326], `1 = Acquired` [597]); stratified 80:20 split (`seed=42`: "
            "738 development / 185 holdout); 23 rule-excluded columns + 4 excluded `age_*` columns.\n"
            f"- **Background Conversions:** `funding_total_usd = funding_myr / {FX_MYR_PER_USD:.4f}` "
            f"(fixed Bank Negara Malaysia noon middle rate dated **{FX_DATE}**, [BNM link]({FX_SOURCE})); "
            "`avg_participants = sum(investor counts per round) / funding_rounds` (or `0.0` when `funding_rounds == 0`); "
            "all 10 `is_*` binary flags auto-derived from `category_code`.\n"
            "- **Explainability:** Exact probability-space Tree SHAP (`shap.TreeExplainer`, interventional, "
            "25-row training reference `seed=42`, additivity verified within `1e-6`). Original Kaggle definitions "
            "for `relationships` and `avg_participants` remain unverified."
        )

        st.markdown("#### 1. Nested Cross-Validation (5 Outer × 3 Inner Folds)")
        fig_nested = px.bar(
            nested_cv,
            x="procedure",
            y="mean_outer_accuracy",
            color="model",
            barmode="group",
            text_auto=".2f",
            color_discrete_map={"Random Forest": "#65c8b7", "XGBoost": "#6f5ce7"},
            labels={
                "procedure": "Feature Procedure",
                "mean_outer_accuracy": "Mean Outer Accuracy (%)",
                "model": "Algorithm",
            },
        )
        fig_nested.update_layout(height=300, yaxis=dict(range=[60, 86]), margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_nested, use_container_width=True, config={"displayModeBar": False})
        st.dataframe(nested_cv, use_container_width=True, hide_index=True)

        st.markdown("#### 2. Independent 20% Holdout Test (185 Records)")
        fig_hold = px.bar(
            holdout,
            x="procedure",
            y="test_accuracy_pct",
            color="model",
            barmode="group",
            text_auto=".2f",
            color_discrete_map={"Random Forest": "#65c8b7", "XGBoost": "#6f5ce7"},
            labels={
                "procedure": "Feature Procedure",
                "test_accuracy_pct": "Holdout Accuracy (%)",
                "model": "Algorithm",
            },
        )
        fig_hold.update_layout(height=300, yaxis=dict(range=[60, 86]), margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_hold, use_container_width=True, config={"displayModeBar": False})
        st.dataframe(
            holdout[
                [
                    "procedure",
                    "model",
                    "n_features",
                    "test_accuracy_pct",
                    "test_balanced_accuracy_pct",
                    "test_Closed_precision_pct",
                    "test_Closed_recall_pct",
                    "test_Closed_F1_pct",
                    "pretest_locked_choice",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### 3. Mutual Information Screening & Feature Ablation")
        mi_plot = mi_df.iloc[::-1].copy()
        mi_plot["Status"] = mi_plot["passed_MI_threshold"].map(
            {True: "Passed Cutoff", False: "Below Cutoff"}
        )
        fig_mi = px.bar(
            mi_plot,
            x="MI_score",
            y="attribute",
            color="Status",
            orientation="h",
            color_discrete_map={"Passed Cutoff": "#6f5ce7", "Below Cutoff": "#d9d6eb"},
            labels={"MI_score": "Mutual Information", "attribute": "Feature"},
        )
        fig_mi.add_vline(x=mi_cutoff, line_dash="dash", line_color="#e0667b")
        fig_mi.update_layout(height=460, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_mi, use_container_width=True, config={"displayModeBar": False})

        st.dataframe(
            ablation[
                [
                    "configuration",
                    "model",
                    "n_features",
                    "accuracy_mean",
                    "accuracy_sd",
                    "Closed_recall_mean",
                    "Closed_F1_mean",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### 4. 22-Feature Model Input Schema (`13_Streamlit_input_schema_REVIEW.csv`)")
        st.dataframe(study["schema"], use_container_width=True, hide_index=True)

    st.html(
        '<div class="sr-footer-line">StartupRisk · Business Risk Intelligence · For planning and decision support only</div>'
    )


def inject_stepper_hold_script() -> None:
    """Enable continuous press-and-hold auto-repeat on all Streamlit +/- stepper buttons."""
    components.html(
        """
        <script>
        (function () {
          const win = window.parent;
          const doc = win && win.document;
          if (!win || !doc) return;

          if (typeof win.__srStepperHoldCleanup === "function") {
            try {
              win.__srStepperHoldCleanup();
            } catch (_) {}
          }

          const controller = new AbortController();
          const { signal } = controller;

          const INITIAL_DELAY_MS = 280;
          const REPEAT_START_MS = 100;
          const REPEAT_MIN_MS = 35;
          const REPEAT_ACCEL = 0.94;

          const valueDescriptor = Object.getOwnPropertyDescriptor(
            win.HTMLInputElement.prototype,
            "value"
          );
          const nativeValueSetter = valueDescriptor && valueDescriptor.set;

          let active = null;
          let suppressClickBtn = null;
          let suppressClickUntil = 0;

          function countDecimals(str) {
            if (!str || typeof str !== "string") return 0;
            const dot = str.indexOf(".");
            return dot === -1 ? 0 : str.length - dot - 1;
          }

          function formatNumber(val, decimals) {
            return decimals > 0 ? val.toFixed(decimals) : String(Math.round(val));
          }

          function setReactInputValue(input, formatted) {
            if (!nativeValueSetter) return;
            nativeValueSetter.call(input, formatted);
            input.dispatchEvent(new win.Event("input", { bubbles: true }));
          }

          function commitInput(input) {
            if (!input || !input.isConnected) return;
            try {
              input.focus({ preventScroll: true });
            } catch (_) {}
            const enterInit = {
              key: "Enter",
              code: "Enter",
              keyCode: 13,
              which: 13,
              charCode: 13,
              bubbles: true,
              cancelable: true,
            };
            input.dispatchEvent(new win.KeyboardEvent("keydown", enterInit));
            input.dispatchEvent(new win.KeyboardEvent("keypress", enterInit));
            input.dispatchEvent(new win.KeyboardEvent("keyup", enterInit));
            input.dispatchEvent(new win.Event("change", { bubbles: true }));
            win.setTimeout(() => {
              if (input.isConnected && doc.activeElement === input) {
                input.blur();
              }
            }, 0);
          }

          function stepOnce() {
            if (!active) return false;
            const { input, dir, min, max, step, decimals } = active;
            if (!input || !input.isConnected) {
              stopHold(false);
              return false;
            }
            const rawNext = active.current + dir * step;
            const precision = Math.max(decimals, 6);
            let next = Number(rawNext.toFixed(precision));
            if (next < min) next = min;
            if (next > max) next = max;
            if (next === active.current) return false;

            active.current = next;
            active.repeated = true;
            setReactInputValue(input, formatNumber(next, decimals));
            return (dir > 0 && next < max) || (dir < 0 && next > min);
          }

          function scheduleNextTick() {
            if (!active) return;
            active.tickTimer = win.setTimeout(() => {
              if (!active) return;
              const canContinue = stepOnce();
              if (canContinue && active) {
                active.intervalMs = Math.max(REPEAT_MIN_MS, active.intervalMs * REPEAT_ACCEL);
                scheduleNextTick();
              } else if (active) {
                active.tickTimer = null;
              }
            }, active.intervalMs);
          }

          function stopHold(shouldCommit) {
            if (!active) return;
            const state = active;
            active = null;
            if (state.delayTimer) win.clearTimeout(state.delayTimer);
            if (state.tickTimer) win.clearTimeout(state.tickTimer);

            if (state.repeated) {
              suppressClickBtn = state.btn;
              suppressClickUntil = Date.now() + 450;
              if (shouldCommit) {
                commitInput(state.input);
              }
            }
          }

          function startHold(e) {
            if (e.pointerType === "mouse" && e.button !== 0) return;
            const target = e.target;
            const btn =
              target && typeof target.closest === "function"
                ? target.closest(
                    '[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"]'
                  )
                : null;
            if (!btn || btn.disabled) return;

            const container = btn.closest('[data-testid="stNumberInputContainer"]');
            const input = container
              ? container.querySelector('[data-testid="stNumberInputField"], input')
              : null;
            if (!input || input.disabled) return;

            stopHold(false);

            const dir = btn.getAttribute("data-testid") === "stNumberInputStepUp" ? 1 : -1;
            const min =
              input.min !== "" && !Number.isNaN(Number(input.min)) ? Number(input.min) : -Infinity;
            const max =
              input.max !== "" && !Number.isNaN(Number(input.max)) ? Number(input.max) : Infinity;
            const step =
              input.step && input.step !== "any" && Number(input.step) > 0 ? Number(input.step) : 1;
            const decimals = Math.max(countDecimals(input.value), countDecimals(input.step));
            const parsed = Number(input.value);
            const current = Number.isNaN(parsed) ? (Number.isFinite(min) ? min : 0) : parsed;

            active = {
              btn,
              input,
              dir,
              min,
              max,
              step,
              decimals,
              current,
              delayTimer: null,
              tickTimer: null,
              intervalMs: REPEAT_START_MS,
              repeated: false,
            };

            active.delayTimer = win.setTimeout(() => {
              if (!active) return;
              const canContinue = stepOnce();
              if (canContinue && active) {
                scheduleNextTick();
              }
            }, INITIAL_DELAY_MS);
          }

          doc.addEventListener("pointerdown", startHold, { capture: true, signal });
          win.addEventListener("pointerup", () => stopHold(true), { capture: true, signal });
          win.addEventListener("pointercancel", () => stopHold(true), { capture: true, signal });
          win.addEventListener("blur", () => stopHold(true), { signal });
          doc.addEventListener("contextmenu", () => stopHold(true), { capture: true, signal });

          doc.addEventListener(
            "click",
            (e) => {
              if (
                e.isTrusted &&
                suppressClickBtn &&
                Date.now() <= suppressClickUntil &&
                e.target instanceof win.Node &&
                (e.target === suppressClickBtn || suppressClickBtn.contains(e.target))
              ) {
                e.preventDefault();
                e.stopImmediatePropagation();
                suppressClickBtn = null;
              }
            },
            { capture: true, signal }
          );

          win.__srStepperHoldCleanup = () => {
            stopHold(false);
            controller.abort();
          };
        })();
        </script>
        """,
        height=0,
    )


def main() -> None:
    st.set_page_config(
        page_title="StartupRisk — Business Risk Intelligence",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.html(Path(__file__).with_name("dashboard.css"))
    inject_stepper_hold_script()

    try:
        artifact = load_model()
        study = load_study_artifacts()
    except Exception:
        LOGGER.exception("Failed to initialize locked model or study artifacts.")
        st.error(
            "The assessment tool is temporarily unavailable because the saved model files "
            "could not be loaded."
        )
        st.stop()

    if "active_page" not in st.session_state or st.session_state["active_page"] not in {
        k for k, _ in NAV_ITEMS
    }:
        st.session_state["active_page"] = "Overview"

    # Clean Dark Indigo-Violet B2B SaaS Sidebar
    with st.sidebar:
        st.html(
            '<div class="sr-logo">'
            '<span class="sr-logo-symbol">◈</span>'
            "<div>"
            '<div class="sr-brand">StartupRisk</div>'
            '<div class="sr-subtitle">Business Risk Intelligence</div>'
            "</div></div>"
            '<div class="sr-smallhead">Navigation</div>'
        )
        active = st.session_state["active_page"]
        for page_key, page_label in NAV_ITEMS:
            st.button(
                page_label,
                key=f"nav_btn_{page_key}",
                type="primary" if active == page_key else "secondary",
                use_container_width=True,
                on_click=_navigate_to,
                args=(page_key,),
            )

    active = st.session_state["active_page"]
    if active == "Overview":
        render_overview_page()
    elif active == "Risk Assessment":
        render_assess_page(artifact)
    elif active == "About":
        render_about_page(study)


if __name__ == "__main__":
    main()
