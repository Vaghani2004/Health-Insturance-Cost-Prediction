import math
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
import warnings

# 1. Page Configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="Health Insurance Cost Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_joblib_gr"

FEATURE_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]

SEX_MAP = {"female": 0, "f": 0, "0": 0, "male": 1, "m": 1, "1": 1}
SMOKER_MAP = {
    "no": 0,
    "n": 0,
    "false": 0,
    "0": 0,
    "yes": 1,
    "y": 1,
    "true": 1,
    "1": 1,
}
REGION_MAP = {
    "southwest": 1,
    "sw": 1,
    "1": 1,
    "southeast": 2,
    "se": 2,
    "2": 2,
    "northwest": 3,
    "nw": 3,
    "3": 3,
    "northeast": 4,
    "ne": 4,
    "4": 4,
}
REGION_UI_MAP = {
    "Southwest (1)": 1,
    "Southeast (2)": 2,
    "Northwest (3)": 3,
    "Northeast (4)": 4,
}

SEX_REV_MAP = {0: "Female", 1: "Male"}
SMOKER_REV_MAP = {0: "No", 1: "Yes"}
REGION_REV_MAP = {
    1: "Southwest",
    2: "Southeast",
    3: "Northwest",
    4: "Northeast",
}

DEFAULT_INPUT = {
    "hi_age": 25,
    "hi_sex": "Male",
    "hi_bmi": 25.0,
    "hi_children": 0,
    "hi_smoker": "No",
    "hi_region": "Southwest (1)",
}

LOW_COST_PRESET = {
    "hi_age": 22,
    "hi_sex": "Female",
    "hi_bmi": 22.4,
    "hi_children": 0,
    "hi_smoker": "No",
    "hi_region": "Southwest (1)",
}

HIGH_COST_PRESET = {
    "hi_age": 54,
    "hi_sex": "Male",
    "hi_bmi": 36.8,
    "hi_children": 3,
    "hi_smoker": "Yes",
    "hi_region": "Southeast (2)",
}

for key, val in DEFAULT_INPUT.items():
    if key not in st.session_state:
        st.session_state[key] = val


def apply_preset(preset: dict) -> None:
    for k, v in preset.items():
        st.session_state[k] = v


def resolve_dataset_path() -> Path | None:
    for candidate in ("insurance.csv", "insurance_2.csv"):
        path = BASE_DIR / candidate
        if path.exists():
            return path
    matches = sorted(BASE_DIR.glob("insurance*.csv"))
    return matches[0] if matches else None


def resolve_db_path() -> Path:
    preferred = BASE_DIR / "logs" / "insurance_predictions.db"
    try:
        preferred.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(preferred, timeout=15) as conn:
            conn.execute("SELECT 1")
        return preferred
    except Exception:
        return Path(tempfile.gettempdir()) / "insurance_predictions.db"


DATASET_PATH = resolve_dataset_path()
DB_PATH = resolve_db_path()


# ==========================================================
# SQLITE PREDICTION HISTORY DATABASE
# ==========================================================
def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH, timeout=15) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                age INTEGER,
                sex TEXT,
                bmi REAL,
                children INTEGER,
                smoker TEXT,
                region TEXT,
                predicted_annual_cost REAL,
                predicted_monthly_cost REAL,
                cost_tier TEXT
            )
            """)
        conn.commit()


def classify_cost_tier(amount: float) -> tuple[str, str]:
    if amount < 7500:
        return "Low Premium Tier", "Low"
    if amount < 18000:
        return "Moderate Premium Tier", "Moderate"
    return "High Premium Tier", "High"


def save_prediction(
    age: int,
    sex: str,
    bmi: float,
    children: int,
    smoker: str,
    region: str,
    annual_cost: float,
    monthly_cost: float,
    cost_tier: str,
    source: str = "single",
) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH, timeout=15) as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                timestamp, source, age, sex, bmi, children, smoker, region,
                predicted_annual_cost, predicted_monthly_cost, cost_tier
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                source,
                int(age),
                str(sex),
                round(float(bmi), 2),
                int(children),
                str(smoker),
                str(region),
                round(float(annual_cost), 2),
                round(float(monthly_cost), 2),
                str(cost_tier),
            ),
        )
        conn.commit()


def save_batch_predictions(encoded_df: pd.DataFrame, preds: np.ndarray) -> None:
    """Replace only previous batch rows; single predictions remain intact."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for (_, row), pred in zip(encoded_df.iterrows(), preds):
        annual = round(float(pred), 2)
        monthly = round(annual / 12.0, 2)
        _, tier = classify_cost_tier(annual)
        rows.append(
            (
                timestamp,
                "batch",
                int(row["age"]),
                SEX_REV_MAP.get(int(row["sex"]), str(row["sex"])),
                round(float(row["bmi"]), 2),
                int(row["children"]),
                SMOKER_REV_MAP.get(int(row["smoker"]), str(row["smoker"])),
                REGION_REV_MAP.get(int(row["region"]), str(row["region"])),
                annual,
                monthly,
                tier,
            )
        )

    with sqlite3.connect(DB_PATH, timeout=15) as conn:
        conn.execute("DELETE FROM predictions WHERE source = 'batch'")
        conn.executemany(
            """
            INSERT INTO predictions (
                timestamp, source, age, sex, bmi, children, smoker, region,
                predicted_annual_cost, predicted_monthly_cost, cost_tier
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def get_history_summary() -> dict:
    with sqlite3.connect(DB_PATH, timeout=15) as conn:
        cur = conn.execute("""
            SELECT
                COUNT(*),
                COALESCE(AVG(predicted_annual_cost), 0.0),
                COALESCE(SUM(CASE WHEN cost_tier = 'High' THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN cost_tier = 'Moderate' THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN cost_tier = 'Low' THEN 1 ELSE 0 END), 0)
            FROM predictions
            """)
        total, avg_cost, high_c, mod_c, low_c = cur.fetchone()
    return {
        "total": int(total or 0),
        "avg_cost": float(avg_cost or 0.0),
        "high": int(high_c or 0),
        "moderate": int(mod_c or 0),
        "low": int(low_c or 0),
    }


def get_history() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH, timeout=15) as conn:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)


def clear_batch_history() -> None:
    with sqlite3.connect(DB_PATH, timeout=15) as conn:
        conn.execute("DELETE FROM predictions WHERE source = 'batch'")
        conn.commit()


def clear_history() -> None:
    with sqlite3.connect(DB_PATH, timeout=15) as conn:
        conn.execute("DELETE FROM predictions")
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'predictions'")
        conn.commit()


init_db()


# ==========================================================
# DATA, ENCODING & MODEL LOADERS
# ==========================================================
def normalize_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    unnamed_cols = [c for c in df.columns if c.startswith("unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    return df


def _encode_categorical(series: pd.Series, mapping: dict) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.strip().str.lower()
    mapped = cleaned.map(lambda v: mapping.get(v, v))
    return pd.to_numeric(mapped, errors="coerce")


def encode_features_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df_norm = normalize_columns(raw_df)
    missing_cols = [c for c in FEATURE_COLUMNS if c not in df_norm.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    df = df_norm[FEATURE_COLUMNS].copy()
    df["sex"] = _encode_categorical(df["sex"], SEX_MAP)
    df["smoker"] = _encode_categorical(df["smoker"], SMOKER_MAP)
    df["region"] = _encode_categorical(df["region"], REGION_MAP)

    for col in ["age", "bmi", "children"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df.isna().any().any():
        bad_cols = df.columns[df.isna().any()].tolist()
        raise ValueError(
            f"CSV contains missing or invalid values in: {', '.join(bad_cols)}. "
            "Check sex (male/female or 1/0), smoker (yes/no or 1/0), "
            "and region (southwest/southeast/northwest/northeast or 1-4)."
        )

    return df


@st.cache_data
def load_dataset(path_str: str | None) -> pd.DataFrame | None:
    if not path_str:
        return None
    path = Path(path_str)
    if not path.exists():
        return None

    df = normalize_columns(pd.read_csv(path))

    if "sex" in df.columns:
        sex_num = _encode_categorical(df["sex"], SEX_MAP)
        df["sex"] = sex_num.map({0: "female", 1: "male"}).fillna(
            df["sex"].astype(str).str.strip().str.lower()
        )
    if "smoker" in df.columns:
        smoker_num = _encode_categorical(df["smoker"], SMOKER_MAP)
        df["smoker"] = smoker_num.map({0: "no", 1: "yes"}).fillna(
            df["smoker"].astype(str).str.strip().str.lower()
        )
    if "region" in df.columns:
        region_num = _encode_categorical(df["region"], REGION_MAP)
        df["region"] = region_num.map(
            {1: "southwest", 2: "southeast", 3: "northwest", 4: "northeast"}
        ).fillna(df["region"].astype(str).str.strip().str.lower())

    for col in ["age", "bmi", "children", "charges"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.dropna(
        subset=[c for c in FEATURE_COLUMNS if c in df.columns]
    ).reset_index(drop=True)


@st.cache_resource
def load_or_train_model(dataset_path_str: str | None):
    if MODEL_PATH.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                loaded = joblib.load(MODEL_PATH)
            return loaded, "Loaded from model_joblib_gr"
        except Exception:
            pass

    df = load_dataset(dataset_path_str)
    if df is None or "charges" not in df.columns:
        raise FileNotFoundError(
            "Neither 'model_joblib_gr' nor a training CSV with 'charges' was found."
        )
    X_full = encode_features_df(df)
    y_full = df["charges"]
    gb_model = GradientBoostingRegressor(random_state=42)
    gb_model.fit(X_full, y_full)
    return gb_model, "Auto-trained GradientBoostingRegressor"


@st.cache_data
def compute_model_benchmarks(df: pd.DataFrame) -> dict:
    clean_df = df.dropna(subset=["charges"]).reset_index(drop=True)
    X = encode_features_df(clean_df)
    y = clean_df["charges"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
        "Linear Regression": LinearRegression(),
        "Support Vector Regressor": SVR(),
    }

    leaderboard = []
    gb_preds = None
    gb_importances = []

    for name, est in candidates.items():
        est.fit(X_train, y_train)
        preds = est.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        leaderboard.append(
            {
                "Algorithm": name,
                "R2 Score": round(float(r2), 4),
                "MAE (₹)": round(float(mae), 2),
                "RMSE (₹)": round(float(rmse), 2),
            }
        )

        if name == "Gradient Boosting":
            gb_preds = preds
            gb_importances = sorted(
                [
                    {"Feature": col, "Importance": round(float(imp), 4)}
                    for col, imp in zip(FEATURE_COLUMNS, est.feature_importances_)
                ],
                key=lambda x: x["Importance"],
                reverse=True,
            )

    leaderboard.sort(key=lambda x: x["R2 Score"], reverse=True)

    encoded_full = X.copy()
    encoded_full["charges"] = y.values
    corr_df = encoded_full.corr().round(2)

    return {
        "leaderboard": leaderboard,
        "y_test": y_test.values.tolist(),
        "gb_preds": gb_preds.tolist() if gb_preds is not None else [],
        "feature_importances": gb_importances,
        "corr_columns": corr_df.columns.tolist(),
        "corr_values": corr_df.values.tolist(),
    }


def build_cost_gauge(amount: float) -> go.Figure:
    max_scale = max(65000.0, round(amount * 1.15, -3))
    if amount < 7500:
        bar_color = "#10b981"
    elif amount < 18000:
        bar_color = "#f59e0b"
    else:
        bar_color = "#ef4444"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=amount,
            number={"prefix": "₹ ", "valueformat": ",.0f", "font": {"size": 32}},
            title={"text": "Estimated Annual Premium", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, max_scale], "tickprefix": "₹"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(148, 163, 184, 0.12)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 7500], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [7500, 18000], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [18000, max_scale], "color": "rgba(239, 68, 68, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#334155", "width": 3},
                    "thickness": 0.8,
                    "value": 13270,
                },
            },
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(t=42, b=10, l=25, r=25),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def get_bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25.0:
        return "Normal"
    if bmi < 30.0:
        return "Overweight"
    return "Obese"


def evaluate_cost_drivers(
    age: int, bmi: float, smoker: int, children: int
) -> list[tuple[str, str]]:
    notes = []
    if smoker == 1:
        notes.append(
            (
                "error",
                "Smoking Status: Active smoker — this is the single strongest driver of higher insurance premiums.",
            )
        )
    if bmi >= 30.0:
        notes.append(
            (
                "warning",
                f"High BMI ({bmi:.1f} – Obese): BMI ≥ 30 significantly increases estimated annual costs, especially alongside smoking.",
            )
        )
    elif bmi >= 25.0:
        notes.append(
            (
                "info",
                f"BMI ({bmi:.1f} – Overweight): Maintaining a BMI below 25 generally lowers long-term premium risk.",
            )
        )
    if age >= 50:
        notes.append(
            (
                "warning",
                f"Age Factor ({age} years): Premiums scale upward steadily with age.",
            )
        )
    if children >= 3:
        notes.append(
            (
                "info",
                f"Dependents ({children} children): Additional dependents contribute moderately to total family coverage cost.",
            )
        )
    if not notes:
        notes.append(
            (
                "success",
                "Favourable Risk Profile: Non-smoker with healthy BMI and low age-related premium load.",
            )
        )
    return notes


# Load model & dataset once
dataset_path_str = str(DATASET_PATH) if DATASET_PATH else None
try:
    model, model_status = load_or_train_model(dataset_path_str)
except Exception as e:
    st.error(f"Error initializing model: {e}")
    st.stop()

dataset_df = load_dataset(dataset_path_str)

# ==========================================================
# CUSTOM STYLES & MODERN HERO HEADER
# ==========================================================
st.markdown(
    """
    <style>
        header[data-testid="stHeader"] {
            display: none !important;
        }
        [data-testid="stToolbar"] {
            display: none !important;
        }
        .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 1.4rem !important;
            padding-bottom: 2.2rem !important;
        }

        .hi-header {
            background: linear-gradient(135deg, #0f172a 0%, #064e3b 55%, #059669 100%);
            padding: 1.45rem 2rem;
            border-radius: 16px;
            color: #ffffff;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
            margin-top: 0;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        }
        .hi-brand {
            display: flex;
            align-items: center;
            gap: 1rem;
        }
        .hi-icon {
            font-size: 2rem;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.24);
            width: 56px;
            height: 56px;
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .hi-title {
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin: 0;
            color: #ffffff;
        }
        .hi-subtitle {
            font-size: 0.94rem;
            color: #d1fae5;
            margin-top: 0.2rem;
        }
        .hi-badges {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            flex-wrap: wrap;
        }
        .hi-pill {
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.22);
            padding: 0.42rem 0.9rem;
            border-radius: 999px;
            font-size: 0.83rem;
            font-weight: 500;
            color: #f8fafc;
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #34d399;
            box-shadow: 0 0 8px #34d399;
            display: inline-block;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 1rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 0.96rem;
            font-weight: 600;
            padding: 0.55rem 0.9rem;
        }
        [data-testid="stMetric"] {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            padding: 0.85rem 1rem;
            border-radius: 12px;
        }
        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
            white-space: nowrap;
        }
    </style>

    <div class="hi-header">
        <div class="hi-brand">
            <div class="hi-icon">🏥</div>
            <div>
                <div class="hi-title">Health Insurance Cost Predictor</div>
                <div class="hi-subtitle">AI-Powered Medical Insurance Premium Estimator &amp; Analytics Dashboard</div>
            </div>
        </div>
        <div class="hi-badges">
            <span class="hi-pill">📈 Gradient Boosting</span>
            <span class="hi-pill">📋 6 Input Features</span>
            <span class="hi-pill"><span class="status-dot"></span>Model Ready</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================================
# SIDEBAR: PRESETS, ENCODING GUIDE & MODEL INFO
# ==========================================================
with st.sidebar:
    st.markdown("### ⚡ Quick Profile Presets")
    st.caption("Auto-fill the Single Prediction form for instant testing:")

    p_col1, p_col2 = st.columns(2)
    with p_col1:
        if st.button("🟢 Low Cost", width="stretch"):
            apply_preset(LOW_COST_PRESET)
            st.rerun()
    with p_col2:
        if st.button("🔴 High Cost", width="stretch"):
            apply_preset(HIGH_COST_PRESET)
            st.rerun()

    if st.button("🔄 Reset Defaults", width="stretch"):
        apply_preset(DEFAULT_INPUT)
        st.rerun()

    st.divider()

    with st.expander("📋 Feature & CSV Encoding Guide", expanded=False):
        st.markdown("""
            **Sex (`sex`)**
            - `female` or `0`
            - `male` or `1`

            **Smoker (`smoker`)**
            - `no` or `0`
            - `yes` or `1`

            **Region (`region`)**
            - `southwest` or `1`
            - `southeast` or `2`
            - `northwest` or `3`
            - `northeast` or `4`

            **BMI Reference**
            - `< 18.5` – Underweight
            - `18.5 – 24.9` – Normal
            - `25.0 – 29.9` – Overweight
            - `≥ 30.0` – Obese
            """)

    st.divider()
    st.caption(f"**Model Status:** {model_status}")
    if DATASET_PATH:
        st.caption(f"**Active Dataset:** `{DATASET_PATH.name}`")
    st.caption(
        "**Note:** Estimates are AI-generated from historical insurance records for analytical and educational purposes."
    )

# ==========================================================
# MAIN 4-TAB NAVIGATION
# ==========================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔍 Single Prediction",
        "📂 Batch Prediction",
        "🕒 Prediction History & Dataset",
        "📊 Visualization",
    ]
)

# ==========================================================
# TAB 1: SINGLE PREDICTION
# ==========================================================
with tab1:
    with st.container(border=True):
        st.subheader("👤 Personal Information")
        col1, col2, col3 = st.columns(3)

        with col1:
            p1 = st.number_input(
                "Age", min_value=18, max_value=100, step=1, key="hi_age"
            )
        with col2:
            s1 = st.selectbox("Sex", ("Male", "Female"), key="hi_sex")
            p2 = 1 if s1 == "Male" else 0
        with col3:
            p3 = st.number_input(
                "BMI", min_value=10.0, max_value=60.0, step=0.1, key="hi_bmi"
            )

        st.divider()

        st.subheader("📊 Demographics & Lifestyle")
        col4, col5, col6 = st.columns(3)

        with col4:
            p4 = st.number_input(
                "Children/Dependents",
                min_value=0,
                max_value=10,
                step=1,
                key="hi_children",
            )
        with col5:
            s2 = st.selectbox("Smoker", ("Yes", "No"), key="hi_smoker")
            p5 = 1 if s2 == "Yes" else 0
        with col6:
            region_choice = st.selectbox(
                "Region", list(REGION_UI_MAP.keys()), key="hi_region"
            )
            p6 = REGION_UI_MAP[region_choice]

        st.markdown("<br>", unsafe_allow_html=True)
        _, center_col, _ = st.columns([1, 1, 1])
        with center_col:
            predict_button = st.button(
                "Calculate Premium ➔", width="stretch", type="primary"
            )

    if predict_button:
        input_df = pd.DataFrame(
            [[p1, p2, p3, p4, p5, p6]],
            columns=FEATURE_COLUMNS,
        )

        estimated_annual = max(0.0, float(model.predict(input_df)[0]))
        estimated_monthly = estimated_annual / 12.0
        cost_tier, tier_short = classify_cost_tier(estimated_annual)

        save_prediction(
            age=p1,
            sex=s1,
            bmi=p3,
            children=p4,
            smoker=s2,
            region=region_choice.split(" (")[0],
            annual_cost=estimated_annual,
            monthly_cost=estimated_monthly,
            cost_tier=tier_short,
            source="single",
        )

        st.markdown("### 💰 Estimated Insurance Premium")
        with st.container(border=True):
            r_col1, r_col2 = st.columns([1, 1.35])

            with r_col1:
                st.plotly_chart(build_cost_gauge(estimated_annual), width="stretch")

            with r_col2:
                m_a, m_b = st.columns(2)
                m_a.metric(
                    label="Annual Insurance Amount",
                    value=f"₹ {estimated_annual:,.2f}",
                )
                m_b.metric(
                    label="Monthly Equivalent",
                    value=f"₹ {estimated_monthly:,.2f}",
                )

                if estimated_annual >= 18000:
                    st.error(f"⚠️ Cost Classification: {cost_tier}")
                elif estimated_annual >= 7500:
                    st.warning(f"🟡 Cost Classification: {cost_tier}")
                else:
                    st.success(f"✅ Cost Classification: {cost_tier}")

                st.markdown("**Key Cost Factor Observations:**")
                for level, msg in evaluate_cost_drivers(p1, p3, p5, p4):
                    if level == "error":
                        st.error(msg)
                    elif level == "warning":
                        st.warning(msg)
                    elif level == "info":
                        st.info(msg)
                    else:
                        st.success(msg)

                timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                report_text = "\n".join(
                    [
                        "Health Insurance Cost Predictor - Estimate Summary",
                        f"Generated At: {timestamp_str}",
                        "-" * 52,
                        f"Estimated Annual Premium : ₹ {estimated_annual:,.2f}",
                        f"Estimated Monthly Cost   : ₹ {estimated_monthly:,.2f}",
                        f"Cost Tier                : {cost_tier}",
                        "-" * 52,
                        "Customer Profile:",
                        f"  Age       : {p1} years",
                        f"  Sex       : {s1}",
                        f"  BMI       : {p3:.1f} ({get_bmi_category(p3)})",
                        f"  Children  : {p4}",
                        f"  Smoker    : {s2}",
                        f"  Region    : {region_choice}",
                    ]
                )

                st.download_button(
                    label="📄 Download Estimate Summary (.txt)",
                    data=report_text.encode("utf-8"),
                    file_name="insurance_cost_estimate.txt",
                    mime="text/plain",
                )

# ==========================================================
# TAB 2: BATCH PREDICTION
# ==========================================================
with tab2:
    st.subheader("Batch Health Insurance Cost Prediction")
    st.caption(
        "Upload a CSV file containing multiple customer records. Required columns: "
        + ", ".join(f"`{c}`" for c in FEATURE_COLUMNS)
        + ". Supports both text labels (`male/female`, `yes/no`, `southwest`) and numeric codes."
    )

    sample_batch_df = pd.DataFrame(
        [
            {
                "age": 28,
                "sex": "female",
                "bmi": 24.5,
                "children": 1,
                "smoker": "no",
                "region": "southwest",
            },
            {
                "age": 45,
                "sex": "male",
                "bmi": 33.2,
                "children": 2,
                "smoker": "yes",
                "region": "southeast",
            },
            {
                "age": 52,
                "sex": "female",
                "bmi": 29.1,
                "children": 0,
                "smoker": "no",
                "region": "northwest",
            },
        ]
    )

    with st.container(border=True):
        b_col1, b_col2 = st.columns([2, 1])
        with b_col1:
            uploaded_file = st.file_uploader(
                "Upload Customer Records CSV", type=["csv"]
            )
        with b_col2:
            st.write("")
            st.write("")
            st.download_button(
                label="📄 Download Sample CSV Template",
                data=sample_batch_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_insurance_customers.csv",
                mime="text/csv",
                width="stretch",
            )

    if uploaded_file is None:
        # Cancel / remove CSV resets Tab 2 results only (saved SQLite history stays intact)
        st.session_state.pop("insurance_batch_results", None)
        st.session_state.pop("insurance_batch_file_id", None)
    else:
        current_file_id = (uploaded_file.name, uploaded_file.size)
        if st.session_state.get("insurance_batch_file_id") != current_file_id:
            st.session_state.pop("insurance_batch_results", None)
            st.session_state["insurance_batch_file_id"] = current_file_id

        try:
            raw_batch_df = normalize_columns(pd.read_csv(uploaded_file))
            st.write(f"**Uploaded rows:** `{len(raw_batch_df):,}`")
            st.dataframe(raw_batch_df.head(5), width="stretch", hide_index=True)

            if st.button("🚀 Run Batch Prediction", type="primary"):
                encoded_batch = encode_features_df(raw_batch_df)
                preds = np.maximum(0.0, model.predict(encoded_batch))

                # Replace old batch rows only; single predictions stay intact
                save_batch_predictions(encoded_batch, preds)

                output_df = raw_batch_df.copy()
                output_df["predicted_annual_cost"] = np.round(preds, 2)
                output_df["predicted_monthly_cost"] = np.round(preds / 12.0, 2)
                output_df["cost_tier"] = pd.cut(
                    preds,
                    bins=[-1, 7500, 18000, float("inf")],
                    labels=["Low", "Moderate", "High"],
                ).astype(str)

                st.session_state["insurance_batch_results"] = output_df
                st.success(
                    f"Completed predictions for {len(output_df):,} customers (latest batch updated in Prediction History)."
                )

        except ValueError as ve:
            st.error(f"Validation Error: {ve}")
        except Exception as e:
            st.error(f"Failed to process CSV: {e}")

        if "insurance_batch_results" in st.session_state:
            res_df = st.session_state["insurance_batch_results"]

            st.divider()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Customers", f"{len(res_df):,}")
            k2.metric(
                "Average Annual Cost",
                f"₹ {res_df['predicted_annual_cost'].mean():,.2f}",
            )
            k3.metric(
                "Highest Estimate",
                f"₹ {res_df['predicted_annual_cost'].max():,.2f}",
            )
            k4.metric(
                "Total Annual Portfolio",
                f"₹ {res_df['predicted_annual_cost'].sum():,.0f}",
            )

            tier_filter = st.selectbox(
                "Filter Results by Cost Tier", ["All", "Low", "Moderate", "High"]
            )
            view_df = (
                res_df
                if tier_filter == "All"
                else res_df[res_df["cost_tier"] == tier_filter]
            )

            st.dataframe(view_df, width="stretch", hide_index=True)

            st.download_button(
                label="⬇️ Download Updated CSV with Predictions",
                data=res_df.to_csv(index=False).encode("utf-8"),
                file_name="health_insurance_batch_predictions.csv",
                mime="text/csv",
            )

# ==========================================================
# TAB 3: PREDICTION HISTORY (SQLITE) & REFERENCE DATASET
# ==========================================================
with tab3:
    view_options = [
        "🕒 Prediction History (Saved)",
        "🗂️ Reference Dataset (CSV)",
    ]
    if hasattr(st, "segmented_control"):
        view_mode = (
            st.segmented_control(
                "Select Data View",
                options=view_options,
                default=view_options[0],
                label_visibility="collapsed",
            )
            or view_options[0]
        )
    else:
        view_mode = st.radio(
            "Select Data View",
            options=view_options,
            horizontal=True,
            label_visibility="collapsed",
        )

    if view_mode == view_options[0]:
        hdr_col, btn_col1, btn_col2, btn_col3 = st.columns(
            [2.6, 1.0, 1.0, 1.0], vertical_alignment="center"
        )
        with hdr_col:
            st.markdown(
                "<h3 style='margin: 0; padding: 0;'>Prediction History &amp; Estimate Analytics</h3>",
                unsafe_allow_html=True,
            )
        with btn_col1:
            if st.button("🔄 Refresh", width="stretch"):
                st.rerun()
        with btn_col2:
            if st.button("🧹 Clear Batch", width="stretch"):
                clear_batch_history()
                st.rerun()
        with btn_col3:
            if st.button("🗑️ Clear All", width="stretch"):
                clear_history()
                st.rerun()

        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

        summary = get_history_summary()
        total_preds = summary["total"]

        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Total Predictions", f"{total_preds:,}")
        h2.metric("Average Annual Cost", f"₹ {summary['avg_cost']:,.2f}")
        h3.metric("High Cost Tier", f"{summary['high']:,}")
        h4.metric("Low Cost Tier", f"{summary['low']:,}")

        if total_preds == 0:
            st.info(
                "No prediction records found yet. Calculate a premium in Tab 1 (Single Prediction) or Tab 2 (Batch Prediction) to see it recorded here."
            )
        else:
            hist_df = get_history()

            ch_col1, ch_col2 = st.columns(2)
            with ch_col1:
                tier_counts = pd.DataFrame(
                    {
                        "Cost Tier": ["Low", "Moderate", "High"],
                        "Count": [
                            summary["low"],
                            summary["moderate"],
                            summary["high"],
                        ],
                    }
                )
                pie_fig = px.pie(
                    tier_counts,
                    names="Cost Tier",
                    values="Count",
                    title="Cost Tier Breakdown",
                    hole=0.45,
                    color="Cost Tier",
                    color_discrete_map={
                        "Low": "#10b981",
                        "Moderate": "#f59e0b",
                        "High": "#ef4444",
                    },
                )
                pie_fig.update_layout(height=350, margin=dict(t=45, b=10, l=10, r=10))
                st.plotly_chart(pie_fig, width="stretch")

            with ch_col2:
                trend_df = hist_df.head(500).sort_values("id", ascending=True)
                trend_fig = px.scatter(
                    trend_df,
                    x="id",
                    y="predicted_annual_cost",
                    color="cost_tier",
                    symbol="source",
                    hover_data=[
                        "age",
                        "sex",
                        "bmi",
                        "smoker",
                        "region",
                        "timestamp",
                    ],
                    title="Predicted Annual Premium Timeline (Latest 500)",
                    labels={
                        "id": "Prediction ID",
                        "predicted_annual_cost": "Predicted Annual Cost (₹)",
                        "cost_tier": "Cost Tier",
                    },
                    color_discrete_map={
                        "Low": "#10b981",
                        "Moderate": "#f59e0b",
                        "High": "#ef4444",
                    },
                )
                trend_fig.add_hline(
                    y=18000,
                    line_dash="dash",
                    line_color="#ef4444",
                    annotation_text="High Tier (₹18,000)",
                )
                trend_fig.update_layout(height=350, margin=dict(t=45, b=10, l=10, r=10))
                st.plotly_chart(trend_fig, width="stretch")

            def reset_history_filters() -> None:
                st.session_state["hist_src"] = "All"
                st.session_state["hist_tier"] = "All"
                st.session_state["hist_smoker"] = "All"
                st.session_state["hist_region"] = "All"

            for fk in ("hist_src", "hist_tier", "hist_smoker", "hist_region"):
                if fk not in st.session_state:
                    st.session_state[fk] = "All"

            with st.container(border=True):
                hf_l, hf_r = st.columns([4, 1], vertical_alignment="center")
                with hf_l:
                    st.markdown(
                        "<h4 style='margin: 0; padding: 0;'>🔎 Filter Saved Predictions</h4>",
                        unsafe_allow_html=True,
                    )
                with hf_r:
                    st.button(
                        "🔄 Reset Filters",
                        on_click=reset_history_filters,
                        key="btn_reset_hist",
                        width="stretch",
                    )

                f1, f2, f3, f4 = st.columns(4)
                with f1:
                    source_filter = st.selectbox(
                        "Source", ["All", "single", "batch"], key="hist_src"
                    )
                with f2:
                    tier_hist_filter = st.selectbox(
                        "Cost Tier",
                        ["All", "Low", "Moderate", "High"],
                        key="hist_tier",
                    )
                with f3:
                    smoker_hist_opts = ["All"] + sorted(
                        hist_df["smoker"].dropna().astype(str).unique().tolist()
                    )
                    smoker_hist_filter = st.selectbox(
                        "Smoker", smoker_hist_opts, key="hist_smoker"
                    )
                with f4:
                    region_hist_opts = ["All"] + sorted(
                        hist_df["region"].dropna().astype(str).unique().tolist()
                    )
                    region_hist_filter = st.selectbox(
                        "Region", region_hist_opts, key="hist_region"
                    )

            filtered_hist = hist_df.copy()
            if source_filter != "All":
                filtered_hist = filtered_hist[filtered_hist["source"] == source_filter]
            if tier_hist_filter != "All":
                filtered_hist = filtered_hist[
                    filtered_hist["cost_tier"] == tier_hist_filter
                ]
            if smoker_hist_filter != "All":
                filtered_hist = filtered_hist[
                    filtered_hist["smoker"] == smoker_hist_filter
                ]
            if region_hist_filter != "All":
                filtered_hist = filtered_hist[
                    filtered_hist["region"] == region_hist_filter
                ]

            exp_l, exp_r = st.columns([3, 1], vertical_alignment="center")
            with exp_l:
                st.write(
                    f"Showing **`{len(filtered_hist):,}`** of `{total_preds:,}` saved predictions"
                )
            with exp_r:
                st.download_button(
                    label="⬇️ Export History CSV",
                    data=filtered_hist.to_csv(index=False).encode("utf-8"),
                    file_name="insurance_prediction_history.csv",
                    mime="text/csv",
                    width="stretch",
                )

            st.dataframe(filtered_hist, width="stretch", hide_index=True)

    else:
        ds_label = DATASET_PATH.name if DATASET_PATH else "insurance.csv"
        st.subheader(f"Reference Dataset Explorer (`{ds_label}`)")

        if dataset_df is None or dataset_df.empty:
            st.warning(
                "Dataset file (`insurance.csv` or `insurance_2.csv`) was not found beside `health_insurance.py`."
            )
        else:
            sex_clean = dataset_df["sex"].astype(str).str.strip().str.lower()
            smoker_clean = dataset_df["smoker"].astype(str).str.strip().str.lower()
            region_clean = dataset_df["region"].astype(str).str.strip().str.lower()

            sex_opts = sorted(sex_clean.dropna().unique().tolist())
            smoker_opts = sorted(smoker_clean.dropna().unique().tolist())
            region_opts = sorted(region_clean.dropna().unique().tolist())

            min_age = int(dataset_df["age"].min())
            max_age = int(dataset_df["age"].max())
            min_bmi = math.floor(float(dataset_df["bmi"].min()) * 10) / 10
            max_bmi = math.ceil(float(dataset_df["bmi"].max()) * 10) / 10

            def reset_dataset_filters() -> None:
                st.session_state["ds_sex"] = []
                st.session_state["ds_smoker"] = []
                st.session_state["ds_region"] = []
                st.session_state["ds_age"] = (min_age, max_age)
                st.session_state["ds_bmi"] = (min_bmi, max_bmi)

            if "ds_sex" not in st.session_state:
                st.session_state["ds_sex"] = []
            if "ds_smoker" not in st.session_state:
                st.session_state["ds_smoker"] = []
            if "ds_region" not in st.session_state:
                st.session_state["ds_region"] = []
            if "ds_age" not in st.session_state:
                st.session_state["ds_age"] = (min_age, max_age)
            if "ds_bmi" not in st.session_state:
                st.session_state["ds_bmi"] = (min_bmi, max_bmi)

            with st.container(border=True):
                hdr_l, hdr_r = st.columns([4, 1], vertical_alignment="center")
                with hdr_l:
                    st.markdown(
                        "<h4 style='margin: 0; padding: 0;'>🔎 Filter Dataset Records</h4>",
                        unsafe_allow_html=True,
                    )
                with hdr_r:
                    st.button(
                        "🔄 Reset Filters",
                        on_click=reset_dataset_filters,
                        key="btn_reset_ds",
                        width="stretch",
                    )

                f1, f2, f3 = st.columns(3)
                with f1:
                    sel_sex = st.multiselect(
                        "Sex", sex_opts, key="ds_sex", placeholder="All"
                    )
                with f2:
                    sel_smoker = st.multiselect(
                        "Smoker", smoker_opts, key="ds_smoker", placeholder="All"
                    )
                with f3:
                    sel_region = st.multiselect(
                        "Region", region_opts, key="ds_region", placeholder="All"
                    )

                f4, f5 = st.columns(2)
                with f4:
                    age_range = st.slider(
                        "Age Range",
                        min_value=min_age,
                        max_value=max_age,
                        step=1,
                        key="ds_age",
                    )
                with f5:
                    bmi_range = st.slider(
                        "BMI Range",
                        min_value=min_bmi,
                        max_value=max_bmi,
                        step=0.1,
                        key="ds_bmi",
                    )

            mask = dataset_df["age"].between(age_range[0], age_range[1]) & dataset_df[
                "bmi"
            ].between(bmi_range[0], bmi_range[1])
            if sel_sex:
                mask &= sex_clean.isin(sel_sex)
            if sel_smoker:
                mask &= smoker_clean.isin(sel_smoker)
            if sel_region:
                mask &= region_clean.isin(sel_region)

            filtered_data = dataset_df[mask]

            bar_l, bar_r = st.columns([3, 1], vertical_alignment="center")
            with bar_l:
                st.write(
                    f"Showing **`{len(filtered_data):,}`** of `{len(dataset_df):,}` records"
                )
            with bar_r:
                st.download_button(
                    label="⬇️ Download Filtered CSV",
                    data=filtered_data.to_csv(index=False).encode("utf-8"),
                    file_name="filtered_insurance_dataset.csv",
                    mime="text/csv",
                    width="stretch",
                )

            st.dataframe(filtered_data, width="stretch", hide_index=True)

            with st.expander("📈 Summary Statistics (Filtered Data)", expanded=False):
                if filtered_data.empty:
                    st.info("No records match the current filter selection.")
                else:
                    st.dataframe(
                        filtered_data.describe(include="all").T.astype(str),
                        width="stretch",
                    )

# ==========================================================
# TAB 4: ADVANCED VISUALIZATION & MODEL INSIGHTS
# ==========================================================
with tab4:
    if dataset_df is None or "charges" not in dataset_df.columns:
        st.warning(
            "Dataset with a `charges` column (`insurance.csv` or `insurance_2.csv`) was not found beside `health_insurance.py`."
        )
    else:
        bench = compute_model_benchmarks(dataset_df)
        lb_df = pd.DataFrame(bench["leaderboard"])

        # ------------------------------------------------------
        # SECTION 1: MODEL EVALUATION & BENCHMARKING
        # ------------------------------------------------------
        st.markdown("### 1. Model Performance & Feature Importance")
        ev_col1, ev_col2 = st.columns(2)

        with ev_col1:
            lb_fig = px.bar(
                lb_df.sort_values("R2 Score", ascending=True),
                x="R2 Score",
                y="Algorithm",
                orientation="h",
                text="R2 Score",
                title="Algorithm Benchmark (R² Score – 80/20 Split)",
                color="R2 Score",
                color_continuous_scale="Teal",
            )
            lb_fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            lb_fig.update_layout(
                height=380,
                xaxis=dict(range=[-0.15, 1.08]),
                coloraxis_showscale=False,
            )
            st.plotly_chart(lb_fig, width="stretch")

        with ev_col2:
            fi_df = pd.DataFrame(bench["feature_importances"]).sort_values(
                "Importance", ascending=True
            )
            fi_fig = px.bar(
                fi_df,
                x="Importance",
                y="Feature",
                orientation="h",
                text="Importance",
                title="Feature Importance (Gradient Boosting Regressor)",
                color="Importance",
                color_continuous_scale="Greens",
            )
            fi_fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fi_fig.update_layout(
                height=380,
                xaxis=dict(range=[0, max(fi_df["Importance"]) * 1.2]),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fi_fig, width="stretch")

        ev_col3, ev_col4 = st.columns([1.25, 1])

        with ev_col3:
            actual_vals = bench["y_test"]
            pred_vals = bench["gb_preds"]
            max_val = max(max(actual_vals), max(pred_vals))

            avp_fig = go.Figure()
            avp_fig.add_trace(
                go.Scatter(
                    x=actual_vals,
                    y=pred_vals,
                    mode="markers",
                    name="Test Predictions",
                    marker=dict(color="#059669", opacity=0.68, size=7),
                )
            )
            avp_fig.add_trace(
                go.Scatter(
                    x=[0, max_val],
                    y=[0, max_val],
                    mode="lines",
                    name="Ideal Fit (Actual = Predicted)",
                    line=dict(color="#ef4444", width=2, dash="dash"),
                )
            )
            avp_fig.update_layout(
                title="Actual vs. Predicted Insurance Charges (Test Set)",
                xaxis_title="Actual Charges (₹)",
                yaxis_title="Predicted Charges (₹)",
                height=380,
                legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02),
            )
            st.plotly_chart(avp_fig, width="stretch")

        with ev_col4:
            st.markdown("#### Model Comparison Table")
            st.dataframe(lb_df, width="stretch", hide_index=True)
            st.caption(
                "Evaluated on the same 80/20 train-test split (`random_state=42`) as the project notebook. Gradient Boosting achieves the highest R² and lowest error."
            )

        st.divider()

        # ------------------------------------------------------
        # SECTION 2: INTERACTIVE FEATURE VS CHARGES EXPLORER
        # ------------------------------------------------------
        st.markdown("### 2. Interactive Cost Driver Explorer")
        feature_choice = st.selectbox(
            "Select a feature to analyze its relationship with insurance charges:",
            options=["smoker", "bmi", "age", "children", "region", "sex"],
            format_func=lambda x: {
                "smoker": "Smoking Status (smoker)",
                "bmi": "Body Mass Index (bmi)",
                "age": "Customer Age (age)",
                "children": "Number of Dependents (children)",
                "region": "Residential Region (region)",
                "sex": "Biological Sex (sex)",
            }[x],
        )

        if feature_choice in {"smoker", "region", "sex", "children"}:
            c1, c2 = st.columns(2)
            with c1:
                box_fig = px.box(
                    dataset_df,
                    x=feature_choice,
                    y="charges",
                    color=feature_choice,
                    points="outliers",
                    title=f"Charges Distribution by {feature_choice.title()}",
                    labels={"charges": "Annual Charges (₹)"},
                )
                box_fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(box_fig, width="stretch")

            with c2:
                avg_df = (
                    dataset_df.groupby(feature_choice, as_index=False)["charges"]
                    .agg(mean="mean", median="median", count="count")
                    .round(2)
                )
                avg_fig = px.bar(
                    avg_df,
                    x=feature_choice,
                    y="mean",
                    text="mean",
                    color="mean",
                    color_continuous_scale="Emrld",
                    title=f"Average Annual Charges by {feature_choice.title()}",
                    labels={"mean": "Mean Charges (₹)"},
                )
                avg_fig.update_traces(
                    texttemplate="₹ %{text:,.0f}", textposition="outside"
                )
                avg_fig.update_layout(
                    height=400,
                    yaxis=dict(range=[0, avg_df["mean"].max() * 1.18]),
                    coloraxis_showscale=False,
                )
                st.plotly_chart(avg_fig, width="stretch")
        else:
            n1, n2 = st.columns(2)
            with n1:
                sc_fig = px.scatter(
                    dataset_df,
                    x=feature_choice,
                    y="charges",
                    color="smoker",
                    opacity=0.72,
                    hover_data=["age", "bmi", "children", "region", "sex"],
                    title=f"{feature_choice.upper()} vs. Charges (Grouped by Smoker)",
                    labels={"charges": "Annual Charges (₹)"},
                    color_discrete_map={"yes": "#ef4444", "no": "#10b981"},
                )
                sc_fig.update_layout(height=400)
                st.plotly_chart(sc_fig, width="stretch")

            with n2:
                hist_fig = px.histogram(
                    dataset_df,
                    x=feature_choice,
                    color="smoker",
                    barmode="overlay",
                    opacity=0.68,
                    nbins=25,
                    title=f"Distribution of {feature_choice.upper()} in Dataset",
                    color_discrete_map={"yes": "#ef4444", "no": "#10b981"},
                )
                hist_fig.update_layout(height=400)
                st.plotly_chart(hist_fig, width="stretch")

        st.divider()

        # ------------------------------------------------------
        # SECTION 3: CORRELATION HEATMAP & 2D SCATTER EXPLORER
        # ------------------------------------------------------
        st.markdown("### 3. Feature Correlations & Multivariate Explorer")
        mv1, mv2 = st.columns(2)

        with mv1:
            corr_fig = go.Figure(
                data=go.Heatmap(
                    z=bench["corr_values"],
                    x=bench["corr_columns"],
                    y=bench["corr_columns"],
                    zmin=-1,
                    zmax=1,
                    text=bench["corr_values"],
                    texttemplate="%{text:.2f}",
                    colorscale="RdBu_r",
                )
            )
            corr_fig.update_layout(
                title="Feature Correlation Matrix (Including Charges)",
                height=440,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(corr_fig, width="stretch")

        with mv2:
            ax1, ax2, ax3 = st.columns(3)
            with ax1:
                x_feat = st.selectbox("X-Axis", ["age", "bmi", "children"], index=1)
            with ax2:
                y_feat = st.selectbox("Y-Axis", ["charges", "bmi", "age"], index=0)
            with ax3:
                color_by = st.selectbox(
                    "Color By", ["smoker", "region", "sex"], index=0
                )

            custom_fig = px.scatter(
                dataset_df,
                x=x_feat,
                y=y_feat,
                color=color_by,
                opacity=0.72,
                hover_data=["age", "bmi", "children", "smoker", "region", "charges"],
                title=f"{x_feat.title()} vs. {y_feat.title()} (by {color_by.title()})",
            )
            custom_fig.update_layout(height=360)
            st.plotly_chart(custom_fig, width="stretch")
