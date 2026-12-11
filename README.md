# 🏥 Health Insurance Cost Predictor

An interactive **4-tab Machine Learning web application** built with **Python, Streamlit, Plotly, Scikit-learn, and SQLite** that predicts estimated annual and monthly health insurance premiums from personal, demographic, and lifestyle inputs.

The app supports **single-customer estimates, bulk CSV batch predictions, persistent SQLite prediction history, dataset exploration, and interactive ML model visualizations**.

---

## 🚀 Key Features

### 🔍 1. Single Prediction
- **Structured Input Form:** Personal information (`age`, `sex`, `bmi`) and lifestyle/demographics (`children`, `smoker`, `region`).
- **Quick Profile Presets (Sidebar):** One-click **Low Cost**, **High Cost**, and **Reset Defaults** buttons for instant testing, plus a collapsible **Feature & CSV Encoding Guide**.
- **Visual Cost Breakdown:** Interactive Plotly **Annual Premium Gauge**, **Annual & Monthly Equivalent** metrics, and automated **Cost Tier Classification** (`Low`, `Moderate`, `High`).
- **Cost Driver Insights & Export:** Highlights key factors affecting the estimate (smoking status, BMI, age, dependents) and generates a downloadable **`.txt` Estimate Summary**.

### 📂 2. Batch Prediction (CSV Upload)
- Upload a CSV file with multiple customer records and generate predictions in one click.
- **Flexible Encoding:** Automatically normalizes column headers and accepts both text labels (`male/female`, `yes/no`, `southwest`) and numeric codes (`0/1`, `1–4`).
- Includes a downloadable **Sample CSV Template**, portfolio KPI cards (Total Customers, Average Annual Cost, Highest Estimate, Total Annual Portfolio), Cost Tier filtering, and **CSV Export** with `predicted_annual_cost`, `predicted_monthly_cost`, and `cost_tier`.
- Removing or replacing the uploaded file cleanly resets the Batch tab view without erasing saved history.

### 🕒 3. Prediction History & Reference Dataset
- **SQLite Prediction History (`logs/insurance_predictions.db`):**
  - Automatically stores every Single Prediction and replaces only the latest Batch Prediction set (preventing duplicate row accumulation while preserving all single records).
  - Features a clean toolbar (**Refresh**, **Clear Batch**, **Clear All**), summary KPIs, a **Cost Tier Breakdown** donut chart, a **Predicted Annual Premium Timeline** scatter plot, multi-column filters (`Source`, `Cost Tier`, `Smoker`, `Region`), and **CSV Export**.
- **Reference Dataset Explorer:**
  - Automatically detects `insurance.csv` (or `insurance_2.csv`) and lets users filter records by Sex, Smoker, Region, Age Range, and BMI Range, view summary statistics, and download filtered subsets.

### 📊 4. Data Visualization & Model Insights
- **Live 4-Model Benchmark (80/20 Split):** Compares **Gradient Boosting Regressor**, **Random Forest Regressor**, **Linear Regression**, and **Support Vector Regressor** across $R^2$, MAE, and RMSE.
- **Model Diagnostics:** Feature Importance bar chart, Actual vs. Predicted scatter plot with ideal-fit line, and Model Comparison table.
- **Interactive Cost Driver Explorer:** Dynamic box plots, average charge bar charts, scatter plots, and overlapping histograms grouped by smoking status.
- **Multivariate Analysis:** Full feature correlation heatmap and customizable 2D scatter explorer (custom X-axis, Y-axis, and color grouping).

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python |
| **Web Framework** | Streamlit |
| **Machine Learning** | Scikit-learn, Joblib |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Plotly |
| **Database** | SQLite3 (Python built-in) |

---

## 📂 Project Structure

```text
Health-Insturance-Cost-Prediction/
│
├── health_insurance.py                              # Main 4-tab Streamlit dashboard
├── health-insurance-cost-prediction-using-ml.ipynb  # EDA, model benchmarking & training notebook
├── insurance.csv                                    # Historical health insurance dataset (1,338 records)
├── model_joblib_gr                                  # Trained GradientBoostingRegressor artifact
├── requirements.txt                                 # Python dependencies
├── .gitignore                                       # Excludes .venv, cache, and local SQLite logs
├── logs/
│   └── insurance_predictions.db                     # Auto-created local SQLite prediction history
└── README.md
```

---

## 📋 Input Features & Encoding

| Feature | Type | Accepted Values |
|---|---|---|
| `age` | Integer | `18` – `100` |
| `sex` | Categorical / Numeric | `female` / `0`, `male` / `1` |
| `bmi` | Float | `10.0` – `60.0` |
| `children` | Integer | `0` – `10` |
| `smoker` | Categorical / Numeric | `no` / `0`, `yes` / `1` |
| `region` | Categorical / Numeric | `southwest` (`1`), `southeast` (`2`), `northwest` (`3`), `northeast` (`4`) |

---

## 📈 Model Performance Benchmark

Evaluated on `insurance.csv` (1,338 records, 0 missing values) using an 80/20 train-test split (`random_state=42`):

| Algorithm | $R^2$ Score | MAE (₹) |
|---|---:|---:|
| **Gradient Boosting Regressor** *(Selected)* | **0.8780** | **2,447.95** |
| Random Forest Regressor | 0.8635 | 2,506.80 |
| Linear Regression | 0.7833 | 4,186.51 |
| Support Vector Regressor (SVR) | -0.0723 | 8,592.43 |

---

## ⚙️ Local Installation & Setup

### 1. Clone the Repository

```bash
git clone [https://github.com/Vaghani2004/Health-Insturance-Cost-Prediction.git](https://github.com/Vaghani2004/Health-Insturance-Cost-Prediction.git)
cd Health-Insturance-Cost-Prediction
```

### 2. Create & Activate a Virtual Environment

```bash
python -m venv .venv
```

**Windows PowerShell:**
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

**Windows CMD:**
```cmd
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install streamlit joblib scikit-learn numpy pandas plotly
```

### 4. Run the Application

```bash
streamlit run health_insurance.py
```

Open your browser at `http://localhost:8501`.

---

## 🧠 Architecture & Model Resilience

```text
User Input / Batch CSV
        ↓
Feature Validation & Auto-Encoding (Pandas)
        ↓
Cached GradientBoostingRegressor (st.cache_resource)
  ├── Loads `model_joblib_gr` when sklearn versions match
  └── Auto-retrains from `insurance.csv` on version mismatch
        ↓
Premium Estimate + Cost Tier + Driver Insights
        ↓
SQLite Prediction History (`logs/insurance_predictions.db`) & Plotly Charts
```

- **Version-Safe Loading:** If `scikit-learn` on a cloud host differs from the version used to pickle `model_joblib_gr` (`InconsistentVersionWarning`), the app automatically catches the mismatch and retrains `GradientBoostingRegressor` on `insurance.csv` once at startup so deployments remain warning-free and reliable.

---

## 🌐 Deployment (Streamlit Community Cloud)

1. Push `health_insurance.py`, `insurance.csv`, `model_joblib_gr`, and `requirements.txt` to your GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app** → **Deploy a public app from GitHub**.
3. Configure:
   - **Repository:** `Vaghani2004/Health-Insturance-Cost-Prediction`
   - **Branch:** `main`
   - **Main file path:** `health_insurance.py`
4. Click **Deploy** (no API keys or Secrets required).

> **Note on Cloud Storage:** Streamlit Community Cloud uses ephemeral local storage, so the SQLite prediction history resets whenever the app reboots or redeploys.

---

## ⚠️ Disclaimer

This application provides **AI-generated health insurance premium estimates** based on historical dataset patterns for educational and demonstration purposes. It should not be treated as an official insurance quote or financial advice.
