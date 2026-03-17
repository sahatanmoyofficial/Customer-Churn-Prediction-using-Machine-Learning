# 📉 Customer Churn Prediction using Machine Learning

> **Predicting which telecom customers will leave — and why — using a comprehensive multi-algorithm experiment with class imbalance handling**
>
> An end-to-end churn prediction system trained on 7,043 real telecom customers: two notebooks (EDA + model building), 14 experiments across 6 algorithm families with SMOTE/SMOTEENN/ADASYN/Optuna, and a Streamlit app serving the best AdaBoost model.

---

<div align="center">

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%7C%20AdaBoost%20%7C%20CatBoost-orange)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![Optuna](https://img.shields.io/badge/HPT-Optuna-795DA3)](https://optuna.org/)
[![Dataset](https://img.shields.io/badge/Data-Telco%20Churn%207%2C043%20rows-4B0082)](https://www.kaggle.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## 📊 Project Slides

> **Want the visual overview first?** The deck covers the business problem, EDA insights, full experiment comparison, and deployment in 12 slides.

👉 **[View the Project Presentation (PPTX)](https://docs.google.com/presentation/d/1RbAf9duW0Nq50rdUmDWt2FW1D8IzEb69/edit?usp=sharing&ouid=117459468470211543781&rtpof=true&sd=true)**

---

## 📋 Table of Contents

| # | Section |
|---|---------|
| 1 | [Business Problem](#1-business-problem) |
| 2 | [Project Overview](#2-project-overview) |
| 3 | [Tech Stack](#3-tech-stack) |
| 4 | [High-Level Architecture](#4-high-level-architecture) |
| 5 | [Repository Structure](#5-repository-structure) |
| 6 | [Dataset & Features](#6-dataset--features) |
| 7 | [EDA — Key Churn Insights](#7-eda--key-churn-insights) |
| 8 | [Preprocessing Pipeline](#8-preprocessing-pipeline) |
| 9 | [Model Experiments — Full Comparison](#9-model-experiments--full-comparison) |
| 10 | [Streamlit Web Application](#10-streamlit-web-application) |
| 11 | [How to Replicate — Full Setup Guide](#11-how-to-replicate--full-setup-guide) |
| 12 | [Running the Application](#12-running-the-application) |
| 13 | [Business Applications & Other Domains](#13-business-applications--other-domains) |
| 14 | [How to Improve This Project](#14-how-to-improve-this-project) |
| 15 | [Troubleshooting](#15-troubleshooting) |
| 16 | [Glossary](#16-glossary) |

---

## 1. Business Problem

### What problem are we solving?

Customer churn — when a customer cancels their subscription — is one of the most expensive problems in the telecom industry. Acquiring a new customer costs 5–25× more than retaining an existing one. At a churn rate of 26.5%, a telecom company with 100,000 subscribers loses roughly 26,500 customers per year. Proactive retention — identifying likely churners early and intervening with targeted offers — is significantly more cost-effective than reactive win-back campaigns.

The challenge is that churn prediction is a class-imbalanced problem: only 26.5% of customers churn. Standard classification algorithms trained on imbalanced data learn to always predict "No Churn" and achieve 73% accuracy by doing nothing useful. The real signal is in the minority class — correctly identifying the 26.5% who will leave.

Core pain points:

- 💸 **High acquisition cost** — replacing churned customers is expensive; retention is far cheaper
- 📊 **Class imbalance** — 73:27 split means naive models miss most churners
- ⏰ **Reactive retention** — without early warning, offers come too late
- 🎯 **Untargeted campaigns** — applying offers to all customers wastes budget on those who wouldn't have churned

### What does this system answer?

> *"Given a customer's demographics, services, billing, and contract details — will they churn? And which factors are driving that risk?"*

### Objectives

1. Conduct thorough EDA to identify the strongest churn drivers in the dataset
2. Engineer features from raw telecom data (tenure binning, OHE, scaling)
3. Benchmark 6 algorithm families across 14 experiments — comparing class imbalance strategies
4. Tune the best models using RandomizedSearchCV and Optuna
5. Serve predictions via a Streamlit app with full preprocessing replicated from the notebook

---

## 2. Project Overview

| Aspect | Detail |
|--------|--------|
| **Dataset** | IBM Telco Customer Churn (7,043 rows, 21 columns) |
| **Target** | `Churn` — Yes (1) or No (0) |
| **Class distribution** | No: 5,174 (73.5%) · Yes: 1,869 (26.5%) — imbalanced 73:27 |
| **Features** | 19 features after dropping `customerID` and `Churn` |
| **Imbalance strategies** | SMOTE · SMOTEENN · ADASYN · class_weight · scale_pos_weight |
| **Models compared** | Decision Tree · Random Forest · XGBoost · AdaBoost · CatBoost · LightGBM |
| **HPT methods** | RandomizedSearchCV · Optuna (Bayesian optimisation) |
| **Deployed model** | AdaBoostClassifier with sample weighting (F1 churn = 0.61, Recall = 0.78) |
| **Saved artifacts** | `ada_boost_churn_model.pkl` · `best_xgboost_churn_model.pkl` · `best_optuna_churn_model.pkl` |
| **UI** | Streamlit — dynamic form built from dataset schema |
| **Python version** | 3.10 |

---

## 3. Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Language** | Python 3.10 | Core language |
| **ML — Ensemble** | XGBoost, AdaBoost (sklearn), CatBoost, LightGBM, RandomForest | Gradient boosting + ensemble models for churn classification |
| **ML — Baseline** | DecisionTreeClassifier (sklearn) | Baseline comparison |
| **Imbalance** | imbalanced-learn (SMOTE, SMOTEENN, ADASYN) | Oversampling and combined sampling strategies |
| **Hyperparameter tuning** | RandomizedSearchCV (sklearn) · Optuna | Grid search and Bayesian optimisation |
| **Data processing** | Pandas ≥1.3 · NumPy ≥1.21 | Data loading, cleaning, feature engineering |
| **Preprocessing** | StandardScaler, pd.get_dummies | Feature scaling and one-hot encoding |
| **Visualisation** | Matplotlib · Seaborn | EDA plots, correlation heatmap, KDE charts |
| **Model serialisation** | joblib | Saves/loads `.pkl` model files |
| **Web UI** | Streamlit | Dynamic prediction form, churn/no-churn result |
| **Deployment** | VPS/EC2 (Deployment.txt) | nohup Streamlit server |

---

## 4. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA LAYER                                   │
│                                                                     │
│  Customer-Churn.csv  (7,043 rows · 21 columns)                     │
│         │                                                           │
│  Churn Analysis EDA.ipynb                                           │
│    ├── Data cleaning (TotalCharges→numeric, drop 11 NA rows)        │
│    ├── Tenure binning → tenure_group (6 bins)                       │
│    ├── Drop customerID + tenure                                     │
│    ├── get_dummies() → one-hot encode                               │
│    └── Export tel_churn.csv (encoded, 7,032 rows, 51 cols)         │
└─────────────────────────────────────────────────────────────────────┘
                               │
┌─────────────────────────────▼───────────────────────────────────────┐
│                  MODEL BUILDING LAYER                               │
│  ML_Model_Building.ipynb                                            │
│                                                                     │
│  Customer-Churn.csv → clean → get_dummies → StandardScaler          │
│         │                                                           │
│  train_test_split(test_size=0.2)                                    │
│         │                                                           │
│  ┌──────┼────────────────────────────────────────────────┐         │
│  │  14 Experiments across 6 algorithm families           │         │
│  │  + 4 imbalance strategies (SMOTE/SMOTEENN/ADASYN/wts) │         │
│  │  + RandomizedSearchCV + Optuna HPT                    │         │
│  └──────┼────────────────────────────────────────────────┘         │
│         │                                                           │
│  3 saved models (.pkl)                                              │
│    ada_boost_churn_model.pkl         ← Deployed in Streamlit       │
│    best_xgboost_churn_model.pkl      ← RandomizedSearchCV best     │
│    best_optuna_churn_model.pkl       ← Optuna best                 │
└─────────────────────────────┬───────────────────────────────────────┘
                               │
┌─────────────────────────────▼───────────────────────────────────────┐
│                    SERVING LAYER                                    │
│                                                                     │
│  streamlit_app.py                                                   │
│    ├── load_data('Customer-Churn.csv')                              │
│    ├── build_preprocessor(df)  → replicate notebook pipeline       │
│    │      TotalCharges→numeric · tenure_bin · drop tenure          │
│    │      get_dummies(drop_first=True) · StandardScaler            │
│    ├── Dynamic form (tenure slider + all columns from dataset)     │
│    └── predict_proba() + predict() → Churn: Yes/No + probability  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 5. Repository Structure

```
Customer-Churn-Prediction-using-Machine-Learning/
│
├── Churn Analysis EDA.ipynb          # Full EDA: cleaning, visualisation, insights, export
├── ML_Model_Building.ipynb           # 14 experiments: baseline → HPT → Optuna
│
├── Customer-Churn.csv                # Raw dataset (7,043 rows, 21 columns)
├── tel_churn.csv                     # Processed dataset (7,032 rows, 51 encoded columns)
│
├── ada_boost_churn_model.pkl         # Deployed model — AdaBoost with sample weighting
├── best_xgboost_churn_model.pkl      # Best from RandomizedSearchCV
├── best_optuna_churn_model.pkl       # Best from Optuna Bayesian HPT
│
├── catboost_info/                    # CatBoost training logs
│   ├── catboost_training.json
│   ├── learn_error.tsv
│   └── time_left.tsv
│
├── streamlit_app.py                  # Streamlit prediction app
├── requirements.txt                  # All Python dependencies
└── Deployment.txt                    # Server deployment commands (nohup Streamlit)
```

---

## 6. Dataset & Features

### Dataset: IBM Telco Customer Churn

| Property | Detail |
|----------|--------|
| **Source** | IBM Telco Customer Churn (widely available on Kaggle) |
| **Rows** | 7,043 customer records |
| **Columns** | 21 (1 ID + 19 features + 1 target) |
| **Null values** | `TotalCharges` was stored as object — converts to numeric with 11 NaN rows (0.15%) dropped |

### Feature Inventory

| Feature | Type | Description |
|---------|------|-------------|
| `customerID` | ID | Unique identifier — dropped before modelling |
| `gender` | Categorical | Male / Female |
| `SeniorCitizen` | Binary int | 0 = No, 1 = Yes |
| `Partner` | Categorical | Has partner: Yes/No |
| `Dependents` | Categorical | Has dependents: Yes/No |
| `tenure` | Numeric | Months with the company (0–72) |
| `PhoneService` | Categorical | Has phone service: Yes/No |
| `MultipleLines` | Categorical | No/Yes/No phone service |
| `InternetService` | Categorical | DSL / Fiber optic / No |
| `OnlineSecurity` | Categorical | No/Yes/No internet service |
| `OnlineBackup` | Categorical | No/Yes/No internet service |
| `DeviceProtection` | Categorical | No/Yes/No internet service |
| `TechSupport` | Categorical | No/Yes/No internet service |
| `StreamingTV` | Categorical | No/Yes/No internet service |
| `StreamingMovies` | Categorical | No/Yes/No internet service |
| `Contract` | Categorical | Month-to-month / One year / Two year |
| `PaperlessBilling` | Categorical | Yes/No |
| `PaymentMethod` | Categorical | Electronic check / Mailed check / Bank transfer / Credit card |
| `MonthlyCharges` | Numeric | Current monthly bill (USD 18.25–118.75) |
| `TotalCharges` | Numeric | Cumulative charges (stored as object — needs coercion) |
| `Churn` | Target | Yes (1) / No (0) |

### Class Distribution

```
Churn = No:  5,174 customers  (73.5%)
Churn = Yes: 1,869 customers  (26.5%)
Ratio: 73:27 — moderately imbalanced
```

---

## 7. EDA — Key Churn Insights

Seven high-value insights emerged from the EDA notebook:

### 1. Contract Type is the Strongest Predictor

| Contract | Churn Rate |
|----------|-----------|
| Month-to-month | ~41% |
| One year | ~11% |
| Two year | ~3% |

Month-to-month customers have no switching cost — they are the highest-risk segment.

### 2. Electronic Check Payment → Highest Churn (~44%)

| Payment Method | Churners |
|---------------|---------|
| Electronic check | 1,071 of 2,365 → **45%** |
| Mailed check | 308 of 1,604 → 19% |
| Bank transfer | 258 of 1,542 → 17% |
| Credit card | 232 of 1,521 → 15% |

### 3. Tenure is a Powerful Signal

Customers in the first 12 months are by far the most likely to churn. The risk drops dramatically after 24 months. The correlation between tenure and churn is among the strongest in the dataset.

### 4. Monthly Charges Drive Churn

KDE analysis shows churned customers skew significantly towards **higher monthly charges** — the $70–$120/month band has disproportionately high churn. Combined with low tenure, this creates the key risk profile: **new customers on expensive plans**.

### 5. Surprising Total Charges Insight

Higher TotalCharges correlates with *lower* churn — but this is explained by the tenure interaction: **high monthly charges × low tenure = low total charges**. All three factors — high monthly charge, low tenure, low total charges — are jointly linked to high churn.

### 6. No Online Security / No Tech Support → High Churn

Customers without these add-on services are significantly more likely to churn — possibly indicating dissatisfaction with service value.

### 7. Gender Has No Impact

Gender is almost perfectly uncorrelated with churn — including it in models adds noise. Neither male nor female customers are meaningfully more or less likely to churn.

### Highest Correlated Features with Churn

From the full correlation analysis:

| Feature | Direction | Churn Effect |
|---------|-----------|-------------|
| Month-to-month contract | ↑ | High positive |
| No online security | ↑ | High positive |
| No tech support | ↑ | High positive |
| Fiber optic internet | ↑ | Positive |
| Electronic check | ↑ | Positive |
| Two-year contract | ↓ | High negative |
| No internet service | ↓ | Negative |
| 5+ year tenure | ↓ | Negative |

---

## 8. Preprocessing Pipeline

Both notebooks use the same core preprocessing — replicated exactly in `streamlit_app.py`:

### Step 1 — Fix TotalCharges dtype

```python
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(how='any', inplace=True)    # drops 11 rows (0.15%)
# Remaining: 7,032 rows
```

### Step 2 — Tenure Binning

```python
bins   = [0, 12, 24, 36, 48, 60, 72]
labels = ['1-12', '13-24', '25-36', '37-48', '49-60', '61-72']
df['tenure_bin'] = pd.cut(df['tenure'], bins=bins, labels=labels, include_lowest=True)
```

This converts raw months into interpretable tenure groups — separating new customers from long-term subscribers.

### Step 3 — Drop Unused Columns

```python
df.drop(columns=['customerID', 'tenure'], inplace=True)
# customerID: identifier with no predictive value
# tenure: replaced by tenure_bin
```

### Step 4 — One-Hot Encoding

```python
X = pd.get_dummies(X, drop_first=True)
# Result: 34 binary/numeric features
```

`drop_first=True` eliminates one dummy per category to avoid multicollinearity.

### Step 5 — Scale Numeric Features

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Step 6 — Train/Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
# Train: 5,625 rows (~80%)
# Test:  1,407 rows (~20%)
# Class counts: y_train = {0: 4,124, 1: 1,501}
```

### Class Imbalance Strategy Options Explored

| Strategy | Mechanism | Train set after |
|----------|----------|----------------|
| None (baseline) | Original distribution | {0: 4,124, 1: 1,501} |
| SMOTE | Synthetic oversampling of minority | {0: 4,124, 1: 4,124} |
| SMOTEENN | SMOTE + Edited Nearest Neighbours (cleaning) | Varies |
| ADASYN | Adaptive synthetic — focuses on harder examples | {0: 4,124, 1: ~4,080} |
| `class_weight='balanced'` | sklearn in-built weighting | No resampling |
| `scale_pos_weight=2.75` | XGBoost built-in weighting | No resampling |
| Sample weighting | Manual per-sample weights in fit | No resampling |

---

## 9. Model Experiments — Full Comparison

All 14 experiments were conducted on the same 80/20 split. Results on the **test set** (1,407 samples):

### Summary Table

| # | Algorithm | Imbalance Strategy | Accuracy | Precision (1) | Recall (1) | F1 (1) |
|---|-----------|-------------------|----------|--------------|------------|--------|
| 1 | Decision Tree | None | 0.76 | 0.58 | 0.48 | 0.52 |
| 2 | Decision Tree | SMOTEENN | 0.71 | 0.46 | 0.76 | 0.57 |
| 3 | Random Forest (500) | SMOTEENN | 0.72 | 0.48 | 0.78 | 0.59 |
| 4 | **XGBoost** | **None** | **0.79** | **0.60** | **0.55** | **0.57** |
| 5 | XGBoost | SMOTEENN | 0.73 | 0.49 | 0.79 | 0.60 |
| 6 | XGBoost | SMOTE | 0.78 | 0.57 | 0.57 | 0.57 |
| 7 | XGBoost | ADASYN | 0.77 | 0.56 | 0.58 | 0.57 |
| 8 | XGBoost | scale_pos_weight | 0.75 | 0.52 | 0.67 | 0.58 |
| 9 | **AdaBoost** | **Sample weights** | **0.74** | **0.50** | **0.78** | **0.61** ✅ |
| 10 | Random Forest | class_weight='balanced' | 0.73 | 0.49 | 0.79 | 0.61 |
| 11 | CatBoost | auto_class_weights | 0.75 | 0.52 | 0.76 | 0.62 |
| 12 | LightGBM | scale_pos_weight | ~0.76 | — | — | — |
| 13 | **XGBoost** | **RandomizedSearchCV** | **0.74** | **0.50** | **0.80** | **0.62** |
| 14 | **XGBoost** | **Optuna** | **0.74** | **0.50** | **0.78** | **0.61** |

### Model Selection Rationale

**Why AdaBoost (with sample weighting) was chosen for deployment:**

For churn prediction, **Recall (sensitivity)** is the primary business metric — it is far more costly to miss a churner (false negative) than to flag a stayer (false positive). A customer who was wrongly offered a retention deal loses a small margin; a customer who churned undetected is a full revenue loss.

The AdaBoost model achieves:
- **Recall = 0.78** — catches 78% of all actual churners
- **F1 = 0.61** — strong balance between precision and recall
- Class weights: `{0: 1.0, 1: 2.75}` — minority class (churners) weighted 2.75× more

The XGBoost without resampling achieves higher accuracy (0.79) but lower recall (0.55) — it misses nearly half of churners, which is unacceptable operationally.

### Optuna Hyperparameter Search (Best XGBoost)

Best parameters found by Optuna after Bayesian optimisation:

```python
{
    'max_depth':          5,
    'learning_rate':      0.0503,
    'n_estimators':       144,
    'subsample':          0.932,
    'colsample_bytree':   0.708,
    'min_child_weight':   5,
    'gamma':              0.0952,
    'reg_alpha':          0.362,
    'reg_lambda':         0.487,
    'scale_pos_weight':   2.748
}
Best CV F1: 0.641
```

### RandomizedSearchCV Best Parameters

```python
{
    'subsample':          0.8,
    'scale_pos_weight':   2.748,
    'n_estimators':       400,
    'min_child_weight':   5,
    'max_depth':          4,
    'learning_rate':      0.01,
    'gamma':              0,
    'colsample_bytree':   0.7
}
Best CV F1: 0.638
```

---

## 10. Streamlit Web Application

### Architecture

The Streamlit app (`streamlit_app.py`) **replicates the full notebook preprocessing pipeline at inference time** — a key design decision to avoid train/serve skew:

```
Customer-Churn.csv → build_preprocessor(df)
    ├── TotalCharges → numeric, drop NAs
    ├── Fit StandardScaler on full processed dataset
    ├── Store template_columns (from get_dummies)
    └── Store tenure_bins config

User input (form) → preprocess_input(user_input, prep)
    ├── Add tenure_bin from raw tenure
    ├── Drop tenure column
    ├── get_dummies(drop_first=True)
    ├── Reindex to template_columns (fill missing with 0)
    └── scaler.transform() → X_scaled

X_scaled → model.predict_proba() + model.predict()
    └── Display: Churn: Yes/No + probability
```

### Dynamic Form Generation

Rather than hardcoding the input fields, the app generates the form dynamically from the dataset:

```python
for col in cols_to_ask:
    if sample[col].dtype == 'object':
        opts = sorted(sample[col].dropna().unique())
        user_input[col] = st.selectbox(col, opts)
    else:
        user_input[col] = st.number_input(col, value=median)
```

This means adding new features to the dataset automatically updates the form without code changes.

### Output

- `**Churn: Yes**` or `**Churn: No**`
- `**Churn probability: 0.74**` — actionable confidence score
- **Debug mode** checkbox (for development/troubleshooting):
  - Raw input dict
  - After tenure_bin addition
  - One-hot encoded (before reindex)
  - Reindexed to model columns
  - Scaled features
  - Non-zero dummy features

---

## 11. How to Replicate — Full Setup Guide

### Prerequisites

- Python 3.10
- Conda (recommended)

---

### Step 1 — Clone & Create Environment

```bash
git clone https://github.com/sahatanmoyofficial/Customer-Churn-Prediction-using-Machine-Learning.git
cd Customer-Churn-Prediction-using-Machine-Learning

conda create -n churn python=3.10 -y
conda activate churn
```

---

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
# Installs: streamlit, pandas, numpy, scikit-learn, joblib,
#           imbalanced-learn, xgboost, lightgbm, catboost, optuna,
#           matplotlib, seaborn
```

---

### Step 3 — Verify Dataset & Models

```bash
ls Customer-Churn.csv tel_churn.csv             # Raw + processed data
ls *.pkl                                          # 3 model files
# ada_boost_churn_model.pkl
# best_xgboost_churn_model.pkl
# best_optuna_churn_model.pkl
```

---

### Step 4 — Run Notebooks (Optional — to reproduce training)

```bash
jupyter notebook
# Open and run:
# 1. Churn Analysis EDA.ipynb        (generates tel_churn.csv)
# 2. ML_Model_Building.ipynb         (generates 3 pkl files)
```

---

### Step 5 — Launch Streamlit App

```bash
streamlit run streamlit_app.py
# Opens at http://localhost:8501
```

---

## 12. Running the Application

### Local

```bash
conda activate churn
streamlit run streamlit_app.py
```

### Server (Permanent)

```bash
# Install system dependencies
sudo apt update && sudo apt upgrade -y
sudo apt install python3-pip git -y

# Clone and install
git clone https://github.com/sahatanmoyofficial/Customer-Churn-Prediction-using-Machine-Learning.git
cd Customer-Churn-Prediction-using-Machine-Learning
pip3 install -r requirements.txt

# Run permanently (background process)
nohup python3 -m streamlit run streamlit_app.py &
# Accessible at http://<server-ip>:8501
```

---

## 13. Business Applications & Other Domains

### Primary Use Case — Telecom Churn Prediction

| Stakeholder | Value Delivered |
|-------------|----------------|
| **Retention team** | Weekly high-risk customer list for proactive outreach |
| **Marketing** | Target month-to-month, high-charge, low-tenure customers with upgrade offers |
| **Finance** | Forecast churn revenue impact; build retention ROI models |
| **Product** | Identify features (online security, tech support) where adding value reduces churn |
| **Customer success** | Segment risk level (High/Medium/Low) for tiered intervention |

### Retention Strategy by Risk Segment

Based on EDA insights:
- **High risk** (month-to-month + fiber optic + electronic check): Offer 1-year contract incentive + tech support bundle
- **Medium risk** (month-to-month + DSL + no security): Offer online security add-on at discounted rate
- **Low risk** (2-year contract + long tenure): No intervention needed — reduce costs here

### The Pattern in Other Domains

| Domain | Churn Equivalent | Adaptation |
|--------|-----------------|-----------|
| **Banking** | Account closure / loan pre-payment | Replace telecom features with banking product mix |
| **SaaS / subscription** | Trial-to-paid non-conversion, cancellation | Replace with login frequency, feature adoption signals |
| **E-commerce** | Lapsed purchaser re-engagement | Replace with purchase recency, frequency, value |
| **Healthcare** | Patient attrition / non-adherence | Replace with appointment compliance and engagement |
| **Insurance** | Policy non-renewal | Replace with claim history and premium changes |
| **Streaming** | Subscription cancellation | Replace with watch time, genre diversity, platform sessions |

---

## 14. How to Improve This Project

### 🧠 Model Improvements

| Area | Priority | Recommendation |
|------|----------|---------------|
| **Threshold optimisation** | 🔴 High | The default 0.5 classification threshold is arbitrary — plot precision-recall curve and choose threshold by F1 or business cost function |
| **AUC-ROC comparison** | 🔴 High | All results are reported by classification report only — add AUC-ROC per experiment for a calibrated comparison |
| **SHAP feature importance** | 🔴 High | Add SHAP waterfall plots in Streamlit to explain individual predictions: "Why is this customer predicted to churn?" |
| **Stratified train/test split** | 🟡 Medium | Current split is random — add `stratify=y` to maintain class ratio across splits |
| **Cross-validation** | 🟡 Medium | All evaluations are on a single 80/20 split — add k-fold CV for more reliable estimates |
| **Ensemble of saved models** | 🟡 Medium | All 3 saved models exist — combine with soft voting for better calibrated probabilities |

### 🏗️ Engineering Improvements

| Area | Recommendation |
|------|---------------|
| **Preprocessing consistency** | `Churn Analysis EDA.ipynb` uses `tenure_group` (labels: "1 - 12") while `streamlit_app.py` uses `tenure_bin` (labels: "1-12") — standardise naming |
| **Scaler persistence** | Fit the StandardScaler once at training time and save it as a `.pkl` alongside the model — the current approach re-fits on the full dataset at each Streamlit startup |
| **Feature pipeline** | Wrap preprocessing in a sklearn `Pipeline` object so model + preprocessor are one serialised unit (eliminating train/serve skew risk entirely) |
| **Model metadata** | Store model training date, feature list, and hyperparameters alongside each `.pkl` |
| **Unit tests** | Test preprocessing consistency (same output for same input), prediction stability |

### 📦 Product Improvements

- Display **top 3 churn risk factors** per customer from feature importances
- Show **"What would reduce my risk?"** — minimal changes to flip the prediction
- Add a **batch prediction mode** — upload CSV of customers, download churn risk scores
- Display a **customer segment card** — which of the high-risk profiles does this customer match?

---

## 15. Troubleshooting

| Error / Symptom | Fix |
|----------------|-----|
| `FileNotFoundError: ada_boost_churn_model.pkl` | Ensure model files are in the same directory as `streamlit_app.py` |
| `FileNotFoundError: Customer-Churn.csv` | The Streamlit app requires the raw CSV — ensure it's in the project root |
| `sklearn version mismatch` when loading `.pkl` | Use the same scikit-learn version used to train (≥1.0); recreate with `pip install -r requirements.txt` |
| `ValueError: X has 34 features but model expects N` | Preprocessing column count mismatch — the `drop_first=True` encoding in preprocessing must match training exactly |
| `LightGBM UserWarning: X does not have valid feature names` | Known warning from LightGBM training — the model was fit with feature names but predict receives array; safe to ignore |
| `conda: command not found` | Install Miniconda or use `python3 -m venv .venv` as the alternative in `Deployment.txt` |
| Streamlit shows `NaN` in some form fields | Ensure `Customer-Churn.csv` is present and TotalCharges coercion is applied before the scaler is fitted |

---

## 16. Glossary

| Term | Definition |
|------|-----------|
| **Churn** | When a customer cancels or does not renew their subscription — the target variable (1 = churned) |
| **Class imbalance** | When one class is much rarer than another — here 26.5% churn vs 73.5% no-churn |
| **SMOTE** | Synthetic Minority Oversampling Technique — creates synthetic minority samples by interpolating between existing ones |
| **SMOTEENN** | SMOTE combined with Edited Nearest Neighbours — oversamples minority then removes noisy/ambiguous samples from both classes |
| **ADASYN** | Adaptive Synthetic Sampling — like SMOTE but focuses on harder-to-classify minority samples |
| **scale_pos_weight** | XGBoost parameter for class imbalance — set to `negative_count / positive_count` (= 2.75 here) |
| **class_weight='balanced'** | sklearn parameter that automatically adjusts sample weights inversely proportional to class frequency |
| **Sample weighting** | Passing per-sample weights to `model.fit()` — minority samples have higher weight |
| **AdaBoostClassifier** | Ensemble of weak learners (typically decision stumps) — each iteration focuses more on misclassified examples |
| **XGBoostClassifier** | Gradient boosting on decision trees with regularisation — state-of-the-art for tabular classification |
| **CatBoostClassifier** | Gradient boosting with built-in categorical feature handling — auto_class_weights balances classes |
| **Optuna** | Bayesian hyperparameter optimisation framework — uses prior trial results to propose better parameter combinations |
| **RandomizedSearchCV** | Exhaustive cross-validated search over a random subset of the parameter grid |
| **Recall** | Fraction of actual churners correctly identified — `TP / (TP + FN)` — the primary metric here |
| **F1 Score** | Harmonic mean of precision and recall — `2 × P × R / (P + R)` |
| **AUC-ROC** | Area under the Receiver Operating Characteristic curve — probability that the model ranks a churner higher than a non-churner |
| **Tenure binning** | Converting raw tenure months into categorical groups (1-12, 13-24, …) — improves interpretability and handles non-linearity |
| **get_dummies** | Pandas function to one-hot encode categorical columns — `drop_first=True` avoids multicollinearity |
| **StandardScaler** | Scales features to zero mean and unit variance — important for distance-based algorithms |
| **Train/serve skew** | When preprocessing at training time differs from preprocessing at inference — causes prediction errors; avoided here by replicating notebook steps in `streamlit_app.py` |

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Tanmoy Saha**
[linkedin.com/in/sahatanmoyofficial](https://linkedin.com/in/sahatanmoyofficial) | sahatanmoyofficial@gmail.com

---