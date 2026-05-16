# Churn Reduction Analytics: Connectly SaaS
**End-to-End Portfolio Project: EDA → Behavioral Modeling → A/B Experiment → Statistical Decision**

---

## Problem Statement

Connectly, a B2C SaaS communications platform, faces a 26.6% monthly churn rate, more than 5× the industry median for subscription SaaS products. At this rate, the average customer lifetime is under four months and per-customer LTV is approximately $109. A 5 percentage point reduction in monthly churn would grow LTV by 23% and generate an estimated $179,000 in fleet-level value across 7,000 users.

This project investigates the behavioral and structural drivers of churn, builds a predictive risk model, designs and evaluates a controlled experiment to test a retention intervention, and produces a data-driven product recommendation.

---

## Dataset

**Source:** IBM Telco Customer Churn dataset (available on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn))

**File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv` → place in `/data/` folder

| Property | Value |
|---|---|
| Rows | 7,032 (after cleaning 11 null TotalCharges records) |
| Columns | 21 |
| Churn rate | 26.6% (1,869 churned / 7,032 total) |
| Key features | tenure, Contract, MonthlyCharges, InternetService, TechSupport, OnlineSecurity, PaymentMethod |

---

## Analytical Approach

The project follows a five-stage workflow:

| Stage | Notebook | Key Techniques |
|---|---|---|
| Data Quality + EDA | `01_eda.ipynb` | Financial framing (LTV), descriptive statistics, distribution analysis, correlation matrix |
| Behavioral Analysis | `02_churn_analysis.ipynb` | Cohort analysis, logistic regression (with class imbalance discussion, odds ratios + calibration, PR + ROC curves), survival analysis (Kaplan-Meier), risk segmentation, event-log feature engineering extension |
| Experiment Design | `03_experiment_design.ipynb` | Segmentation validation, power analysis, randomization design, metric hierarchy, validity checks |
| Statistical Evaluation | `04_statistical_evaluation.ipynb` | Two-proportion z-test, confidence intervals, ARPU guardrail, subgroup analysis, revenue impact model |
| Warehouse SQL | `05_sql_equivalents.ipynb` | Production-ready BigQuery SQL: CTEs, LAG/window functions, conditional aggregation, experiment result queries |

---

## Key Findings

### 1. Churn is front-loaded and concentrated in month-to-month users

| Tenure Group | Churn Rate |
|---|---|
| 0–3 months | 56.8% |
| 4–12 months | 39.1% |
| 13–24 months | 28.7% |
| 25–36 months | 21.6% |
| 37+ months | 11.9% |

Users who survive past 12 months are dramatically less likely to churn. The problem is concentrated in the onboarding window.

### 2. Contract type creates a 15× churn differential

| Contract | Churn Rate |
|---|---|
| Month-to-month | 42.7% |
| One year | 11.3% |
| Two year | 2.8% |

Contract commitment is among the strongest independently-verified predictors of retention, with an odds ratio of 0.495 in logistic regression.

### 3. The predictive model achieves ROC-AUC = 0.833

A logistic regression model (with ordinal encoding for contract, one-hot for all other categorical features, and TotalCharges excluded due to multicollinearity) ranks churned users above retained users with 83.3% accuracy.

### 4. The annual upgrade experiment reduces churn by 4.5pp

A 20% discount offer on annual plan upgrades, delivered at day 30 to month-to-month users, produces:
- Churn reduction: 4.5 percentage points (control 43.6% → treatment 39.1%)
- p-value: 0.0074 (statistically significant at α = 0.05)
- 95% CI: [1.2pp, 7.7pp]
- ARPU guardrail: 0.952 (conditional pass, above 0.95 floor)
- Net annual revenue impact: ~$28,000+ across the addressable population

**Decision: Ship**

---

## Business Implications

1. **Immediate action:** Roll out the annual upgrade offer (20% discount at day 30) to all eligible month-to-month users. Monitor ARPU weekly; pause if ratio falls below 0.94.

2. **Next experiment:** Target the 0–3 month cohort (56.8% churn) with an automated onboarding sequence targeting the highest-risk, highest-volume segment not yet addressed.

3. **Precision targeting:** High-charge users and those without service add-ons show the strongest response to the upgrade offer (9.1pp and 10.0pp lift respectively). Future experiments can target these sub-segments for better unit economics.

4. **Operational segmentation:** The three-tier risk model (High / Medium / Low) can be operationalized as a real-time scoring layer to route customers into differentiated retention programs.

---

## Repository Structure

```
connectly-churn-reduction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv     ← Place dataset here
│
├── notebooks/
│   ├── 01_eda.ipynb                               ← EDA + financial framing
│   ├── 02_churn_analysis.ipynb                    ← Behavioral analysis + modeling + event-log extension
│   ├── 03_experiment_design.ipynb                 ← A/B experiment design
│   ├── 04_statistical_evaluation.ipynb            ← Statistical results + decision
│   └── 05_sql_equivalents.ipynb                   ← Warehouse SQL (CTEs, window functions)
│
├── docs/
│   ├── NOTEBOOK_NOTES.md                          ← Reviewer notes + re-run instructions
│   ├── VALIDATION_REPORT.md                       ← QA review findings
│   └── [charts exported by notebooks]             ← PNG files generated during analysis
│
├── src/
│   ├── cohort_analysis.py                         ← Cohort analysis utilities (bucket_tenure, KM, separation tests)
│   └── power_calculation.py                       ← Power analysis utilities (sample size, power curve, duration)
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Running the Notebooks

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels scipy jupyter
```

Or install from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Execution Order

Notebooks are designed to run in sequence. Each notebook re-loads and re-cleans the raw dataset independently so they can also be run standalone:

```
01_eda.ipynb → 02_churn_analysis.ipynb → 03_experiment_design.ipynb → 04_statistical_evaluation.ipynb → 05_sql_equivalents.ipynb
```

Notebook 05 can also be run standalone; it reloads the dataset independently and requires `pandasql` (auto-installed on first run).

### Notes

- Place the dataset CSV in `../data/` relative to the notebooks directory (or adjust the `pd.read_csv()` path in each notebook)
- Charts are saved to `../docs/`; ensure the `docs/` folder exists before running
- All random seeds are set (`np.random.seed(42)`) for reproducibility

---

## Notebook Summaries

### Notebook 01: Exploratory Data Analysis

**Purpose:** Understand the dataset, establish the financial stakes, and identify the primary churn signals before any modeling.

**Analyses performed:**
- Financial framing: LTV calculation, annualized churn cost, industry benchmarking
- Data quality checks: null values, type conversion (TotalCharges), duplicate detection
- Churn baseline: 26.6% overall rate confirmed from data
- Feature distributions: tenure, contract type, monthly charges, all segmented by churn status
- Approximate cohort retention curves (cross-sectional proxy)
- Correlation matrix for numerical features

**Key insights produced:**
- Churned users have median tenure of 10 months vs 38 months for retained users
- Month-to-month contracts churn at 42.7% vs 2.8% for two-year contracts
- TotalCharges is highly collinear with tenure (r = 0.83) and should be excluded from models

---

### Notebook 02: Behavioral Analysis

**Purpose:** Quantify the independent drivers of churn, build a predictive model, validate a risk segmentation, and develop testable hypotheses.

**Analyses performed:**
- Cohort churn analysis by tenure bucket (5 groups from 0–3 months to 37+ months)
- Multi-feature churn breakdown across 6 categorical variables
- Interaction analysis: contract type × service adoption
- Logistic regression with ordinal encoding, VIF check, and odds ratios with 95% CIs; class imbalance discussed explicitly with rationale for ROC-AUC vs PR-AUC for a risk-scoring use case stated
- ROC and Precision-Recall curves with average precision score
- Model calibration assessment (MAE = 0.032, well-calibrated)
- Evidence-driven three-tier risk segmentation with statistical validation
- Kaplan-Meier survival analysis implemented from scratch
- **Production extension (Section 8):** event-log feature engineering from raw behavioral data (`days_since_last_event`, `activity_velocity`, `support_burden_ratio`) demonstrating the warehouse feature pipeline

**Key insights produced:**
- 0–3 month cohort: 56.8% churn; 37+ month cohort: 11.9% churn
- Odds ratios confirm tenure (OR = 0.481) and contract commitment (OR = 0.495) as the strongest protective factors
- High Risk segment (51.4% churn), Medium Risk (34.7%), Low Risk (10.6%); all pairwise differences p < 0.001
- Month-to-month median survival ~35 months; annual and two-year users rarely churn within observation window
- Four testable hypotheses identified; H1 (annual upgrade offer) selected for controlled experiment

---

### Notebook 03: A/B Experiment Design

**Purpose:** Design a statistically rigorous experiment to test H1 (20% discount on annual upgrade at day 30) and produce a complete experiment specification.

**Analyses performed:**
- Segmentation validation: empirical churn rates vs expected ranges, separation z-tests, driver decomposition
- Baseline establishment: 42.7% churn among month-to-month users
- Randomization design: user-level assignment via customer ID hash, SUTVA and novelty effect documentation
- Pre-experiment validity checks: A/A test protocol, trend stability test, cannibalization sensitivity
- Power analysis: n = 4,234 per group for 3pp MDE at α = 0.05, power = 0.80
- Experiment duration: 343 days total (283 enrollment + 60 observation)
- Metric hierarchy: 60-day retention (primary), upgrade rate + feature adoption (secondary), ARPU + support tickets (guardrail)
- Multiple testing policy: inference applied to primary metric only
- Experiment specification card: complete pre-committed design document

**Key outputs:**
- Required sample: 4,234 users per group
- Full spec card with decision rules pre-committed before results are observed

---

### Notebook 04: Statistical Evaluation

**Purpose:** Analyze simulated experiment results, apply the pre-specified decision framework, and produce a product recommendation.

**Analyses performed:**
- Simulated outcomes: 1,749 users per group (control 43.6% churn, treatment 39.1% churn)
- Two-proportion z-test: Z = 2.68, p = 0.0074 → reject null hypothesis
- 95% confidence interval: [1.2pp, 7.7pp] churn reduction
- Model calibration note: p-value interpretation, multiple testing policy reminder
- Guardrail check: ARPU ratio = 0.952 (conditional pass, above 0.95 floor)
- Pre-specified decision framework: 4-outcome mapping with product recommendation
- Subgroup analysis (HTE): Bonferroni-corrected (α = 0.0125); high-charge and no-add-on users show significant treatment effects
- Revenue impact model: ~$28,000+ annual net impact; positive across full cannibalization range (0–40%)
- Product recommendation: Ship H1, queue H2 (onboarding) as next experiment, post-launch monitoring plan

**Key outputs:**
- Decision: SHIP the annual upgrade offer
- Net annual revenue impact: ~$28,000+ (positive under all sensitivity scenarios)
- Two high-priority precision targeting candidates identified for follow-up

---

### Notebook 05: Warehouse SQL Equivalents

**Purpose:** Translate the Python analyses into production-ready warehouse SQL, demonstrating the skills used daily in a data warehouse environment.

**Queries written:**
- **Q1**: Cohort churn by tenure bucket: CTEs + `CASE WHEN` bucketing + `GROUP BY` aggregation
- **Q2**: Rolling 30-day churn stability: `LAG()` window function + `ROWS BETWEEN` rolling average
- **Q3**: Experiment results by assignment group: CTE join of assignment + outcome tables, conditional aggregation
- **Q4**: LTV and revenue by risk segment: multi-CTE, derived financial metrics (LTV = ARPU / churn_rate)
- **Q5**: Heterogeneous treatment effects: subgroup pivot, conditional aggregation, inline lift calculation

All queries are written in BigQuery dialect and validated against the same dataset via `pandasql`. Each query is framed with a stated business question and annotated to show where it would fit in a production dbt model or scheduled pipeline.

---

## Technical Stack

| Tool | Usage |
|---|---|
| Python 3.x | Core language |
| pandas | Data manipulation |
| numpy | Numerical computing |
| matplotlib / seaborn | Visualization |
| scikit-learn | Logistic regression, model evaluation, PR/ROC curves |
| statsmodels | Logit (exact SEs), VIF, proportion tests |
| scipy | Z-tests, linear regression (trend check) |
| pandasql | SQL execution against DataFrames (Notebook 05) |
| Jupyter Notebook | Interactive analysis environment |

---

*Dataset: IBM Telco Customer Churn (Kaggle). Project context is fictional (Connectly SaaS) for portfolio purposes.*