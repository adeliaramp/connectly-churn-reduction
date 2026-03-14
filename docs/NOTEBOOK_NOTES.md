# Notebook Notes — Reviewer Reference

This file documents known limitations, re-run instructions, and licensing notes for the Connectly Churn Reduction portfolio project.

---

## 1. Known Limitations

### NB01 — EDA

**Churn rate rounding (26.5% vs 26.6%)**
The raw data produces 1,869 churned / 7,032 total = 26.57%. Some cells display this as 26.5% and others as 26.6% depending on rounding convention. The README and financial estimates use 26.6% (round-half-up). This has no material effect on any downstream calculation.

**Cross-sectional retention curves**
The cohort retention curves in NB01 are constructed cross-sectionally: each tenure bucket represents a different cohort of customers observed at a single point in time, not the same customers tracked over time. This approximation is a standard workaround when longitudinal tracking data is unavailable. In a production setting, true cohort retention curves would be derived from event-log data with individual-level timestamps.

### NB03 — Experiment Design

**Daily MTM enrollment assumption (15/day)**
The experiment duration calculation assumes 15 new month-to-month users enroll per day reaching day 25–35 of their subscription. This is a back-of-envelope estimate derived from the dataset's contract mix and overall user count. In production, the actual enrollment rate would come from a live event stream (e.g., a CRM trigger at day 25 of each user's tenure). Enrollment rate uncertainty is the primary driver of uncertainty in the 177-day duration estimate.

**Experiment duration discrepancy (177 days vs 343 days)**
The spec card headline quotes 177 days, which corresponds to a 1,749-user-per-group analysis (the powered n for a 4.5pp observed effect). The full power analysis targets 4,234 users/group for a 3pp MDE, which requires ~343 days. The 177-day figure reflects the duration needed to observe the effect size that was actually observed in the simulation; the pre-registered 343-day figure is the correct planning horizon for the 3pp MDE design.

### NB04 — Statistical Evaluation

**Simulated experiment outcomes**
The dataset is observational (IBM Telco, cross-sectional). No live experiment was run. NB04 simulates treatment and control outcomes using `np.random.seed(42)` and parameters derived from NB02's logistic regression predictions. All reported p-values, confidence intervals, and revenue estimates are computed from this simulation. The statistical methodology is valid; the numerical results are illustrative.

**n=1,749 vs n=4,234 per group**
The simulation uses n=1,749/group (the sample available after applying the eligibility filter to the dataset) rather than the pre-registered n=4,234/group. This means the reported experiment is underpowered for the 3pp MDE — but the observed 4.5pp effect is large enough that it achieves significance at n=1,749. The power analysis in NB03 should be understood as the design for a production experiment; NB04 demonstrates the analytical framework on a smaller simulated sample.

**ARPU guardrail borderline language**
The ARPU ratio of 0.952 is above the 0.95 floor, producing a "conditional pass" rather than a clean pass. The product recommendation in NB04 notes this explicitly and specifies a post-launch monitoring trigger at 0.94.

---

## 2. Re-Run Instructions

Follow these steps to fully reproduce the project from a clean clone.

### Prerequisites

- Python 3.10 or higher
- pip

### Steps

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd connectly-churn-reduction
   ```

2. **Download the dataset**
   Visit [https://www.kaggle.com/datasets/blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and download `WA_Fn-UseC_-Telco-Customer-Churn.csv`. Place it in the `data/` folder:
   ```
   data/WA_Fn-UseC_-Telco-Customer-Churn.csv
   ```

3. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS / Linux
   venv\Scripts\activate           # Windows
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Verify the docs/ folder exists**
   The `docs/` folder is included in the repository. If it were missing, create it:
   ```bash
   mkdir -p docs
   ```

6. **Run notebooks in order**
   ```bash
   jupyter notebook
   ```
   Open and run each notebook top-to-bottom in this sequence:
   1. `notebooks/01_eda.ipynb`
   2. `notebooks/02_churn_analysis.ipynb`
   3. `notebooks/03_experiment_design.ipynb`
   4. `notebooks/04_statistical_evaluation.ipynb`

   Each notebook independently reloads and cleans the raw dataset, so they can also be run standalone in any order. Running in sequence ensures any implicit assumptions about prior outputs are satisfied.

7. **Verify chart output**
   After running all notebooks, the `docs/` folder should contain 20 PNG files (see chart inventory below). Any pre-existing PNGs from a previous run are overwritten.

### Reproducibility note

All notebooks set `np.random.seed(42)` at the top of any cell involving random sampling. Output values are deterministic across runs on the same Python + library version. Minor floating-point differences may appear across operating systems or library versions.

---

## 3. Dataset License Note

The IBM Telco Customer Churn dataset was published on Kaggle by the IBM Watson Analytics team and is listed under a **public domain / CC0** license. It may be freely used for educational and portfolio purposes.

**Verify license before commercial use:** License terms on Kaggle can be updated by dataset owners. If you intend to use this dataset in a commercial product or publication, confirm the current license at the source URL before proceeding:

> https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The customer records in this dataset are synthetic (IBM-generated) and do not represent real individuals.

---

## 4. Chart Inventory

All PNG files in `docs/` are auto-generated by the notebooks. They are excluded from version control via `.gitignore`. Run the notebooks to regenerate them.

| File | Source notebook | savefig() call |
|---|---|---|
| `01_churn_distribution.png` | 01_eda.ipynb | `../docs/01_churn_distribution.png` |
| `01_tenure_by_churn.png` | 01_eda.ipynb | `../docs/01_tenure_by_churn.png` |
| `01_contract_churn.png` | 01_eda.ipynb | `../docs/01_contract_churn.png` |
| `01_charges_by_churn.png` | 01_eda.ipynb | `../docs/01_charges_by_churn.png` |
| `01_cohort_retention_curves.png` | 01_eda.ipynb | `../docs/01_cohort_retention_curves.png` |
| `01_correlation_heatmap.png` | 01_eda.ipynb | `../docs/01_correlation_heatmap.png` |
| `02_cohort_churn.png` | 02_churn_analysis.ipynb | `../docs/02_cohort_churn.png` |
| `02_feature_churn_rates.png` | 02_churn_analysis.ipynb | `../docs/02_feature_churn_rates.png` |
| `02_interaction_contract_addons.png` | 02_churn_analysis.ipynb | `../docs/02_interaction_contract_addons.png` |
| `02_odds_ratios_roc.png` | 02_churn_analysis.ipynb | `../docs/02_odds_ratios_roc.png` |
| `02_calibration_plot.png` | 02_churn_analysis.ipynb | `../docs/02_calibration_plot.png` |
| `02_risk_segmentation.png` | 02_churn_analysis.ipynb | `../docs/02_risk_segmentation.png` |
| `02_survival_curves.png` | 02_churn_analysis.ipynb | `../docs/02_survival_curves.png` |
| `03_segmentation_validation.png` | 03_experiment_design.ipynb | `../docs/03_segmentation_validation.png` |
| `03_baseline_stability.png` | 03_experiment_design.ipynb | `../docs/03_baseline_stability.png` |
| `03_power_curve.png` | 03_experiment_design.ipynb | `../docs/03_power_curve.png` |
| `04_ab_test_results.png` | 04_statistical_evaluation.ipynb | `../docs/04_ab_test_results.png` |
| `04_arpu_guardrail.png` | 04_statistical_evaluation.ipynb | `../docs/04_arpu_guardrail.png` |
| `04_results_dashboard.png` | 04_statistical_evaluation.ipynb | `../docs/04_results_dashboard.png` |
| `04_hte_subgroups.png` | 04_statistical_evaluation.ipynb | `../docs/04_hte_subgroups.png` |
