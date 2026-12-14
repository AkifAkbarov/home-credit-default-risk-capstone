# Credit Default Risk Prediction and Cost-Sensitive Underwriting Using Machine Learning

## Project Overview

This project investigates consumer credit default risk using the Home Credit Default Risk relational dataset. The analysis aims to identify key financial and behavioural drivers of loan default, compare multiple predictive models, and design a profit-maximising loan approval policy.

The project combines exploratory data auditing, leakage-free relational feature engineering, 5-fold cross-validated model benchmarking, probability calibration, cost-sensitive thresholding, and SHAP explainability across four modular notebooks.

---

## Business Problem

Consumer lending involves an asymmetric financial trade-off because approving a defaulting borrower costs far more than rejecting a creditworthy applicant. Using a standard `0.50` cutoff on an imbalanced portfolio (~8.07% default rate) approves too many high-risk loans.

This project aims to:
- audit data quality, missingness, and temporal leakage risks across relational tables,
- engineer applicant-level financial and repayment history features,
- compare linear, gradient-boosted, and tabular foundation models,
- calibrate predicted default probabilities and derive a profit-maximising cutoff,
- and provide actionable underwriting recommendations supported by SHAP explanations.

---

## Objectives

- Audit schema integrity, class imbalance, and anomalies across all 8 dataset tables.
- Aggregate historical credit, application, POS, instalment, and credit card records without post-application leakage.
- Benchmark five models using a shared 5-fold Stratified Cross-Validation split.
- Evaluate out-of-fold probability calibration using Platt scaling and Isotonic regression.
- Derive a profit-maximising approval threshold using actual loan amounts (`AMT_CREDIT`) and build a 3-tier lending policy.
- Explain global risk drivers and individual loan decisions using TreeSHAP.

---

## Dataset

The dataset is the Home Credit Default Risk competition dataset from Kaggle:  
https://www.kaggle.com/competitions/home-credit-default-risk

It comprises 8 relational tables (~63.6 million rows), centred on `application_train.csv` (307,511 applications; 8.07% default rate):
- `application_train.csv` (demographics, income, loan terms, external credit scores),
- `bureau.csv` and `bureau_balance.csv` (external credit bureau history),
- `previous_application.csv` (prior loan applications and outcomes),
- `POS_CASH_balance.csv` (monthly point-of-sale and cash loan balances),
- `installments_payments.csv` (repayment timeliness and underpayment records),
- `credit_card_balance.csv` (monthly credit card utilisation and delinquency).

## Machine Learning Models

- Logistic Regression (Balanced Baseline)
- LightGBM (Full — 881 features)
- XGBoost (Full, GPU — 881 features)
- LightGBM (10k sample / Top-50 features)
- TabPFN v2 (10k sample / Top-50 features)

---

## Evaluation Metrics

Models and decision policies were evaluated using:
- ROC-AUC and Precision-Recall AUC (PR-AUC)
- Log-Loss, Brier Score, and Expected Calibration Error (ECE)
- Confusion Matrix
- Portfolio Net Profit and Default Rate Reduction

---

## Key Findings

- **XGBoost (Full)** achieved the strongest performance (`0.79615` OOF ROC-AUC, `0.29275` PR-AUC, `0.06525` Brier Score), just ahead of **LightGBM (Full)** (`0.79605` ROC-AUC).
- On the controlled 10k / Top-50 benchmark, **TabPFN v2** (`0.75790` ROC-AUC, `0.24015` PR-AUC) matched small LightGBM (`0.76062` ROC-AUC) without tuning, while scaling XGBoost to the full dataset added `+0.03825` ROC-AUC.
- Out-of-fold Isotonic calibration corrected overpredicted probabilities in balanced Logistic Regression (`ECE` reduced from `0.31474` to `0.00025`), whereas raw XGBoost was already well-calibrated (`ECE = 0.00274`).
- External credit scores (`APP_EXT_SOURCE_MEAN`), annuity and payment ratios, and recent POS/bureau ratios were the top default drivers.
- Lowering the approval cutoff from `0.50` to `0.189` (under 60% LGD and 15% net margin) reduced the approved default rate from `8.07%` to `5.43%` and increased portfolio net profit by `+957.4M` (`+5.44%`).

---

## Repository Structure

```text
home-credit-default-risk-capstone/
│
├── README.md
├── .gitignore
│
├── notebooks/
│   ├── 01-data-audit-and-eda.ipynb
│   ├── 02-feature-engineering.ipynb
│   ├── 03-modeling-and-tuning.ipynb
│   └── 04-calibration-cost-shap.ipynb
│
└── outputs/
    ├── figures/
    └── results/
```

---

## How to Reproduce the Project

### 1. Clone the Repository

```bash
git clone https://github.com/AkifAkbarov/home-credit-default-risk-capstone.git
cd home-credit-default-risk-capstone
```

### 2. Install Dependencies

```bash
pip install numpy pandas pyarrow scikit-learn lightgbm xgboost tabpfn shap matplotlib seaborn joblib torch
```

### 3. Prepare the Dataset

Download the Home Credit Default Risk dataset from Kaggle into `data/raw/` (or attach the competition dataset in Kaggle).

### 4. Run the Notebooks Sequentially

Run all cells from top to bottom in order:

```text
notebooks/01-data-audit-and-eda.ipynb
notebooks/02-feature-engineering.ipynb
notebooks/03-modeling-and-tuning.ipynb
notebooks/04-calibration-cost-shap.ipynb
```

---

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-EB5B2B)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-02569B)
![TabPFN](https://img.shields.io/badge/TabPFN-v2-6B4FBB)
![SHAP](https://img.shields.io/badge/SHAP-0.54.1-FF4B4B)
## Dependencies

Main Python libraries used:
- pandas, numpy, pyarrow
- scikit-learn
- lightgbm, xgboost, tabpfn
- shap
- matplotlib, seaborn
- joblib, torch

---

## Business Insights

- Replace default `0.50` probability cutoffs with cost-sensitive thresholds aligned to lender loss and margin ratios (`t* = 0.189`).
- Deploy a 3-tier underwriting policy: **Auto-Approve** (`PD < 0.11`, 78.3% volume, 4.1% default rate), **Manual Review** (`0.11 <= PD < 0.24`, 14.9% volume, 16.7% default rate), and **Auto-Reject** (`PD >= 0.24`, 6.9% volume, 35.3% default rate).
- Monitor 12–24 month external bureau debt and instalment repayment ratios to catch early financial stress.
- Use TreeSHAP waterfall plots to generate transparent reason codes for declined or manually reviewed applications.

---

## Limitations

- Profit simulations assume uniform Loss Given Default (60%) and net margin (15%) across loans rather than product-specific recovery rates.
- SHAP analysis surfaced gender indicators among top predictors; protected attributes and proxies must be removed and audited for fairness before live deployment.
- Static historical snapshots require ongoing population drift monitoring in production.

---

## AI Usage Disclosure

Generative AI tools (Google Gemini) were used to assist with Python code structuring, debugging, memory optimisation, and initial drafting and formatting of repository documentation. All analytical decisions, leakage prevention rules, financial assumptions, and final text were reviewed, rewritten, and verified independently by the author in accordance with the Business Data Analytics Project handbook.

---

## Author

Akif Akbarov 

MSc in IT for Business Data Analytics — International Business School (IBS)
