# Cost-Optimization-Engine-for-Cloud-Infrastructure-in-Fintech
A Python-based FinTech cloud cost optimization engine that analyzes billing and resource usage, detects idle resources and cost anomalies, forecasts future expenditure, and generates explainable optimization recommendations while considering SLA, criticality, security, and compliance constraints.

# FinOptiCloud: An Explainable, SLA-Aware Cost Optimization Framework for FinTech Cloud Infrastructure

An explainable, data-driven framework for analyzing cloud expenditure, detecting anomalous billing patterns, forecasting future costs, identifying potential optimization candidates, and assessing the availability of Service Level Agreement (SLA) evidence.

FinOptiCloud combines billing analytics with rule-based decision support to help investigate potentially inefficient cloud expenditure while avoiding unsupported assumptions about service reliability or cost savings.

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Dataset Description](#dataset-description)
- [Methodology](#methodology)
- [Mathematical Formulation](#mathematical-formulation)
- [Installation and Setup](#installation-and-setup)
- [Running the Pipeline](#running-the-pipeline)
- [Implementation Examples](#implementation-examples)
- [Experimental Results](#experimental-results)
- [External Dataset Validation](#external-dataset-validation)
- [PaySim Cross-Domain Evaluation](#paysim-cross-domain-evaluation)
- [SLA Evidence Assessment](#sla-evidence-assessment)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Reproducibility and Responsible Use](#reproducibility-and-responsible-use)
- [Acknowledgements](#acknowledgements)

## Overview

Cloud infrastructure is essential for modern FinTech applications, including digital payments, financial analytics, transaction processing, and customer-facing financial services. However, growing cloud expenditure can make it difficult to identify inefficient resource usage, unusual billing patterns, and opportunities for cost optimization.

Reducing infrastructure expenditure is not sufficient on its own. Any proposed optimization must also account for service reliability, performance requirements, and contractual SLAs.

**FinOptiCloud** addresses this problem through an integrated analytical pipeline that processes cloud billing records, derives cost-related features, detects anomalous expenditure, forecasts future costs, screens potential optimization candidates, and assesses whether the available data supports SLA-related decisions.

The framework is designed to provide interpretable findings for human review rather than automatically modifying production infrastructure.

## Problem Statement

Cloud billing datasets contain useful information about expenditure, resource usage, service categories, regions, and billing periods. Nevertheless, high expenditure does not necessarily indicate resource waste, and unusual cost patterns do not automatically imply that an infrastructure change is safe.

The principal challenges addressed by FinOptiCloud are:

1. Identifying unusual expenditure using statistical and contextual analysis.
2. Understanding expenditure relative to service categories and resource usage.
3. Forecasting future expenditure using historical cost patterns.
4. Screening records that may warrant further optimization investigation.
5. Distinguishing billing-derived findings from SLA conditions that require operational telemetry.
6. Preventing unsupported savings claims and infrastructure modifications without human approval.

## Objectives

The project aims to:

- Standardize and preprocess cloud billing records.
- Engineer features for cost and resource-efficiency analysis.
- Identify potentially anomalous expenditure.
- Forecast aggregate cloud expenditure and evaluate predictive performance.
- Screen potential optimization candidates using explicit rules.
- Assess the availability of evidence needed for SLA-related decisions.
- Evaluate the framework using a chronological train-test split and an external billing dataset.
- Provide an explainable, reproducible workflow for cloud cost analysis.

## Key Features

| Component | Purpose |
|---|---|
| Billing data ingestion | Loads and standardizes billing records. |
| Data preprocessing | Checks data quality and prepares records for analysis. |
| Feature engineering | Derives cost, utilization, duration, and service-relative features. |
| Anomaly detection | Combines statistical and contextual anomaly indicators. |
| Cost forecasting | Estimates future expenditure using a linear trend with weekday effects. |
| Candidate screening | Identifies records requiring further cost-efficiency investigation. |
| SLA evidence assessment | Identifies whether available evidence supports SLA-related assessment. |
| Human review | Requires manual review before infrastructure changes. |
| Experimental evaluation | Compares forecasting performance and summarizes screening outcomes. |

## System Architecture

The FinOptiCloud pipeline follows these stages:

```text
          Cloud Billing Dataset
                    |
                    v
           Billing Ingestion
                    |
                    v
        Preprocessing and Cleaning
                    |
                    v
          Feature Engineering
                    |
                    v
          +---------+---------+
          |                   |
          v                   v
   Anomaly Detection    Cost Forecasting
          |                   |
          +---------+---------+
                    |
                    v
       Optimization Candidate
              Screening
                    |
                    v
         SLA Evidence Assessment
                    |
                    v
         Human Review and Approval
                    |
                    v
       Further Investigation or Action
```

The anomaly detection and forecasting components operate as separate analytical branches. Their outputs support candidate assessment and expenditure planning.

The pipeline does not automatically resize, stop, or de-provision cloud resources.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main implementation language. |
| Pandas | Data ingestion, preprocessing, transformation, and analysis. |
| NumPy | Numerical operations and statistical calculations. |
| Scikit-learn, where used by the evaluation scripts | Supporting statistical or model evaluation operations. |
| Matplotlib, where used by the plotting scripts | Visualization of expenditure, anomaly results, and forecasting performance. |
| JSON and CSV/TSV files | Storage and exchange of intermediate results and evaluation outputs. |
| Git and GitHub | Version control and project management. |

The precise dependencies should be taken from the repository's `requirements.txt`; the table describes the principal technologies used or associated with the analytical workflow.

## Repository Structure

The repository is organized around data preparation, anomaly detection, forecasting, candidate screening, SLA assessment, and evaluation.

```text
Cost-Optimization-Engine-for-Cloud-Infrastructure-in-Fintech/
│
├── data/
│   ├── cloud_billing_data.csv
│   ├── canonical_run/
│   └── external_validation/
│       └── results/
│
├── Dataset analysis/
│   ├── billing_ingestion.py
│   ├── preprocess_dataset.py
│   ├── split_dataset.py
│   └── feature_engineering.py
│
├── Anomaly Detection/
│   └── anomaly_detection.py
│
├── Forecasting/
│   └── forecasting_utils.py
│
├── requirements.txt
├── README.md
└── ...
```

**Note:** This is a high-level representation of the principal project areas, not a guarantee that every listed file is present at exactly this location. Use the current repository tree as the source of truth, particularly for canonical script variants and generated artifacts.

The `data/canonical_run/` directory contains the canonical pipeline outputs, while `data/external_validation/results/` contains outputs associated with external dataset experiments.

## Dataset Description

### Primary dataset

The primary dataset is a cloud billing dataset containing 1,000 records and 15 columns. It is stored as `data/cloud_billing_data.csv`.

Despite the `.csv` extension, the original file uses **tab-separated values (TSV)**. The ingestion procedure must therefore use the appropriate delimiter.

| Property | Value |
|---|---|
| Number of records | 1,000 |
| Number of columns | 15 |
| Observation period | June 30–August 29, 2024 |
| Unique dates | 61 |
| Total recorded expenditure | ₹177,222,845 |
| Training records | 812 |
| Test records | 188 |
| Training period ends | August 16, 2024 |
| Test period begins | August 17, 2024 |

The dataset includes expenditure and resource-related information used to derive cost indicators, utilization features, and service-relative comparisons.

### Data preparation

The preprocessing and feature-engineering stages include:

- Loading and standardizing billing fields.
- Checking dates, costs, utilization values, and durations.
- Preparing chronological training and testing subsets.
- Computing cost-related and service-relative features.
- Establishing screening thresholds from training data where applicable.
- Preparing records for anomaly detection, forecasting, and candidate screening.

The canonical chronological split contains 812 training records and 188 test records. The split is time-based rather than randomly shuffled to reduce the risk of using future observations when evaluating historical predictions.

## Methodology

### 1. Billing Data Ingestion

The ingestion component loads the source billing data and standardizes it for subsequent processing.

Because the original dataset is tab-separated, the delimiter must be handled explicitly.

```python
import pandas as pd

dataset_path = "data/cloud_billing_data.csv"

df = pd.read_csv(dataset_path, sep="\t")

print("Dataset shape:", df.shape)
print(df.head())
print(df.columns.tolist())
```

This example demonstrates the loading operation. The repository's ingestion script remains the main implementation for the complete data-ingestion procedure.

### 2. Preprocessing and Feature Engineering

Preprocessing prepares the billing records for analysis. Feature engineering derives additional indicators from available expenditure and resource attributes.

For example, the duration of a usage record can be expressed as:

```python
df["Usage Start Date"] = pd.to_datetime(
    df["Usage Start Date"],
    errors="coerce"
)

df["Usage End Date"] = pd.to_datetime(
    df["Usage End Date"],
    errors="coerce"
)

df["Usage Duration Hours"] = (
    df["Usage End Date"] - df["Usage Start Date"]
).dt.total_seconds() / 3600
```

This example assumes the source columns use the indicated names. Adapt the column names to the dataset schema if necessary.

The canonical feature-engineering stage generates 43 columns, including cost-related, duration, utilization, and service-relative features.

### 3. Anomaly Detection

FinOptiCloud uses statistical and contextual rules to identify records that warrant further investigation.

The statistical component uses the Interquartile Range (IQR) and Z-score methods.

**IQR-based detection**

IQR is defined as:

IQR = Q3 − Q1

The lower and upper bounds are:

Lower bound = Q1 − 1.5 × IQR

Upper bound = Q3 + 1.5 × IQR

An observation outside these bounds can be flagged for investigation.

**Z-score detection**

The Z-score measures how far an observation lies from the mean in standard-deviation units:

z = (x − μ) / σ

Here, x is the observation, μ is the mean, and σ is the standard deviation. The configured statistical rule flags observations where the absolute Z-score exceeds 3.

Contextual rules supplement statistical detection using available expenditure and utilization information. The combined anomaly indicator brings the configured detection signals together.

An anomaly flag indicates an unusual pattern; it does not independently prove fraud, resource waste, or avoidable expenditure.

### 4. Cost Forecasting

The forecasting component uses a linear-trend model with weekday effects to estimate aggregate expenditure.

A general representation is:

Ĉ(t + h) = f(C1, C2, ..., Ct)

where:

- Ĉ(t + h) is the predicted expenditure.
- Ct represents historical expenditure at interval t.
- h is the forecasting horizon.
- f is the forecasting function.

The model is evaluated against baseline methods using a chronological test set.

The forecasting component supports expenditure planning. A predicted expenditure value is not equivalent to a cost-saving estimate.

### 5. Optimization Candidate Screening

Candidate screening uses available cost, utilization, anomaly, and engineered-feature information to identify records that may require further investigation.

The process uses explicit rules rather than a learned model that directly calculates an optimal infrastructure configuration.

Candidate records should be interpreted as **potential optimization opportunities**, not confirmed inefficiencies or guaranteed savings.

### 6. SLA Evidence Assessment

The SLA assessment stage considers whether the available dataset contains the evidence needed to evaluate service-level requirements.

Billing data alone cannot establish all operational properties, such as:

- Actual service availability.
- Application response latency.
- Contractual SLA targets.
- Incident frequency and duration.
- The performance impact of a proposed resource change.

When necessary evidence is absent, the system classifies SLA compliance as `NOT_VERIFIABLE`.

This distinction is important: unavailable evidence does not establish either compliance or a violation.

### 7. Human Review

FinOptiCloud is designed as a decision-support system. Its analytical outputs inform human review, and the current implementation does not automatically modify infrastructure.

Any production optimization would require additional validation, operational safeguards, and approval procedures.

## Mathematical Formulation

Let the billing dataset be:

D = {x₁, x₂, ..., xₙ}

where each record contains available cost, usage, utilization, service, region, and timestamp information.

**Cost per unit of usage**

eᵢ = cᵢ / qᵢ, where qᵢ > 0

**Service-relative expenditure deviation**

dᵢ = cᵢ − median expenditure for service sᵢ

**Cost optimization objective**

Minimize C(A)

subject to:

Sₖ(A) ≥ τₖ, for k = 1, 2, ..., K

Here, A represents potential infrastructure adjustments, C(A) is the resulting expenditure, Sₖ(A) is a relevant service-level performance measure, and τₖ is its required threshold.

The constrained objective is conceptual. The implemented pipeline does not directly solve for an optimal infrastructure configuration because the available billing data is insufficient to evaluate every operational constraint.

## Installation and Setup

### Prerequisites

- Python installed on your system.
- Git.
- Access to the project repository.
- The primary billing dataset, subject to its applicable usage permissions.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Cost-Optimization-Engine-for-Cloud-Infrastructure-in-Fintech.git

cd Cost-Optimization-Engine-for-Cloud-Infrastructure-in-Fintech
```

Replace `YOUR_USERNAME` with the actual GitHub account or organization that hosts the repository.

### 2. Create a virtual environment

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

On Linux, macOS, or GitHub Codespaces:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `requirements.txt` does not include every dependency used by the current scripts, update it from the project's actual environment before publishing the repository.

### 4. Verify the dataset

```python
from pathlib import Path
import pandas as pd

path = Path("data/cloud_billing_data.csv")

if not path.exists():
    raise FileNotFoundError(f"Dataset not found: {path}")

df = pd.read_csv(path, sep="\t")

print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(df.head())
```

The expected primary dataset contains 1,000 records and 15 columns.

## Running the Pipeline

Run commands from the repository root and use the canonical versions of scripts where they exist. The following commands illustrate the main stages; exact script paths and arguments should match the current repository.

### Step 1: Data ingestion

```bash
python "Dataset analysis/billing_ingestion.py"
```

### Step 2: Preprocessing

```bash
python "Dataset analysis/preprocess_dataset.py"
```

### Step 3: Chronological splitting

```bash
python "Dataset analysis/split_dataset.py"
```

### Step 4: Feature engineering

```bash
python "Dataset analysis/feature_engineering.py"
```

### Step 5: Anomaly detection

```bash
python "Anomaly Detection/anomaly_detection.py"
```

### Step 6: Forecasting and evaluation

Use the forecasting evaluation or canonical forecasting scripts available in the `Forecasting/` directory.

```bash
python "Forecasting/forecasting_utils.py"
```

**Important:** `forecasting_utils.py` may contain reusable functions rather than a standalone pipeline entry point. If it is not executable as a script, run the project's actual forecasting evaluation entry point instead.

Candidate screening, SLA assessment, and external validation should similarly be run through their corresponding implemented scripts. Review their command-line arguments and output paths before execution.

The canonical run outputs are organized under `data/canonical_run/`. External validation outputs are organized under `data/external_validation/results/`.

## Experimental Results

The primary evaluation uses a chronological split consisting of 812 training records and 188 test records. The test period covers 13 unique dates, making the forecasting results preliminary.

### Anomaly detection

| Metric | Training set | Test set |
|---|---:|---:|
| Total records | 812 | 188 |
| Records flagged by combined anomaly detection | 104 | 23 |
| Percentage flagged | 12.81% | 12.23% |
| Statistical anomaly flags | 60 | 10 |
| Contextual flags | 51 | 14 |

Statistical and contextual flags can overlap. Their counts should therefore not be added to obtain the combined anomaly count.

The combined detector identifies unusual records for further investigation. Since the dataset does not provide verified anomaly labels, the flag counts should not be interpreted as classification accuracy.

### Forecasting performance

The following results were obtained on the canonical chronological test set.

| Forecasting method | MAE (₹) | RMSE (₹) | WAPE |
|---|---:|---:|---:|
| Linear trend with weekday effects | 902,218.80 | 1,180,874.39 | 40.71% |
| Naive baseline | 1,275,103.46 | 1,420,293.55 | 57.54% |
| Historical-average baseline | 1,087,944.45 | 1,232,780.11 | 49.09% |

The proposed forecasting method achieved lower MAE, RMSE, and WAPE than the two evaluated baselines on this test period.

The small test period limits the strength of this conclusion. Further evaluation across longer observation periods and additional datasets is required to assess generalization.

### Optimization candidate screening

The canonical feature-engineering and screening results identify:

| Dataset split | Potential candidates |
|---|---:|
| Training set | 51 |
| Test set | 14 |

These are screening outcomes rather than confirmed cases of resource waste. Their operational value must be established through further investigation.

## External Dataset Validation

FinOptiCloud also includes exploratory evaluation using the Microsoft FinOps Toolkit FOCUS 1.0 billing dataset.

| Property | Value |
|---|---:|
| Records | 135,272 |
| Columns | 96 |
| Currency | USD |
| Coverage | June 1–19, 2024 |
| Net billed cost | $35,445.86 |
| Positive-cost records | 90,840 |
| Negative-cost records | 40,143 |
| Zero-cost records | 4,289 |

The dataset contains negative billed-cost records, which may reflect credits, adjustments, or other billing semantics. These records must not automatically be treated as errors.

This external experiment supports investigation of the framework's compatibility with a different billing schema. It does not, by itself, establish generalization across cloud providers, validate all model outputs, or demonstrate SLA compliance.

## PaySim Cross-Domain Evaluation

A separate experiment evaluates the transferability of FinOptiCloud's anomaly-screening methodology using PaySim, a synthetic financial transaction dataset containing 6,362,620 transactions and 8,213 simulated fraud cases.

This experiment is a cross-domain stress test, not a financial fraud detection feature of FinOptiCloud.

### Experimental findings

The original statistical anomaly-screening methodology achieved the following results on the chronological held-out PaySim test partition:

| Metric | Result |
|---|---:|
| Fraud recall | 64.03% |
| Precision | 0.9488% |
| Transactions flagged | 270,354 |
| False positives | 267,789 |

The results indicate partial transfer of statistical screening signals, but poor alert efficiency.

A separately trained PaySim Random Forest classifier achieved 97.78% precision and 46.18% recall at its frozen test threshold. This is a domain-specific supervised baseline, not a transferred FinOptiCloud detector.

A further PaySim-specific origin-balance equality rule achieved 100% precision and 97.1543% recall on the held-out test partition. This rule was developed separately and is not part of the original FinOptiCloud methodology.

### Interpretation and limitations

- PaySim is synthetic and does not represent the full complexity of real banking transactions.
- Financial fraud labels are not interchangeable with general anomaly labels.
- Cloud utilization and service-cost features have no direct equivalents in PaySim.
- The adapted contextual detector is not an exact reproduction of the original cloud contextual logic.
- The origin-balance rule requires independent validation on other datasets.
- These results do not establish FinOptiCloud as a production-ready fraud detection system.

The complete methodology, experiment design, comparisons, and limitations are documented in [the final PaySim experiment report](PaySim%20Analysis/reports/11_final_experiment_consolidation.md).

## SLA Evidence Assessment

The framework distinguishes candidate risk assessment from actual SLA verification.

The canonical test set contains the following decision categories:

| Decision category | Records | Associated expenditure |
|---|---:|---:|
| BLOCKED | 47 | ₹6,316,300 |
| PROVISIONAL_CANDIDATE | 9 | ₹522,153 |
| REVIEW_REQUIRED | 54 | ₹12,578,733 |
| ROUTINE_MONITORING | 78 | ₹9,393,276 |
| **Total** | **188** | **₹28,810,462** |

The expenditure associated with a category is not the amount saved by that category. In particular, the ₹522,153 associated with provisional candidates is expenditure recorded for those records, not realized savings.

SLA compliance remains `NOT_VERIFIABLE` where the necessary contractual targets or operational telemetry are unavailable. Candidate decisions therefore support review and prioritization rather than automatic execution.

## Limitations

The current implementation has several limitations:

1. **Limited observation period:** The primary dataset covers 61 unique dates, and the forecasting test set covers 13 dates.
2. **No verified anomaly labels:** The dataset does not establish ground-truth anomaly classifications.
3. **Limited SLA telemetry:** Billing records alone cannot establish actual availability, response-time compliance, or the impact of resource changes.
4. **Candidate screening is not proof of waste:** Flagged records require contextual and operational investigation.
5. **Savings are not directly measured:** Potential expenditure differences and scenario estimates must not be presented as realized savings.
6. **No autonomous infrastructure control:** The framework does not automatically modify deployed cloud resources.
7. **External validation is exploratory:** Schema compatibility and exploratory results do not establish universal model generalization.

## Future Enhancements

Potential extensions include:

- Integrating operational telemetry for availability, latency, incidents, and workload demand.
- Evaluating anomaly detection using verified incident or anomaly labels.
- Expanding forecasting experiments across longer periods and multiple cloud billing datasets.
- Evaluating candidate screening against expert-reviewed optimization decisions.
- Integrating provider-specific billing formats and standard cost schemas.
- Estimating savings only after applying validated changes and measuring the resulting expenditure.
- Developing a controlled deployment workflow with explicit approval, rollback, and SLA monitoring.
- Extending the framework to test how uncertainty in forecasts and operational measurements affects candidate prioritization.

## Reproducibility and Responsible Use

For reproducible experiments:

- Use the canonical dataset and chronological split.
- Preserve the distinction between training and test periods.
- Calculate data-dependent thresholds using training data where specified.
- Record the exact configuration and script versions used for each run.
- Preserve generated evaluation outputs separately from raw input data.
- Avoid comparing results from different dataset splits as though they came from the same experiment.

Before publishing, verify that all referenced scripts and figures exist in the repository and that any included datasets may legally be redistributed.

**FinOptiCloud is an analytical decision-support framework, not a substitute for cloud-provider monitoring, contractual SLA evaluation, or human approval of production changes.**

## Acknowledgements

The author acknowledges the academic guidance and support received during the development of this project.

