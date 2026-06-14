# Telco Customer Churn Prediction & Retention System

AI-powered customer churn prediction and retention recommendation system built on the **IBM Telco Customer Churn** dataset. The pipeline covers data cleaning, exploratory analysis, feature engineering, multi-model training, automatic model selection, SHAP explainability, and an interactive Streamlit dashboard.

## Features

- **Data Cleaning & Preprocessing** — Handles missing values, type conversion, and target encoding
- **Exploratory Data Analysis** — Automated visualizations (churn distribution, feature distributions, correlation heatmap)
- **Feature Engineering** — Derived features (tenure groups, charge ratios, service counts)
- **Multi-Model Training** — Logistic Regression, Random Forest, XGBoost
- **Model Comparison** — Accuracy, Precision, Recall, F1 Score, ROC-AUC
- **Automatic Best Model Selection** — Based on ROC-AUC with F1 tiebreaker
- **SHAP Explainable AI** — Summary plots and feature importance
- **Streamlit Dashboard** — Interactive churn prediction and retention recommendations

## Project Structure

```
telco-churn-retention/
├── app.py                  # Streamlit dashboard
├── train_model.py          # End-to-end training pipeline
├── config.py               # Paths and configuration
├── requirements.txt        # Python dependencies
├── README.md
├── .gitignore
├── data/                   # Dataset (auto-downloaded)
├── models/                 # Saved model artifacts
├── outputs/
│   ├── eda/                # EDA visualizations
│   └── shap/               # SHAP plots and importance
└── src/
    ├── data_loader.py      # Dataset download & loading
    ├── preprocessing.py    # Cleaning & preprocessing
    ├── feature_engineering.py
    ├── eda.py              # Exploratory data analysis
    ├── model_training.py   # Model definitions
    ├── evaluation.py       # Metrics & model selection
    ├── shap_analysis.py    # SHAP explainability
    └── recommendations.py  # Retention recommendation engine
```

## Quick Start

### 1. Clone and set up environment

```bash
git clone <your-repo-url>
cd telco-churn-retention
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Train models

```bash
python train_model.py
```

This will:
1. Download the IBM Telco dataset automatically
2. Clean, engineer features, and run EDA
3. Train Logistic Regression, Random Forest, and XGBoost
4. Compare models and save the best one
5. Generate SHAP analysis plots

To skip SHAP (faster training):

```bash
python train_model.py --skip-shap
```

### 3. Launch the dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Dashboard Pages

| Page | Description |
|------|-------------|
| **Home** | Project overview and best model metrics |
| **Predict Churn** | Enter customer details, get churn probability and retention actions |
| **Model Performance** | Side-by-side comparison of all trained models |
| **EDA Insights** | Generated exploratory data analysis charts |
| **SHAP Analysis** | Feature importance and SHAP summary plots |

## Retention Recommendations

The system generates personalized retention actions based on:

- Churn probability tier (Low / Medium / High / Critical)
- Contract type (month-to-month upsell)
- Tenure (onboarding support for new customers)
- Monthly charges (pricing review)
- Missing add-on services (security, tech support)
- Payment method (billing optimization)

## Model Selection Criteria

Models are ranked by **ROC-AUC** on the held-out test set. If two models tie, **F1 Score** is used as the tiebreaker. Cross-validation ROC-AUC is also reported for stability assessment.

## Dataset

[IBM Telco Customer Churn Dataset](https://github.com/IBM/telco-customer-churn-on-ibm-cloud)

The dataset is downloaded automatically on first run. You can also place `Telco-Customer-Churn.csv` manually in the `data/` folder.

## Requirements

- Python 3.9+
- See `requirements.txt` for full dependency list

## License

MIT License — feel free to use and modify for your projects.
