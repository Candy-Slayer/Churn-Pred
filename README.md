# Telco Customer Churn Prediction

[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)](https://scikit-learn.org/)
[![Optuna](https://img.shields.io/badge/tuned%20with-Optuna-blueviolet)](https://optuna.org/)
[![Streamlit](https://img.shields.io/badge/app-Streamlit-red)](https://streamlit.io/)

Predicts which telecom customers are likely to leave, and only flags them when the prediction is trustworthy. Optuna automatically chooses the model, its hyperparameters, the resampling strategy, and the decision threshold, with a precision floor so the model does not simply label everyone as a churner.

## Why precision matters here

A model that flags every customer catches all churners but is useless for retention work. This project maximizes **recall** (how many leavers are caught) under a **precision floor** (how many flagged customers really leave). The default floor is 60%, set by `MIN_PRECISION` in `notebooks/train.ipynb`.

## Features

- **Automated model selection:** Optuna searches across logistic regression, SVC, KNN, decision tree, random forest, XGBoost and LightGBM.
- **Joint tuning:** model, parameters, sampler (none, SMOTE, Tomek links, SMOTE+Tomek) and optional PCA are searched together.
- **Leak-free evaluation:** resampling, scaling and imputation are fitted inside each cross-validation fold. Thresholds come from out-of-fold predictions.
- **Resumable search:** trials are stored in SQLite, so an interrupted run continues where it stopped.
- **Progress bar:** tqdm shows the best score and model as the search runs.
- **Single-artifact deployment:** `model/model.pkl` holds the full pipeline, decision threshold and metrics. The app needs nothing else.
- **Streamlit app:** enter a customer's details and get a churn probability and a flag.

## Project structure

```
.
├── app/
│   └── main.py              Streamlit app (loads model/model.pkl)
├── data/
│   └── Telco.csv            Customer dataset
├── model/                   Created by training
│   ├── model.pkl            Pipeline, threshold, metrics
│   ├── report.json          Parameters and CV/test metrics
│   ├── trials.csv           Every Optuna trial
│   └── optuna.db            Search history (for resuming)
├── notebooks/
│   ├── eda.ipynb            Exploratory data analysis
│   ├── train.ipynb          Optuna search, final fit, saving
│   └── archive/             Earlier version, reference only
├── requirements.txt
└── README.md
```

## Getting started

### Requirements

- Python 3.12 (tested with this version; other versions are untested)
- Jupyter (installed through `requirements.txt`)

### Installation

```bash
git clone https://github.com/Candy-Slayer/Churn-Pred
cd Churn-Pred
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Explore the data (optional)

```bash
jupyter notebook notebooks/eda.ipynb
```

### 2. Train the model

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace train.ipynb
cd ..
```

The search runs 80 trials by default. Set `TRIALS` in the environment to change it, for example `TRIALS=20`. Running the command again resumes the search.

To view saved results without searching, open `notebooks/train.ipynb`, set `RUN_SEARCH = False`, and run the cells.

### 3. Launch the app

```bash
streamlit run app/main.py
```

If you see "No model found", complete step 2 first.

## How it works

1. **Split:** 82% of rows are used for tuning and training. The remaining 18% are a test set that is only used for the final report.
2. **Search:** each Optuna trial builds a pipeline from its suggested parameters and scores it with 5-fold stratified cross-validation. The objective is recall at the precision floor, with PR-AUC as a tie-breaker.
3. **Threshold:** the threshold is the one with the highest recall whose out-of-fold precision is at least the floor.
4. **Final fit:** the best pipeline is refit on all training rows and saved with its threshold and metrics.

## Results

The saved model is a random forest (250 trees, max depth 9, min samples per leaf 17) trained with Tomek-links resampling. Its decision threshold is 0.418.

| Split | Precision | Recall | F1 | ROC-AUC | PR-AUC | Flagged |
|---|---|---|---|---|---|---|
| Cross-validated (training data) | 0.600 | 0.692 | 0.643 | 0.849 | 0.661 | 30.6% |
| Test (18% held out) | 0.566 | 0.688 | 0.621 | 0.840 | 0.642 | 32.2% |

Cross-validated precision meets the 60% floor. **Test precision is 56.6%, which is below the floor.** Tuning and threshold selection used only training data, so the test set is the more realistic estimate. The 60% target is not guaranteed on new customers.

Full results are in `model/report.json`, and `notebooks/train.ipynb` displays them.

## Acknowledgements

Dataset: Telco customer churn data (`data/Telco.csv`).
