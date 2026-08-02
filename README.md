# CVD Assessment: Machine Learning for Heart Attack Risk Prediction

This repository accompanies a comparative study on **cardiovascular disease (CVD) risk assessment**, specifically binary prediction of whether a respondent has had a heart attack (`HadHeartAttack`), using large-scale U.S. behavioral health survey data. The work evaluates classical, boosting, neural, and ensemble learners under a consistent preprocessing and validation protocol, then packages the best-performing model for reproducible inference.

The emphasis of this project is **empirical model comparison and interpretability of survey-based risk factors**, not production systems engineering.

---

## Research Objective

Cardiovascular disease remains a leading cause of mortality worldwide. Population health surveys capture lifestyle, comorbidity, and demographic signals that may support **early risk stratification** at scale. This study asks:

1. How well can standard supervised learning methods discriminate prior heart-attack status from BRFSS-style self-reported features?
2. Which model families trade off discrimination (AUC), overall accuracy, and sensitivity to the minority (positive) class most effectively under class imbalance?
3. Which survey attributes are most strongly associated with the outcome?

---

## Dataset

**Download the dataset:** [heart_2022_with_nans.csv (Google Drive)](https://drive.google.com/file/d/10dVCHKwCqmpxuFcxjqA_qtITtRUIAp7M/view?usp=sharing)

Direct link: https://drive.google.com/file/d/10dVCHKwCqmpxuFcxjqA_qtITtRUIAp7M/view?usp=sharing

The CSV is **not included in this repository** (it is listed in `.gitignore`). After downloading, place `heart_2022_with_nans.csv` in the **project root**.

| Item | Detail |
|------|--------|
| Source | CDC **Behavioral Risk Factor Surveillance System (BRFSS) 2022** heart-disease indicators |
| Filename | `heart_2022_with_nans.csv` |
| Location in repo | Not committed — download via the link above and put in project root |
| Raw size | **445,132** respondents × **40** attributes |
| After complete-case filtering | **246,022** respondents (rows with any missing value removed) |
| Target | `HadHeartAttack` — `No` (0) / `Yes` (1) |
| Predictors | 39 features (33 categorical, 6 continuous), including demographics, general health, comorbidities (e.g. angina, stroke, diabetes, COPD), behaviors (smoking, alcohol, activity, sleep), and related indicators |

The outcome is **highly imbalanced** (positive class is rare). Training therefore accounts for class weights; accuracy alone is not a sufficient success criterion—**ROC-AUC** is the primary selection metric, with recall and F1 reported for minority-class behavior.

Label encodings used at inference time are stored in `label_mappings.json`.

---

## Methodology (Study Pipeline)

The end-to-end analysis lives in `main.ipynb` and follows a typical applied-ML research workflow:

1. **Data loading & cleaning** — ingest BRFSS CSV; quantify missingness; retain complete cases.
2. **Encoding** — label-encode categorical survey responses; preserve mappings for reproducibility.
3. **Exploratory analysis** — class balance, correlations, and association tests (χ² / ANOVA-style screens, mutual information) to characterize informative predictors.
4. **Train / test split** — stratified 80% / 20% holdout (`random_state=42`).
5. **Preprocessing** — standardize numeric features within a shared column transformer.
6. **Model zoo** — train and evaluate base classifiers, bagging, boosting, voting, stacking, and a small Keras MLP under the same protocol.
7. **Evaluation** — stratified cross-validated ROC-AUC on the training fold, plus holdout Test AUC, accuracy, F1, MSE, log-loss, and recall; confusion matrices and ROC / comparison plots written under `outputs/`.
8. **Model selection & export** — best model by **Test AUC** is refit and exported as `best_model.onnx` for deployment-style scoring.

Association analyses in the notebook highlight clinically plausible signals (e.g. **prior angina**, **age category**, **general health**, sleep, chest imaging history, diabetes, and stroke-related indicators) among the stronger correlates of heart-attack history.

---

## Models Evaluated

### Base learners
Logistic Regression · Random Forest · Decision Tree · Linear SVM · SGD SVM · Gaussian Naive Bayes · Keras multilayer perceptron (MLP)

### Ensemble / boosting families
Bagging (Decision Tree, Logistic Regression, Linear SVM) · AdaBoost · Gradient Boosting · XGBoost · CatBoost · soft Voting · Stacking

---

## Results

Primary ranking criterion: **Test ROC-AUC**. Selected excerpts from the completed notebook run:

| Model | Type | CV AUC (mean ± std) | Test AUC | Test Acc. | Test F1 | Test Recall |
|-------|------|---------------------|----------|-----------|---------|-------------|
| **Gradient Boosting** | Ensemble | **0.8911 ± 0.0029** | **0.8879** | **0.9491** | 0.3482 | 0.2490 |
| Voting Classifier | Ensemble | 0.8883 ± 0.0031 | 0.8873 | 0.9488 | 0.3209 | 0.2214 |
| AdaBoost | Ensemble | 0.8879 ± 0.0029 | 0.8850 | 0.9472 | 0.3587 | 0.2706 |
| Stacking Classifier | Ensemble | 0.8853 ± 0.0032 | 0.8839 | 0.9487 | 0.3580 | 0.2620 |
| Logistic Regression | Base | 0.8869 ± 0.0024 | 0.8823 | 0.8333 | 0.3325 | 0.7603 |
| Linear SVM | Base | 0.8869 ± 0.0023 | 0.8821 | 0.9349 | 0.4620 | 0.5121 |
| XGBoost | Ensemble | 0.8802 ± 0.0031 | 0.8820 | 0.9479 | 0.3371 | 0.2426 |
| CatBoost | Ensemble | 0.8849 ± 0.0032 | 0.8819 | 0.9480 | 0.3298 | 0.2341 |
| Keras MLP | Base | — | 0.8816 | 0.7960 | 0.2986 | 0.7953 |
| Random Forest | Base | 0.8787 ± 0.0029 | 0.8750 | 0.9482 | 0.2199 | 0.1336 |
| Naive Bayes | Base | 0.8577 ± 0.0024 | 0.8531 | 0.8397 | 0.3227 | 0.6993 |
| Decision Tree | Base | 0.6086 ± 0.0039 | 0.6060 | 0.9197 | 0.2567 | 0.2538 |

### Selected best model

**Gradient Boosting** (ensemble) achieved the highest holdout discrimination:

- **Test AUC:** 0.8879  
- **CV AUC:** 0.8911 ± 0.0029  
- **Test accuracy:** 0.9491  
- **Test F1:** 0.3482 · **Test recall:** 0.2490 · **Test log-loss:** 0.1449  

Tree/boosting ensembles reach high overall accuracy largely because of the majority class, while linear models and the MLP often show **higher recall** on the positive class at the cost of accuracy—an important clinical trade-off under imbalance.

---

## How This Repository Works and Shows Results

| Artifact | Role in the study |
|----------|-------------------|
| `main.ipynb` | Primary research notebook: cleaning, EDA, training, comparative tables, and figure generation |
| `outputs/` | Saved evaluation artifacts (per-model confusion/ROC-style plots; comparison charts such as AUC / MSE / recall bar plots and top-model ROC overlays when the notebook is run) |
| `best_model.onnx` | Serialized best pipeline (Gradient Boosting + preprocessing) chosen by Test AUC |
| `label_mappings.json` | Categorical → integer encodings aligned with training |
| `app.py` | Lightweight scoring service that loads the ONNX model and returns class prediction, disease vs. no-disease probabilities, and a coarse risk band (Low / Medium / High) |
| `test_api.py` | Example patient payload against the scoring API |

**Typical research use:** open and run `main.ipynb` (with the dataset in the project root) to reproduce tables and figures. **Typical demonstration of the fitted model:** start `app.py` and call `/predict` (or run `test_api.py`) to obtain probabilistic heart-attack risk estimates for encoded feature vectors.

---

## Quick Start (Reproduction)

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

1. Download [`heart_2022_with_nans.csv`](https://drive.google.com/file/d/10dVCHKwCqmpxuFcxjqA_qtITtRUIAp7M/view?usp=sharing) into the project root.  
2. Reproduce the study: `jupyter notebook main.ipynb`  
3. Serve the exported model: `python app.py` → then `python test_api.py`

---

## Repository Layout

```
├── main.ipynb              # Full experimental study
├── best_model.onnx         # Best model (Gradient Boosting pipeline)
├── label_mappings.json     # Feature / target encodings
├── app.py                  # Inference API over the ONNX model
├── test_api.py             # Sample API checks
├── requirements.txt
├── outputs/                # Figures & per-model evaluation exports
└── heart_2022_with_nans.csv   # Dataset (download separately; not in git)
```

---

## Disclaimer

This work is an **offline, retrospective predictive study** on self-reported survey data. It is **not** a clinical diagnostic device, and predictions should not be used for medical decision-making without appropriate clinical validation and oversight.
