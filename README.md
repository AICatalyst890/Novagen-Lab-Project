# NovaGen Lab Classification Project

An end-to-end predictive framework designed for high-recall binary classification on medical and scientific screening data. This repository documents a comprehensive machine learning pipeline that scales from classical statistical baselines to advanced distance-based models, decision forests, and complex ensemble architectures (Voting and Stacking Classifiers).

---

## 📌 Project Overview

The **NovaGen Lab Classification Project** focuses on identifying anomalies within a specialized corporate dataset (`novagen_dataset.csv`). Evaluating multiple algorithms side-by-side using a fixed testing split of 1,910 samples (900 healthy, 1,010 unhealthy), this project serves as a showcase for model evaluation, rigorous metrics handling, and ensemble engineering optimized for critical real-world diagnostic applications.

---

## 🔬 Domain Justification: Why Recall Dominates

In medical and scientific screening contexts, standard accuracy is rarely a sufficient benchmark. For NovaGen Lab, our metric selection is guided by a clear assessment of error costs:

* **The Danger of False Negatives (High Recall Priority):** Predicting a patient is healthy when they are actually unhealthy is a critical failure. Missing a true positive case delays mandatory treatment or behavioral intervention, leading to dangerous clinical outcomes.
* **The Cost of False Positives:** Predicting a patient is unhealthy when they are actually healthy only triggers a harmless follow-up screening or routine verification test.

Because missing a positive case carries a significantly higher risk and operational liability, our primary objective is to maximize **Recall** ($\frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$) to catch every possible true positive instance.

---

## ⚙️ Technical Highlights

* **Strategic Scaling Framework:** Standardized features consistently across algorithms to ensure distance-sensitive models (KNN, SVM) perform reliably beside tree-based structures.
* **Advanced Ensembling Foundations:** Engineered a **Soft Voting Classifier** and a **Stacking Classifier** incorporating diverse base estimators (Logistic Regression, KNN, Support Vector Classifier, and Random Forest).
* **Probability Mapping:** Explicitly configured the Support Vector Machine with `probability=True`. This enables crucial soft-voting probability calibrations and allowed the Stacking Classifier's final meta-estimator (`LogisticRegression`) to process continuous probability fields instead of rigid discrete labels.

---

## 📊 Model Performance Benchmark

The following model variants are evaluated on the 1,910-sample test set, sorted hierarchically by their strict optimization metric (**Recall**):

| Model Hierarchy | Test Recall | Test Accuracy |
| --- | --- | --- |
| **Gradient Boosting 🏆** | **95.0%** | **94.9%** |
| **Random Forest** | 94.8% | 92.9% |
| **Support Vector Machine (SVM)** | 94.3% | 93.4% |
| **Stacking Classifier** | 93.9% | 93.8% |
| **Voting Classifier (Soft Ensemble)** | 92.8% | 91.8% |
| **Decision Tree** | 92.17% | 91.7% |
| **K-Nearest Neighbors (KNN)** | 88.7% | 88.5% |
| **Logistic Regression (Baseline)** | 83.9% | 82.3% |
| **Gaussian Naive Bayes** | 81.0% | 82.1% |

### 🎯 Best Classifier Selection

* **Strict Recall Champion:** If maximizing the detection of unhealthy instances is the sole objective, **Gradient Boosting** is the top-tier deployment model at **95.0% Recall** (and a matching **94.9% Accuracy**).
* **Balanced Alternative:** For the most robust, variance-resistant ensemble configuration across both metrics, the **Stacking Classifier** offers an exceptional blend, delivering **93.9% Recall** and **93.8% Accuracy**.

---

## 🚀 Quick Installation & Setup

1. **Clone this repository:**
```bash
git clone https://github.com/AICatalyst890/Novagen-Lab-Project.git
cd Novagen-Lab-Project

```

2. **Install core dependencies:**
```bash
pip install -r requirements.txt

```

3. **Launch the workspace:**
```bash
jupyter lab novagen_lab.ipynb

```

---

## 📂 Repository Structure

* `novagen_lab.ipynb` — Main Jupyter Notebook featuring data analysis, hyperparameter tuning, metric logging fixes, and final ensemble evaluations.
* `novagen_dataset.csv` — Anonymized laboratory dataset containing 1,910 test target tracking profiles.
* `requirements.txt` — Package management file listing matching dependencies (`scikit-learn`, `pandas`, `numpy`).
* `README.md` — Project summary, domain explanations, and performance benchmarking records.