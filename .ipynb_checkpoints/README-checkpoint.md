# NovaGen Lab Classification Project

An end-to-end machine learning pipeline built to find the most robust and high-recall model for NovaGen Lab's dataset. This project evaluates multiple classification algorithms, addressing real-world optimization challenges, debugging standard metric logging errors, and ultimately utilizing advanced ensemble methods to achieve top-tier performance.

---

## 📌 Project Overview
In critical medical or scientific domains like NovaGen Lab, missing a positive case (**False Negative**) can be incredibly costly or dangerous. Therefore, the primary goal of this project was to optimize for **Recall** while maintaining excellent overall accuracy.

The workflow spans from standard linear baselines to advanced distance-based, probabilistic, and complex ensemble tree architectures (Voting and Stacking Classifiers).

---

## 📊 Model Performance Summary

After rigorous testing, evaluation, and clearing up standard notebook execution bugs, here are the official final results from the test dataset:

| Model | Recall | Accuracy |
| :--- | :---: | :---: |
| **Gradient Boosting** 🏆 | **95.0%** | **94.9%** |
| Random Forest | 94.8% | 92.9% |
| Support Vector Machine (SVM) | 94.3% | 93.4% |
| Stacking Classifier | 93.9% | 93.8% |
| Voting Classifier | 92.8% | 91.8% |
| Decision Tree | 91.5% | 91.4% |
| K-Nearest Neighbors (KNN) | 88.7% | 88.5% |
| Logistic Regression (Baseline) | 83.9% | 82.3% |
| Naive Bayes | 81.0% | 82.1% |

---

## ⚡ Key Takeaways & Project Evolution

* **The Baseline:** Started with a simple `Logistic Regression` model (`C=12`) which generalized well (~82.3% accuracy) without overfitting, establishing a stable foundation.
* **The Ensemble Breakthrough:** Moving to non-linear tree-based models and ensembles dramatically boosted performance. 
* **The Champion:** **Gradient Boosting** emerged as the clear winner for NovaGen Lab, striking the absolute best balance for the domain with **95.0% Recall** and **94.9% Accuracy**.
* **Engineering Notes:** Implementing the `StackingClassifier` and `VotingClassifier` required ensuring `probability=True` on the SVM base estimator to facilitate soft-voting probability calculations. 

---

## 🏅 Best Model Selection Criteria

- **Strict Recall Optimization:**  
  → Gradient Boosting (95.0% Recall, 94.9% Accuracy)

- **Balanced Ensemble Performance:**  
  → Stacking Classifier (93.9% Recall, 93.8% Accuracy)

This ensures clarity for readers on why Gradient Boosting is the champion, while Stacking remains a strong alternative for balanced performance.

---

## 🛠️ Tech Stack & Dependencies
* **Language:** Python 3
* **Environment:** Jupyter Notebook / JupyterLab
* **Libraries:** `scikit-learn`, `pandas`, `numpy`

---
## 🚀 How to Run the Project
1. Clone this repository:
   ```bash
   git clone https://github.com/AICatalyst890/Novagen-Lab-Project.git
   ```