# 2026CT05203-ML-Assignment2
2026CT05203-Assignment 2
# Adult Census Income Classification — M.Tech (AIML/DSE) ML Assignment

## a. Problem Statement
The objective of this project is to build, evaluate, and compare five supervised machine learning classification models to predict whether an individual's annual income exceeds **$50,000 (`>50K`)** or is less than or equal to **$50,000 (`<=50K`)** based on demographic and employment attributes. Solving this binary classification problem demonstrates end-to-end data preprocessing on real-world noisy tabular data with missing values and class imbalance, alongside comparative evaluation across threshold-dependent and rank-based metrics.

## b. Dataset Description
* **Dataset Name & Source:** Adult Census Income Dataset — [UCI Machine Learning Repository](https://uci.edu)
* **Why Selected:** Meets all structural criteria with 14 diverse demographic/financial predictor features, over 32,000 instances, genuine missing values (`?` markers in `workclass`, `occupation`, and `native_country`), and a realistic ~3:1 class imbalance.
* **Problem Type:** Binary Classification (`0`: Income `<=50K`, `1`: Income `>50K`)
* **Instances & Features:** 32,561 raw instances (32,537 after removing 24 duplicate rows) and **14 predictor features** (6 numerical, 8 categorical).
* **Target Variable:** `income` (mapped to `0` for `<=50K` and `1` for `>50K`).
* **Feature Types:**
  * *Numerical (6):* `age`, `fnlwgt`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`
  * *Categorical (8):* `workclass`, `education`, `marital_status`, `occupation`, `relationship`, `race`, `sex`, `native_country`
* **Class Distribution & Imbalance:** Moderate class imbalance of roughly **75.9% `<=50K` (24,698 instances)** vs. **24.1% `>50K` (7,839 instances)**. Because accuracy alone can be misleading under imbalance, **MCC**, **F1-Score**, and **ROC-AUC** are prioritized during evaluation.
* **Data Preprocessing Pipeline:**
  1. Converted `?` markers to `NaN` and dropped 24 exact duplicate rows.
  2. Performed an **80:20 stratified train-test split** (`random_state=42`) to preserve exact class proportions across splits.
  3. Fitted all transformations **strictly on training data (`X_train`)** to prevent data leakage:
     * *Numerical features:* Median imputation (`SimpleImputer`) + Z-score standardization (`StandardScaler`).
     * *Categorical features:* Most-frequent imputation (`SimpleImputer`) + `OneHotEncoder(handle_unknown="ignore")`.

## c. GitHub Repository Link
https://github.com/lokeshchandnabits/2026CT05203-ML-Assignment2

## d. Models Used & Evaluation Metrics

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8569 | 0.9099 | 0.7437 | 0.6199 | 0.6762 | 0.5893 |
| Decision Tree | 0.8602 | 0.8978 | 0.8052 | 0.5536 | 0.6561 | 0.5879 |
| kNN | 0.8397 | 0.8793 | 0.6847 | 0.6205 | 0.6511 | 0.5485 |
| Naive Bayes | 0.5361 | 0.7492 | 0.3369 | 0.9560 | 0.4983 | 0.3300 |
| Random Forest (Ensemble) | 0.8637 | 0.9162 | 0.8087 | 0.5689 | 0.6679 | 0.5998 |

### Metrics Visualization
![Classification Models Comparison Across 6 Evaluation Metrics](metrics_comparison.png)

### Model Performance Observations

| ML Model Name | Observation about model performance |
| :--- | :--- |
| Logistic Regression | Delivers a very strong linear baseline with the **highest F1-Score (0.6762)** and second-highest AUC (0.9099) and MCC (0.5893). One-hot encoding and feature scaling allow it to maintain the best balance between Precision (0.7437) and Recall (0.6199) on this dataset. |
| Decision Tree | Achieves high Accuracy (0.8602) and strong Precision (0.8052) by capturing non-linear rule splits (such as capital gains and marital status), though bounding `max_depth=6` to prevent overfitting yields more conservative Recall (0.5536). |
| kNN | Performs competitively (Accuracy 0.8397, Recall 0.6205), benefiting from `StandardScaler`, but suffers slightly in Precision (0.6847) and MCC (0.5485) due to the high dimensionality (~105 columns) created after one-hot encoding categorical features. |
| Naive Bayes | Exhibits extreme Recall (0.9560) at the expense of very low Precision (0.3369) and Accuracy (0.5361). GaussianNB's assumption of normally distributed, independent features is violated by binary one-hot encoded indicators and skewed `capital_gain` values, causing it to over-predict the positive (`>50K`) class. |
| Random Forest (Ensemble) | Achieves the **highest overall Accuracy (0.8637), ROC-AUC (0.9162), Precision (0.8087), and MCC (0.5998)**. Aggregating 150 decision trees reduces variance compared to the single Decision Tree while improving class separation and ranking stability. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** is the overall winner because it leads in **MCC (0.5998)**—the most reliable metric for imbalanced binary classification—as well as **ROC-AUC (0.9162)**, **Accuracy (0.8637)**, and **Precision (0.8087)**, while Logistic Regression is a close runner-up if maximizing F1-Score/Recall is prioritized. |

## Execution Instructions - How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure `adult.data` is in the working directory and run all cells in `model/2026CT05203_ML-Assignment2.ipynb`.
