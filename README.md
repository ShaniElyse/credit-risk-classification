# Credit Risk Classification

A supervised machine learning model that predicts whether a loan is **healthy (0)** or **high-risk (1)**, based on historical lending data.

## Overview
- **Data:** `lending_data.csv`, with loan size, interest rate, borrower income, debt-to-income ratio, number of accounts, derogatory marks, total debt, and loan status
- **Challenge:** the classes are highly **imbalanced**, with far more healthy loans than high-risk loans. A model can look accurate while still missing the risky loans.

## Process
1. Separated the labels (`loan_status`) from the features and checked class balance with `value_counts()`
2. Split the data into training and test sets with `train_test_split`
3. Trained a **Logistic Regression** model on the original data
4. Resampled the training data to balance the classes and retrained the model
5. Evaluated both models with **balanced accuracy**, a **confusion matrix**, and a **classification report** (precision, recall, F1)

## Results
- Using balanced accuracy instead of plain accuracy gives a fairer score when the classes are imbalanced
- With resampled data, the model reached a **balanced accuracy of 0.99**, with precision and recall of 0.99 for both healthy and high-risk loans

## Tech
Python · pandas · NumPy · scikit-learn · Jupyter
