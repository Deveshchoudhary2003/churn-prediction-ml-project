Customer Churn Prediction
Overview

This project predicts whether a customer will churn (leave) or stay using machine learning.
The goal is to help businesses identify high-risk customers and take retention actions.

Problem Statement

Build a classification model to predict customer churn based on demographic and usage data.

Dataset

The dataset includes:

Age

Gender

Subscription type

Watch hours

Last login days

Monthly fee

Average watch time per day

Target: churned (1 = churn, 0 = not churn)

Approach

Performed data cleaning and exploratory data analysis

Treated outliers using IQR method

Applied feature encoding and log transformation

Trained and compared:

Logistic Regression

XGBoost Classifier

Tuned hyperparameters using GridSearchCV

Optimized decision threshold using ROC curve

Evaluation

Models were evaluated using:

Confusion Matrix

ROC-AUC score

Accuracy and Recall

XGBoost achieved better performance than Logistic Regression.