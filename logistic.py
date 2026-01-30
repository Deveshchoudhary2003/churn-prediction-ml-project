
import pandas as pd
import numpy as np
import pickle
from dataclean import load_clean_data,split_data
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, classification_report


df = load_clean_data(
    "C:/Users/Choud/OneDrive/Desktop/excel file/netflix_customer_churn.csv"
)


X_train, X_test, y_train, y_test = split_data(df)

num_cols = [
    'age',
    'watch_hours',
    'last_login_days',
    'monthly_fee',
    'avg_watch_time_per_day'
]

cat_cols = ['gender', 'subscription_type']

log_transformer = FunctionTransformer(np.log1p)

cat_transformer = OneHotEncoder(
    drop='first',
    handle_unknown='ignore',
    sparse_output=False
)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', log_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ]
)

log_reg = LogisticRegression(
    max_iter=1000,    # important to avoid convergence warning
    solver='lbfgs',
     random_state=42
)

pipeline_lr = make_pipeline(preprocessor,log_reg)

pipeline_lr.fit(X_train, y_train)

y_pred = pipeline_lr.predict(X_test)
y_prob = pipeline_lr.predict_proba(X_test)[:, 1]

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC Score:")
print(roc_auc_score(y_test, y_prob))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))




with open("logistic_churn_pipeline.pkl", "wb") as file:
    pickle.dump(pipeline_lr, file)


