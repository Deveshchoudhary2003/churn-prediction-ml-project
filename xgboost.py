from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    recall_score,
    classification_report,
    roc_curve
)
from xgboost import XGBClassifier
from dataclean import load_clean_data, split_data
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import numpy as np
import pickle


# =========================
# LOAD DATA
# =========================
df = load_clean_data(
    "C:/Users/Choud/OneDrive/Desktop/excel file/netflix_customer_churn.csv"
)

X_train, X_test, y_train, y_test = split_data(df)


# =========================
# FEATURE GROUPS
# =========================
num_cols = [
    'age',
    'watch_hours',
    'last_login_days',
    'monthly_fee',
    'avg_watch_time_per_day'
]

cat_cols = ['gender', 'subscription_type']


# =========================
# PREPROCESSING
# =========================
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


# =========================
# MODEL
# =========================
xgb = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)

pipeline = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('xgb', xgb)
    ]
)


# =========================
# HYPERPARAMETER TUNING
# =========================
param_grid = {
    'xgb__n_estimators': [50, 80, 100, 120, 150],
    'xgb__max_depth': [3, 5, 7],
    'xgb__learning_rate': [0.05, 0.075, 0.1],
    'xgb__subsample': [0.8, 1.0],
    'xgb__colsample_bytree': [0.8, 1.0]
}

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring='roc_auc',   # best metric for churn
    cv=5,
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_


# =========================
# CUSTOM THRESHOLD (RECALL FOCUSED)
# =========================
y_proba = best_model.predict_proba(X_test)[:, 1]

threshold = 0.4
y_pred = (y_proba >= threshold).astype(int)


# =========================
# EVALUATION
# =========================
print("ROC AUC:", roc_auc_score(y_test, y_proba))
print("Recall:", recall_score(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# =========================
# SAVE MODEL
# =========================
with open("xg_boost_churn_pipeline.pkl", "wb") as file:
    pickle.dump(best_model, file)
