import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import OneHotEncoder,LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,roc_auc_score,accuracy_score,recall_score,classification_report,roc_curve
from xgboost import XGBClassifier

df=pd.read_csv("C:\\Users\\Choud\\OneDrive\\Desktop\\excel file\\netflix_customer_churn.csv")

#eda
df['gender'].nunique()
df['subscription_type'].nunique()
df.columns
df.shape
df.head()
df.info()
df.describedf_ohe
df.isnull().sum()
df.duplicated().sum()



num_cols = df.select_dtypes(include=['int64', 'float64']).columns #select numeric col

#box plot for outliers
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df[col] = df[col].clip(lower=lower, upper=upper)
  




for i in num_cols:
    sns.boxplot(x=df[i])   # box plot
    plt.show()



df.drop(['customer_id','region','device','payment_method','number_of_profiles','favorite_genre'],axis=1,inplace=True) #drop faltu col



#split data

X = df.drop('churned', axis=1)   # features
y = df['churned']               # target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y   # recommended for classification
)

#make data copy for ohe (logistic regression)
df_ohe_xtrain=X_train.copy()
df_ohe_ytrain=y_train.copy()
df_ohe_xtest=X_test.copy()
df_ohe_ytest=y_test.copy()

#make data copy for label enconding (tree based model)
df_label_xtrain=X_train.copy()
df_label_ytrain=y_train.copy()
df_label_xtest=X_test.copy()
df_label_ytest=y_test.copy()



#do one hot encoding

ohe = OneHotEncoder(
    drop='first',
    sparse_output=False,
    handle_unknown='ignore'
)

#training data

encoded_train = ohe.fit_transform(
    df_ohe_xtrain[['gender', 'subscription_type']]
)

encoded_train_df = pd.DataFrame(
    encoded_train,
    columns=ohe.get_feature_names_out(['gender', 'subscription_type']),
    index=df_ohe_xtrain.index
)

df_ohe_xtrain = pd.concat(
    [df_ohe_xtrain.drop(['gender', 'subscription_type'], axis=1),
     encoded_train_df],
    axis=1
)

#test data

encoded_test = ohe.transform(
    df_ohe_xtest[['gender', 'subscription_type']]
)

encoded_test_df = pd.DataFrame(
    encoded_test,
    columns=ohe.get_feature_names_out(['gender', 'subscription_type']),
    index=df_ohe_xtest.index
)

df_ohe_xtest = pd.concat(
    [df_ohe_xtest.drop(['gender', 'subscription_type'], axis=1),
     encoded_test_df],
    axis=1
)


#fetch only numeric col for log trans

log_cols_1 = [
    'age',
    'watch_hours',
    'last_login_days',
    'monthly_fee',
    'avg_watch_time_per_day'
]


for col in log_cols_1:
    df_ohe_xtrain[col] = np.log1p(df_ohe_xtrain[col])
    df_ohe_xtest[col]  = np.log1p(df_ohe_xtest[col])


#apply logistic regression

log_reg = LogisticRegression(
    max_iter=1000,    # important to avoid convergence warning
    solver='lbfgs'
)

log_reg.fit(df_ohe_xtrain, df_ohe_ytrain)
y_pred_1 = log_reg.predict(df_ohe_xtest)
y_pred_prob_1 = log_reg.predict_proba(df_ohe_xtest)[:, 1]

#confusion matrix
cm_1 = confusion_matrix(df_ohe_ytest, y_pred_1)
print(cm_1)

# roc_auc score
roc_auc_1 = roc_auc_score(df_ohe_ytest, y_pred_prob_1)
print("ROC-AUC:", roc_auc_1)

#classification_report
print(classification_report(df_ohe_ytest, y_pred_1))




#xg boost 

#do label encoding

le = LabelEncoder()

cat_cols = df_label_xtrain.select_dtypes(include=['object']).columns

for col in cat_cols:
    df_label_xtrain[col] = le.fit_transform(df_label_xtrain[col])  # fit + transform
    df_label_xtest[col]  = le.transform(df_label_xtest[col])       # only transform

#fetch numeric col

log_cols_2 = [
    'age',
    'watch_hours',
    'last_login_days',
    'monthly_fee',
    'avg_watch_time_per_day'
]

#log transform

for col in log_cols_2:
    df_label_xtrain[col] = np.log1p(df_label_xtrain[col])
    df_label_xtest[col]  = np.log1p(df_label_xtest[col])

#import xgboost & grid search cv

xgb = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)

param_grid = {
    'n_estimators': [50,80,100,120,150],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.05,0.75, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

grid = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring='roc_auc',   # BEST for churn
    cv=5,
    n_jobs=-1,
    verbose=1
)

grid.fit(df_label_xtrain, df_label_ytrain)

print("Best parameters:", grid.best_params_)
print("Best ROC-AUC:", grid.best_score_)

best_xgb = grid.best_estimator_  #give best model 

y_prob_2 = best_xgb.predict_proba(df_label_xtest)[:, 1]


#find roc 

fpr, tpr, thresholds = roc_curve(df_label_ytest, y_prob_2)

j_scores = tpr - fpr
best_idx = np.argmax(j_scores)

best_threshold = thresholds[best_idx]
print("Best Threshold (ROC):", best_threshold)

##
y_pred_2 = (y_prob_2 >= best_threshold).astype(int)

'''
y_prob = best_xgb.predict_proba(X_test)[:, 1]
y_prob = [0.12, 0.65, 0.40, 0.82]
thresh hold=0.6
[0.12 >= 0.6, 0.65 >= 0.6, 0.40 >= 0.6, 0.82 >= 0.6]
→ [False, True, False, True]

.astype(int)

Converts:

False → 0
True → 1
y_pred_best = [0, 1, 0, 1]


'''

#confusion matrix
cm_2 = confusion_matrix(df_label_ytest, y_pred_2)
print(cm_2)

# roc_auc score
roc_auc_2 = roc_auc_score(df_label_ytest, y_prob_2)
print("ROC-AUC:", roc_auc_2)

#classification_report
print(classification_report(df_label_ytest, y_pred_2))
