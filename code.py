import pandas as pd
import pickle
df=pd.read_csv("C:\\Users\\Choud\\OneDrive\\Desktop\\excel file\\netflix_customer_churn.csv")
#eda

df.head()
df.info()
df.describe()
df.isnull().sum()
df.duplicated().sum()
df.shape


num_cols = df.select_dtypes(include=['int64', 'float64']).columns #select numeric col
num_cols

#box plot for outliers
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df1 = df[(df[col] > lower) & (df[col] < upper)]  #df1 remove outliers

df.shape
df1.shape
df1.info()
df1=df1.drop(['customer_id','region','device','payment_method','number_of_profiles','favorite_genre'],axis=1)
df1.shape

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in df1.select_dtypes(include=['object']).columns:
    df1[col] = le.fit_transform(df1[col])

df1.info()

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

X = df1.drop("churned", axis=1)
y = df1["churned"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

#Save the Trained Model
pickle.dump(model, open("model.pkl", "wb"))
print("Model saved as model.pkl")

# -----------------------------
# 6. Load the Saved Model
# -----------------------------
loaded_model = pickle.load(open("model.pkl", "rb"))
print("Model loaded successfully!")

# -----------------------------
# 7. Predict With Loaded Model
# -----------------------------
# for threshold not equal to 0.5
y_proba = loaded_model.predict_proba(X_test)[:, 1]
threshold = 0.3
y_pred = (y_proba >= threshold).astype(int)

# -----------------------------
# 8. Print Metrics
# -----------------------------
from sklearn.metrics import accuracy_score, recall_score, precision_score
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))



# for threshold  equal to 0.5
#y_pred = model.predict(X_test)


                 #0.5        !0.5
#accuracy      90.46        90.7   
#precision      88.2        87.07
#recall         95.80       98.2



new_data = pd.DataFrame({
    "age":[51],
    "gender":[2],
    "subscription_type":[2],
    "watch_hours":[0],
    "last_login_days":[30],
    "monthly_fee":[299],
    "avg_watch_time_per_day":[0],
})

result = loaded_model.predict(new_data)
print(result)





