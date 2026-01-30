import pickle 
import pandas as pd

with open("xg_boost_churn_pipeline.pkl", "rb") as f:
    model = pickle.load(f)


new_customer = pd.DataFrame([{
    'age': 26,
    'watch_hours': 200,
    'last_login_days': 5,
    'monthly_fee': 499,
    'avg_watch_time_per_day': 2.5,
    'gender': 'Male',
    'subscription_type': 'Premium'
}])
prediction = model.predict(new_customer)
print(prediction)