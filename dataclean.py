import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import OneHotEncoder,LabelEncoder
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def load_clean_data(path):
    df=pd.read_csv(path)

    '''df['gender'].nunique()
    df['subscription_type'].nunique()
    len(df.columns)
    df.shape
    df.head()
    df.info()
    df.describedf_ohe
    df.isnull().sum()
    df.duplicated().sum()'''



    num_cols = df.select_dtypes(include=['int64', 'float64']).columns #select numeric col

    #box plot for outliers
    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        df[col] = df[col].clip(lower=lower, upper=upper)
  

    df.drop(['customer_id','region','device','payment_method','number_of_profiles','favorite_genre'],axis=1,inplace=True) #drop faltu col
    df.drop_duplicates(inplace=True)

    return df


#split data
def split_data(df):

    X = df.drop('churned', axis=1)   # features
    y = df['churned']               # target

    return  train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y   # recommended for classification
    )

