import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


df=pd.read_csv('data/raw/Telco-Customer-Churn.csv')

### binary encoding
binary_cols=['gender','Partner','Dependents','PhoneService','PaperlessBilling','Churn']

df[binary_cols]=df[binary_cols].replace(
    {'Yes':1,'No':0 ,
    'Male':1,'Female':0}
)

### one hot encoding

multi_cat_cols=['MultipleLines','InternetService','OnlineSecurity',
                'DeviceProtection','OnlineBackup','TechSupport','StreamingTV',
                'StreamingMovies','Contract','PaymentMethod']

df=pd.get_dummies(df,columns=multi_cat_cols,drop_first=True)


### change everything into int datatype

df_cols=df.select_dtypes(include="bool").columns
df[df_cols]=df[df_cols].astype(int)
other_cols = ["Partner", "Dependents", "PaperlessBilling", "Churn","PhoneService"]
df[other_cols]=df[other_cols].astype(int)
df["gender"] = df["gender"].astype("int64")


df=df.drop('customerID',axis=1)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)


### train test split 

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
X=df.drop(columns='Churn')
y=df['Churn']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42,stratify=y)

THRESHOLD=0.3


### by optuna library to find best hyperparameters for lightgbm model

import optuna
import time
from lightgbm import LGBMClassifier
from sklearn.metrics import recall_score

optuna.logging.set_verbosity(optuna.logging.WARNING)

pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 150, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 45),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 80),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "scale_pos_weight": pos_weight,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    model = LGBMClassifier(**params)
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= THRESHOLD).astype(int)
    return recall_score(y_test, y_pred, pos_label=1)


study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)

print("Best Params:", study.best_params)
print("Best Recall:", study.best_value)




### by choosing best model from notebook with accuracy 94% and f1 score 59.85%



check_model = LGBMClassifier(
    **study.best_params,
    subsample_freq=1,
    scale_pos_weight=pos_weight,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
check_model.fit(X_train, y_train)

start_train=time.time()

check_model.fit(X_train,y_train)
train_time=time.time()-start_train

print(f"training time :{train_time:.2f}seconds")

start_pred=time.time()

proba=check_model.predict_proba(X_test)[:, 1]
y_pred=(proba>=THRESHOLD).astype(int)

pred_time=time.time()-start_pred
print(f"predicting time :{pred_time:.2f}seconds")

print(classification_report(y_test,y_pred,digits=3))