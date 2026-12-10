import os
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

THRESHOLD = 0.3
DATA_PATH = os.getenv("DATA_PATH", "data/raw/Telco-Customer-Churn.csv")

BINARY_MAP = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
}

MULTI_CAT_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "DeviceProtection",
    "OnlineBackup",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

### it train model in memory and it happend only once 
def _train_in_memory(csv_path: str):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Check DATA_PATH or run from project root."
        )

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    churn_map = {"Yes": 1, "No": 0}
    df["Churn"] = (
        df["Churn"]
        .astype(str)
        .str.strip()
        .map(churn_map)
        .astype("Int64")
        .dropna()
        .astype("int64")
    )
    df = df.loc[df["Churn"].index]

    for col, mapping in BINARY_MAP.items():
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .map(mapping)
                .astype("Int64")
                .fillna(0)
                .astype("int64")
            )

    df = pd.get_dummies(df, columns=MULTI_CAT_COLS, drop_first=True)

    bool_cols = df.select_dtypes(include="bool").columns
    if len(bool_cols) > 0:
        df[bool_cols] = df[bool_cols].astype(int)

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)


### now we do train test split

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = LGBMClassifier(
        n_estimators=161,
        learning_rate=0.010842934660885166,
        num_leaves=28,
        max_depth=3,
        min_child_samples=35,
        subsample=0.912750903213004,
        colsample_bytree=0.7286670403337896,
        subsample_freq=1,
        scale_pos_weight=pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    return model, list(X_train.columns)

### here we call train in memory and saved trained model in _model and training column list in _FEATURE_COLS
_MODEL, _FEATURE_COLS = _train_in_memory(DATA_PATH)


# whenever user predict converts that 1 customer into a 1-row DataFrame and calls
#  _serve_transform(df, _FEATURE_COLS) to encode it and align its columns to _FEATURE_COLS (filling missing dummy columns with 0)
def _serve_transform(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    for col, mapping in BINARY_MAP.items():
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .map(mapping)
                .astype("Int64")
                .fillna(0)
                .astype(int)
            )

    cat_cols = [c for c in MULTI_CAT_COLS if c in df.columns]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    bool_cols = df.select_dtypes(include="bool").columns
    if len(bool_cols) > 0:
        df[bool_cols] = df[bool_cols].astype(int)

    df = df.reindex(columns=feature_cols, fill_value=0)
    return df


def predict(input_dict: dict) -> str:
    df = pd.DataFrame([input_dict])
    df_enc = _serve_transform(df, _FEATURE_COLS)
    proba = float(_MODEL.predict_proba(df_enc)[:, 1][0])
    return "Likely to churn" if proba >= THRESHOLD else "Not likely to churn"