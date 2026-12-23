"""Train and evaluate using only the bundled CSV."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

TARGET = 'Output'
EXCLUDE = ['Unnamed: 12', 'Feedback']


def split_data():
    data = pd.read_csv(Path(__file__).with_name('onlinefoods.csv'))
    data["Pin code"] = data["Pin code"].astype(str)
    data = data.drop(columns=EXCLUDE).drop_duplicates()
    y = data.pop(TARGET)
    x = data
    # Never split repeated predictor profiles between train and test.
    groups = pd.util.hash_pandas_object(x, index=False)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(x, y, groups))
    return x.iloc[train], x.iloc[test], y.iloc[train], y.iloc[test]


def build(estimator=None):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocess = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include="number")),
        ("categories", categorical, make_column_selector(dtype_exclude="number")),
    ])
    if estimator is None:
        estimator = RandomForestClassifier(n_estimators=150, random_state=42)
    return make_pipeline(preprocess, estimator)


def evaluate():
    x_train, x_test, y_train, y_test = split_data()
    model = build().fit(x_train, y_train)
    print("Training rows", len(x_train), "test rows", len(x_test))
    print("Majority baseline", (y_test == y_train.mode().iloc[0]).mean())
    print(classification_report(y_test, model.predict(x_test), zero_division=0))
    return model


if __name__ == "__main__":
    evaluate()
