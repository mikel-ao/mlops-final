"""El modelo: Pipeline(DictVectorizer, LinearRegression), como en la Tarea 4."""
import numpy as np
import pandas as pd

from mlops import config as C


def build_pipeline():
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    return Pipeline([("dv", DictVectorizer()), ("lr", LinearRegression())])


def to_dicts(df: pd.DataFrame):
    return df[C.CATEGORICAL].astype(str).to_dict(orient="records")


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def train(df_train: pd.DataFrame, df_val: pd.DataFrame):
    pipe = build_pipeline()
    pipe.fit(to_dicts(df_train), df_train["duration"].values)
    score = rmse(df_val["duration"].values, pipe.predict(to_dicts(df_val)))
    return pipe, score
