"""Entrenamiento: limpieza del mes -> train / val -> modelo -> candidato en MLflow."""
import pandas as pd

from mlops import config as C
from mlops import registry
from mlops.data import clean, incoming_path, month_key, split_train_val
from mlops.model import train


def clean_month(year: int, month: int) -> dict:
    key = month_key(year, month)
    df = clean(pd.read_parquet(incoming_path(year, month)), year, month)
    tr, va = split_train_val(df)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    paths = {"train": str(C.PROCESSED_DIR / f"train_{key}.parquet"),
             "val": str(C.PROCESSED_DIR / f"val_{key}.parquet")}
    tr.to_parquet(paths["train"])
    va.to_parquet(paths["val"])
    print(f"{key}: {len(df):,} filas limpias -> train {len(tr):,} / val {len(va):,}")
    return paths


def train_and_register(year: int, month: int, paths: dict) -> str:
    tr, va = pd.read_parquet(paths["train"]), pd.read_parquet(paths["val"])
    pipe, score = train(tr, va)
    print(f"intercept_: {pipe.named_steps['lr'].intercept_:.2f} | RMSE validación: {score:.4f}")
    version = registry.register_candidate(pipe, score, month_key(year, month),
                                          paths["train"], paths["val"], len(tr))
    print(f"registrado {C.MODEL_NAME} v{version} como candidato")
    return version
