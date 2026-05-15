import pandas as pd
import numpy as np
from pathlib import Path

COLUMNS = [
    "unit_id", "cycle",
    "op1", "op2", "op3",
    "s1",  "s2",  "s3",  "s4",  "s5",  "s6",  "s7",
    "s8",  "s9",  "s10", "s11", "s12", "s13", "s14",
    "s15", "s16", "s17", "s18", "s19", "s20", "s21",
]

# 분산이 0인 센서 (정보 없음) — FD001 기준
DROP_SENSORS = ["s1", "s5", "s10", "s16", "s18", "s19"]

FEATURE_COLS = [
    c for c in COLUMNS
    if c not in ("unit_id", "cycle") + tuple(DROP_SENSORS)
]


def load_raw(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    return df


def add_rul(df, max_rul=125):
    max_cycle = df.groupby("unit_id")["cycle"].max().rename("max_cycle")
    df = df.join(max_cycle, on="unit_id")
    df["rul"] = (df["max_cycle"] - df["cycle"]).clip(upper=max_rul)
    df.drop(columns=["max_cycle"], inplace=True)
    return df


def load(path, max_rul=125):
    df = load_raw(path)
    df = add_rul(df, max_rul)
    return df
