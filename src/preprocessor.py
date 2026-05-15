import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .data_loader import FEATURE_COLS


class Preprocessor:
    def __init__(self, window: int = 30, val_ratio: float = 0.2, seed: int = 42, max_rul: int = 125):
        self.window = window
        self.val_ratio = val_ratio
        self.seed = seed
        self.max_rul = max_rul
        self.scaler = MinMaxScaler()

    def fit_transform(self, df: pd.DataFrame):
        """엔진 ID 단위로 train/val 분할 후 윈도우 생성"""
        units = df["unit_id"].unique()
        rng = np.random.default_rng(self.seed)
        rng.shuffle(units)
        n_val = max(1, int(len(units) * self.val_ratio))
        val_units  = set(units[:n_val])
        train_units = set(units[n_val:])

        df_train = df[df["unit_id"].isin(train_units)]
        df_val   = df[df["unit_id"].isin(val_units)]

        # scaler는 train 데이터로만 fit
        df_train = df_train.copy()
        df_val   = df_val.copy()
        df_train[FEATURE_COLS] = self.scaler.fit_transform(df_train[FEATURE_COLS])
        df_val[FEATURE_COLS]   = self.scaler.transform(df_val[FEATURE_COLS])

        X_train, y_train = self._make_windows(df_train)
        X_val,   y_val   = self._make_windows(df_val)
        # RUL을 [0, 1]로 정규화
        y_train = y_train / self.max_rul
        y_val   = y_val   / self.max_rul
        return X_train, y_train, X_val, y_val

    def transform(self, df: pd.DataFrame):
        df = df.copy()
        df[FEATURE_COLS] = self.scaler.transform(df[FEATURE_COLS])
        return self._make_windows(df)

    def _make_windows(self, df: pd.DataFrame):
        X, y = [], []
        for _, group in df.groupby("unit_id"):
            feats  = group[FEATURE_COLS].values
            labels = group["rul"].values
            for i in range(len(feats) - self.window + 1):
                X.append(feats[i : i + self.window])
                y.append(labels[i + self.window - 1])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
