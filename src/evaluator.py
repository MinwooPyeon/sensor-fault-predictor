import numpy as np
import matplotlib
matplotlib.use("Agg")  # 화면 없이 파일로만 저장
import matplotlib.pyplot as plt


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA CMAPSS 공식 평가 지표 — 늦은 예측에 더 큰 패널티"""
    d = y_pred - y_true
    score = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(score.sum())


def plot_loss(history, save_path=None):
    plt.figure(figsize=(8, 4))
    plt.plot(history["train"], label="Train Loss")
    plt.plot(history["val"],   label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training History")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_predictions(y_true, y_pred, n=300, save_path=None):
    idx = np.arange(min(n, len(y_true)))
    plt.figure(figsize=(12, 4))
    plt.plot(idx, y_true[:n], label="Actual RUL",    alpha=0.8)
    plt.plot(idx, y_pred[:n], label="Predicted RUL", alpha=0.8)
    plt.xlabel("Sample")
    plt.ylabel("RUL (cycles)")
    plt.title("RUL Prediction vs Actual")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()
