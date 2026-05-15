"""
저장된 모델로 평가 및 그래프 생성
사용법: python scripts/evaluate.py --dataset FD001 --window 30
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import FEATURE_COLS, load
from src.evaluator import nasa_score, plot_loss, plot_predictions, rmse
from src.model import LSTMPredictor
from src.preprocessor import Preprocessor
from sklearn.model_selection import train_test_split


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="FD001")
    p.add_argument("--window",  type=int, default=30)
    p.add_argument("--max_rul", type=int, default=125)
    p.add_argument("--hidden",  type=int, default=64)
    p.add_argument("--layers",  type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    data_path   = Path(__file__).parent.parent / "data" / f"train_{args.dataset}.txt"
    results_dir = Path(__file__).parent.parent / "results"
    model_path  = results_dir / f"model_{args.dataset}.pt"

    df = load(data_path, max_rul=args.max_rul)
    prep = Preprocessor(window=args.window)
    X, y = prep.fit_transform(df)
    _, X_val, _, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    device = "cpu"
    model = LSTMPredictor(input_dim=X.shape[2], hidden_dim=args.hidden, num_layers=args.layers)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        y_pred = model(torch.from_numpy(X_val).to(device)).cpu().numpy()

    r = rmse(y_val, y_pred)
    s = nasa_score(y_val, y_pred)
    print(f"RMSE      : {r:.4f}")
    print(f"NASA Score: {s:.2f}")

    plot_predictions(y_val, y_pred, save_path=str(results_dir / f"pred_{args.dataset}.png"))
    print(f"그래프 저장: results/pred_{args.dataset}.png")


if __name__ == "__main__":
    main()
