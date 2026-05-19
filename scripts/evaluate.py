"""
저장된 모델로 평가 및 그래프 생성
사용법: python scripts/evaluate.py --dataset FD001 --window 30
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load
from src.evaluator import nasa_score, plot_predictions, rmse
from src.model import LSTMPredictor
from src.preprocessor import Preprocessor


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

    if not model_path.exists():
        print(f"Error: 모델 파일을 찾을 수 없습니다: {model_path}")
        print("먼저 train.py를 실행하세요.")
        raise SystemExit(1)

    df = load(data_path, max_rul=args.max_rul)
    prep = Preprocessor(window=args.window)
    _, _, X_val, y_val = prep.fit_transform(df)

    device = "cpu"
    model = LSTMPredictor(input_dim=X_val.shape[2], hidden_dim=args.hidden, num_layers=args.layers)

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        y_pred = model(torch.from_numpy(X_val).to(device)).cpu().numpy()

    y_val_real  = y_val  * args.max_rul
    y_pred_real = y_pred * args.max_rul

    r = rmse(y_val_real, y_pred_real)
    s = nasa_score(y_val_real, y_pred_real)
    print(f"RMSE      : {r:.4f} cycles")
    print(f"NASA Score: {s:.2f}")

    plot_predictions(y_val_real, y_pred_real, save_path=str(results_dir / f"pred_{args.dataset}.png"))
    print(f"그래프 저장: results/pred_{args.dataset}.png")


if __name__ == "__main__":
    main()
