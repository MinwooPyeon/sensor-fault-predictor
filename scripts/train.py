"""
사용법:
    python scripts/train.py --dataset FD001 --epochs 50 --window 30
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
from src.trainer import Trainer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",   default="FD001", choices=["FD001","FD002","FD003","FD004"])
    p.add_argument("--window",    type=int,   default=30)
    p.add_argument("--max_rul",   type=int,   default=125)
    p.add_argument("--hidden",    type=int,   default=64)
    p.add_argument("--layers",    type=int,   default=2)
    p.add_argument("--dropout",   type=float, default=0.2)
    p.add_argument("--lr",        type=float, default=1e-3)
    p.add_argument("--epochs",    type=int,   default=50)
    p.add_argument("--batch",     type=int,   default=256)
    p.add_argument("--patience",  type=int,   default=10)
    p.add_argument("--val_ratio", type=float, default=0.2)
    return p.parse_args()


def main():
    args = parse_args()
    data_path = Path(__file__).parent.parent / "data" / f"train_{args.dataset}.txt"
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    print(f"[1/5] 데이터 로드: {data_path.name}")
    df = load(data_path, max_rul=args.max_rul)
    print(f"      엔진 수: {df['unit_id'].nunique()}  총 행: {len(df)}")

    print(f"[2/5] 전처리 (window={args.window}, 엔진 단위 분할)")
    prep = Preprocessor(window=args.window, val_ratio=args.val_ratio)
    X_train, y_train, X_val, y_val = prep.fit_transform(df)
    print(f"      train: {len(X_train)}  val: {len(X_val)}  피처: {X_train.shape[2]}")

    print("[3/5] 모델 생성")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"      device: {device}")
    model = LSTMPredictor(
        input_dim=X_train.shape[2],
        hidden_dim=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
    )

    print("[4/5] 학습")
    trainer = Trainer(model, lr=args.lr, device=device)
    trainer.fit(X_train, y_train, X_val, y_val,
                epochs=args.epochs, batch_size=args.batch, patience=args.patience)

    print("[5/5] 평가")
    model.eval()
    with torch.no_grad():
        X_val_t = torch.from_numpy(X_val).to(device)
        y_pred  = model(X_val_t).cpu().numpy()

    # 역정규화 (사이클 단위로 복원)
    y_val_real  = y_val  * args.max_rul
    y_pred_real = y_pred * args.max_rul

    r = rmse(y_val_real, y_pred_real)
    s = nasa_score(y_val_real, y_pred_real)
    print(f"\n  RMSE      : {r:.4f} cycles")
    print(f"  NASA Score: {s:.2f}")

    torch.save({
        "model_state_dict": model.state_dict(),
        "hyperparams": vars(args),
        "metrics": {"rmse": float(r), "nasa_score": float(s)},
    }, results_dir / f"model_{args.dataset}.pt")
    plot_loss(trainer.history, save_path=str(results_dir / f"loss_{args.dataset}.png"))
    plot_predictions(y_val_real, y_pred_real, save_path=str(results_dir / f"pred_{args.dataset}.png"))
    print(f"\n모델 저장: results/model_{args.dataset}.pt")


if __name__ == "__main__":
    main()
