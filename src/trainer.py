import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class Trainer:
    def __init__(self, model: nn.Module, lr: float = 1e-3, device: str = "cpu"):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5
        )
        self.criterion = nn.MSELoss()
        self.history = {"train": [], "val": []}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 256,
        patience: int = 10,
    ) -> None:
        train_loader = self._loader(X_train, y_train, batch_size, shuffle=True)
        val_loader   = self._loader(X_val,   y_val,   batch_size, shuffle=False)

        best_val, wait = float("inf"), 0
        best_state = None

        for epoch in range(1, epochs + 1):
            train_loss = self._epoch(train_loader, train=True)
            val_loss   = self._epoch(val_loader,   train=False)
            self.history["train"].append(train_loss)
            self.history["val"].append(val_loss)

            print(f"[{epoch:03d}/{epochs}] train={train_loss:.4f}  val={val_loss:.4f}")

            self.scheduler.step(val_loss)

            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        if best_state:
            self.model.load_state_dict(best_state)

    def _epoch(self, loader: DataLoader, train: bool) -> float:
        self.model.train(train)
        total, count = 0.0, 0
        with torch.set_grad_enabled(train):
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(self.device), y_b.to(self.device)
                pred = self.model(X_b)
                loss = self.criterion(pred, y_b)
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                n = len(y_b)
                total += loss.item() * n
                count += n
        return total / count

    def _loader(self, X, y, batch_size, shuffle) -> DataLoader:
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
