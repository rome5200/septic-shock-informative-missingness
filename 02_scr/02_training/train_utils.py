"""
원본과의 유일한 차이: train_one_model의 `pos_weight=torch.tensor(...)` 계산/전달 제거.
나머지 로직(스케일러, 아키텍처, 학습 루프, 평가)은 원본과 동일.
"""
import copy
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score

N_TIMESTEPS = 12

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_variables(columns) -> list[str]:
    names = set()
    for c in columns:
        m = re.match(r"([A-Za-z0-9]+)_t\d+_(val|meas|freq|tslm)$", c)
        if m:
            names.add(m.group(1))
    return sorted(names)


def build_channel_tensor(df: pd.DataFrame, variables: list[str], channel: str) -> np.ndarray:
    n = len(df)
    out = np.full((n, N_TIMESTEPS, len(variables)), np.nan, dtype=np.float32)
    for vi, var in enumerate(variables):
        for t in range(N_TIMESTEPS):
            col = f"{var}_t{t:02d}_{channel}"
            out[:, t, vi] = df[col].to_numpy(dtype=np.float32)
    return out


def forward_fill_time(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    for t in range(1, out.shape[1]):
        nan_mask = np.isnan(out[:, t, :])
        out[:, t, :][nan_mask] = out[:, t - 1, :][nan_mask]
    return out


class SepsisLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        return self.fc(self.dropout(hn[-1]))


def fit_val_scaler(X_train_raw: np.ndarray, n_scaled: int) -> dict:
    clip_upper, means, stds = [], [], []
    for i in range(n_scaled):
        x = X_train_raw[:, :, i]
        upper = np.percentile(x, 99.5)
        x_clipped = np.clip(x, 0, upper)
        clip_upper.append(upper)
        means.append(np.mean(x_clipped))
        stds.append(np.std(x_clipped) + 1e-8)
    return {
        "n_scaled": n_scaled,
        "clip_upper": np.array(clip_upper, dtype=np.float32),
        "means": np.array(means, dtype=np.float32),
        "stds": np.array(stds, dtype=np.float32),
    }


def apply_val_scaler(X_raw: np.ndarray, scaler: dict) -> np.ndarray:
    X_scaled = X_raw.copy().astype(np.float32)
    n_scaled = scaler["n_scaled"]
    for i in range(n_scaled):
        upper, mean, std = scaler["clip_upper"][i], scaler["means"][i], scaler["stds"][i]
        X_scaled[:, :, i] = np.clip(X_scaled[:, :, i], 0, upper)
        X_scaled[:, :, i] = (X_scaled[:, :, i] - mean) / std
    return X_scaled


def train_one_model(X_train, y_train, X_val, y_val, input_dim,
                     hidden_dim=64, batch_size=64, lr=1e-3,
                     max_epochs=50, patience=10, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).view(-1, 1).to(device)
    loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)

    model = SepsisLSTM(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()  # pos_weight 제거 (원본과의 유일한 차이)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    use_val = X_val is not None
    best_state = copy.deepcopy(model.state_dict())
    best_val_auc = -np.inf
    best_epoch = 0
    counter = 0

    if use_val:
        X_val_t = torch.FloatTensor(X_val).to(device)
        y_val_np = np.asarray(y_val).reshape(-1)

    for epoch in range(1, max_epochs + 1):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        if use_val:
            model.eval()
            with torch.no_grad():
                probs = torch.sigmoid(model(X_val_t)).cpu().numpy().reshape(-1)
            auc = roc_auc_score(y_val_np, probs)
            if auc > best_val_auc:
                best_val_auc, best_state, best_epoch, counter = auc, copy.deepcopy(model.state_dict()), epoch, 0
            else:
                counter += 1
            if counter >= patience:
                break

    if use_val:
        model.load_state_dict(best_state)
    else:
        best_epoch = max_epochs

    return model, best_val_auc, best_epoch


def predict_probs(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.FloatTensor(X).to(device))).cpu().numpy().reshape(-1)


def evaluate(y_true, y_prob):
    return roc_auc_score(y_true, y_prob), average_precision_score(y_true, y_prob)
