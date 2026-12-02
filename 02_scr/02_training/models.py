"""
models: 아키텍처 비교 (XGBoost+GRU-D+LSTM x 3채널조건 x 5-fold CV) - pos_weight 제거 실험판

이원ANOVA(아키텍처×채널 상호작용) 결과가 원본과 달라질 수 있음 - 그 자체가 이 실험의 목적.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split, StratifiedKFold
import xgboost as xgb
import statsmodels.api as sm
from statsmodels.formula.api import ols

import train_utils as exp41

FEATURE_DIR = Path('01_data/03_model_input')

_parser = argparse.ArgumentParser()
_parser.add_argument("--split-seed", type=int, default=42,
                      help="StratifiedKFold shuffle seed + inner train/val split seed (재현성 점검용, §2.5)")
_parser.add_argument("--out-suffix", type=str, default="",
                      help="출력 디렉토리 접미사(예: _reseed123)")
_parser.add_argument("--horizon", type=int, default=6, choices=[6, 12, 24],
                      help="예측 horizon(h). summary는 horizon별로 summary_h{H}.md에 분리 저장(h6 기존 summary.md는 보존)")
_parser.add_argument("--n-folds", type=int, default=5, help="outer StratifiedKFold 폴드 수")
_args, _ = _parser.parse_known_args()

OUT_DIR = Path('03_result/_experiment_noweight') / f"architecture_comparison_noweight{_args.out_suffix}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = _args.horizon
N_TIMESTEPS = 12
SPLIT_SEED = _args.split_seed
N_FOLDS = _args.n_folds
TRAIN_SEED = 42
CONDITIONS = ["x", "x_m", "x_m_dt"]
ARCHITECTURES = ["xgboost", "grud", "lstm"]

device = exp41.device
print(f"Using device: {device}")


# ---------------------------------------------------------------------------
# LSTM (train_utils 재사용 - pos_weight 제거판)
# ---------------------------------------------------------------------------

def run_lstm(X_full, y, train_inner_idx, val_idx, train_idx, test_idx, n_scaled, seed):
    scaler1 = exp41.fit_val_scaler(X_full[train_inner_idx], n_scaled)
    X_ti = exp41.apply_val_scaler(X_full[train_inner_idx], scaler1)
    X_v = exp41.apply_val_scaler(X_full[val_idx], scaler1)
    _, _, best_epoch = exp41.train_one_model(
        X_ti, y[train_inner_idx], X_v, y[val_idx], input_dim=X_full.shape[2], seed=seed,
    )

    scaler2 = exp41.fit_val_scaler(X_full[train_idx], n_scaled)
    X_tr = exp41.apply_val_scaler(X_full[train_idx], scaler2)
    X_te = exp41.apply_val_scaler(X_full[test_idx], scaler2)
    final_model, _, _ = exp41.train_one_model(
        X_tr, y[train_idx], None, None, input_dim=X_full.shape[2],
        max_epochs=max(1, best_epoch), seed=seed,
    )
    probs = exp41.predict_probs(final_model, X_te)
    return exp41.evaluate(y[test_idx], probs)


# ---------------------------------------------------------------------------
# GRU-D (pos_weight 제거)
# ---------------------------------------------------------------------------

class GRUDCell(nn.Module):
    def __init__(self, n_vars, hidden_dim):
        super().__init__()
        self.n_vars = n_vars
        self.hidden_dim = hidden_dim

        self.w_gx = nn.Parameter(torch.zeros(n_vars))
        self.b_gx = nn.Parameter(torch.zeros(n_vars))
        self.lin_gh = nn.Linear(n_vars, hidden_dim)

        gru_in_dim = 2 * n_vars
        self.lin_r = nn.Linear(gru_in_dim + hidden_dim, hidden_dim)
        self.lin_z = nn.Linear(gru_in_dim + hidden_dim, hidden_dim)
        self.lin_h = nn.Linear(gru_in_dim + hidden_dim, hidden_dim)

    def forward(self, x_t, m_t, delta_t, x_last_obsv, x_mean, h_prev):
        gamma_x = torch.exp(-torch.relu(self.w_gx * delta_t + self.b_gx))
        x_hat = m_t * x_t + (1 - m_t) * (gamma_x * x_last_obsv + (1 - gamma_x) * x_mean)

        gamma_h = torch.exp(-torch.relu(self.lin_gh(delta_t)))
        h_decay = gamma_h * h_prev

        z_in = torch.cat([x_hat, m_t], dim=-1)
        combined = torch.cat([z_in, h_decay], dim=-1)
        r = torch.sigmoid(self.lin_r(combined))
        z = torch.sigmoid(self.lin_z(combined))
        combined_tilde = torch.cat([z_in, r * h_decay], dim=-1)
        h_tilde = torch.tanh(self.lin_h(combined_tilde))
        h_t = (1 - z) * h_decay + z * h_tilde
        return h_t, x_hat


class GRUD(nn.Module):
    def __init__(self, n_vars, hidden_dim=64, dropout=0.3):
        super().__init__()
        self.cell = GRUDCell(n_vars, hidden_dim)
        self.hidden_dim = hidden_dim
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, m, delta, x_mean):
        B, T, V = x.shape
        h = torch.zeros(B, self.hidden_dim, device=x.device)
        x_last_obsv = x[:, 0, :].clone()
        for t in range(T):
            x_t, m_t, delta_t = x[:, t, :], m[:, t, :], delta[:, t, :]
            h, x_hat = self.cell(x_t, m_t, delta_t, x_last_obsv, x_mean, h)
            x_last_obsv = torch.where(m_t > 0.5, x_t, x_last_obsv)
        return self.fc(self.dropout(h))


def build_grud_inputs(cond, val_raw, meas, tslm, x_mean_np):
    V = val_raw.shape[2]
    x_mean_b = x_mean_np.reshape(1, 1, V)
    val_ffill = exp41.forward_fill_time(val_raw)
    x_filled_ffill = np.where(np.isnan(val_ffill), x_mean_b, val_ffill).astype(np.float32)
    x_filled_raw = np.where(np.isnan(val_raw), x_mean_b, val_raw).astype(np.float32)
    zeros_x = np.zeros_like(val_raw, dtype=np.float32)
    ones_m = np.ones_like(meas, dtype=np.float32)
    zeros_m = np.zeros_like(meas, dtype=np.float32)
    real_m = meas.astype(np.float32)
    zeros_dt = np.zeros_like(tslm, dtype=np.float32)
    real_dt = np.nan_to_num(tslm, nan=0.0).astype(np.float32)

    if cond == "x":
        x_input, m_input, delta_input = x_filled_ffill, ones_m, zeros_dt
    elif cond == "x_m":
        x_input, m_input, delta_input = x_filled_raw, real_m, zeros_dt
    elif cond == "x_m_dt":
        x_input, m_input, delta_input = x_filled_raw, real_m, real_dt
    elif cond == "x_dt":
        x_input, m_input, delta_input = x_filled_ffill, ones_m, real_dt
    elif cond == "m":
        x_input, m_input, delta_input = zeros_x, real_m, zeros_dt
    elif cond == "dt":
        x_input, m_input, delta_input = zeros_x, zeros_m, real_dt
    else:
        raise ValueError(cond)

    return x_input, m_input, delta_input


def train_grud(x_tr, m_tr, d_tr, y_tr, x_va, m_va, d_va, y_va, x_mean_np, seed,
               hidden_dim=64, batch_size=64, lr=1e-3, max_epochs=50, patience=10):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_vars = x_tr.shape[2]
    model = GRUD(n_vars, hidden_dim=hidden_dim).to(device)
    x_mean_t = torch.FloatTensor(x_mean_np).to(device)

    x_tr_t = torch.FloatTensor(x_tr).to(device)
    m_tr_t = torch.FloatTensor(m_tr).to(device)
    d_tr_t = torch.FloatTensor(d_tr).to(device)
    y_tr_t = torch.FloatTensor(y_tr).view(-1, 1).to(device)

    criterion = nn.BCEWithLogitsLoss()  # pos_weight 제거
    optimizer = optim.Adam(model.parameters(), lr=lr)

    n = len(y_tr)
    use_val = x_va is not None
    rng = np.random.default_rng(seed)

    if use_val:
        x_va_t = torch.FloatTensor(x_va).to(device)
        m_va_t = torch.FloatTensor(m_va).to(device)
        d_va_t = torch.FloatTensor(d_va).to(device)
        y_va_np = np.asarray(y_va).reshape(-1)
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        best_val_auc = -np.inf
        best_epoch = 0
        counter = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            bx = x_tr_t[idx]
            bm = m_tr_t[idx]
            bd = d_tr_t[idx]
            by = y_tr_t[idx]
            optimizer.zero_grad()
            loss = criterion(model(bx, bm, bd, x_mean_t), by)
            loss.backward()
            optimizer.step()

        if use_val:
            model.eval()
            with torch.no_grad():
                probs = torch.sigmoid(model(x_va_t, m_va_t, d_va_t, x_mean_t)).cpu().numpy().reshape(-1)
            auc = exp41.evaluate(y_va_np, probs)[0]
            if auc > best_val_auc:
                best_val_auc, best_epoch, counter = auc, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                counter += 1
            if counter >= patience:
                break

    if use_val:
        model.load_state_dict(best_state)
        return model, best_epoch
    return model, max_epochs


def predict_grud(model, x, m, d, x_mean_np):
    model.eval()
    x_mean_t = torch.FloatTensor(x_mean_np).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(
            torch.FloatTensor(x).to(device),
            torch.FloatTensor(m).to(device),
            torch.FloatTensor(d).to(device),
            x_mean_t,
        )).cpu().numpy().reshape(-1)
    return probs


def prepare_grud_data(cond, val_raw, meas, tslm, train_idx):
    V = val_raw.shape[2]
    x_mean_np = np.nanmean(val_raw[train_idx].reshape(-1, V), axis=0).astype(np.float32)
    x_mean_np = np.nan_to_num(x_mean_np, nan=0.0)
    x_all, m_all, d_all = build_grud_inputs(cond, val_raw, meas, tslm, x_mean_np)
    return x_all, m_all, d_all, x_mean_np


def run_grud(grud_data, train_inner_idx, val_idx, train_idx, test_idx, y, seed):
    x_all, m_all, d_all, x_mean_np = grud_data
    _, best_epoch = train_grud(
        x_all[train_inner_idx], m_all[train_inner_idx], d_all[train_inner_idx], y[train_inner_idx],
        x_all[val_idx], m_all[val_idx], d_all[val_idx], y[val_idx],
        x_mean_np, seed=seed,
    )
    final_model, _ = train_grud(
        x_all[train_idx], m_all[train_idx], d_all[train_idx], y[train_idx],
        None, None, None, None,
        x_mean_np, seed=seed, max_epochs=max(1, best_epoch),
    )
    probs = predict_grud(final_model, x_all[test_idx], m_all[test_idx], d_all[test_idx], x_mean_np)
    return exp41.evaluate(y[test_idx], probs)


# ---------------------------------------------------------------------------
# XGBoost (scale_pos_weight 제거)
# ---------------------------------------------------------------------------

XGB_COND_SPEC = {
    "x":      (True, False, False),
    "x_m":    (True, True, False),
    "x_m_dt": (True, True, True),
    "x_dt":   (True, False, True),
    "m":      (False, True, False),
    "dt":     (False, False, True),
}


def build_xgb_features(cond, val_raw, meas, tslm, variables, impute_medians=None):
    N, T, V = val_raw.shape
    t_idx = np.arange(T, dtype=np.float32)
    include_val, include_meas, include_dt = XGB_COND_SPEC[cond]

    feats = {}
    if include_val:
        last_obsv = np.full((N, V), np.nan, dtype=np.float32)
        mean_ = np.full((N, V), np.nan, dtype=np.float32)
        std_ = np.full((N, V), np.nan, dtype=np.float32)
        slope_ = np.full((N, V), np.nan, dtype=np.float32)

        for v in range(V):
            col = val_raw[:, :, v]
            obs_mask = ~np.isnan(col)
            n_obs = obs_mask.sum(axis=1)

            with np.errstate(invalid="ignore"):
                mean_[:, v] = np.nanmean(col, axis=1)
                std_v = np.nanstd(col, axis=1)
            std_[:, v] = np.where(n_obs >= 2, std_v, np.nan)

            rev = col[:, ::-1]
            rev_mask = ~np.isnan(rev)
            first_obs_rev = np.argmax(rev_mask, axis=1)
            has_obs = rev_mask.any(axis=1)
            rows = np.arange(N)
            last_obsv[has_obs, v] = rev[rows[has_obs], first_obs_rev[has_obs]]

            for i in range(N):
                m = obs_mask[i]
                k = m.sum()
                if k >= 2:
                    tt = t_idx[m]
                    yy = col[i, m]
                    A = np.vstack([tt, np.ones_like(tt)]).T
                    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
                    slope_[i, v] = coef[0]
                else:
                    slope_[i, v] = np.nan

        feats.update({"last": last_obsv, "mean": mean_, "std": std_, "slope": slope_})

    if include_meas:
        meas_count = meas.sum(axis=1)
        feats["meas_count"] = meas_count.astype(np.float32)
    if include_dt:
        last_elapsed = np.nan_to_num(tslm[:, -1, :], nan=0.0).astype(np.float32)
        feats["last_elapsed"] = last_elapsed

    feature_names = []
    columns = []
    for key, arr in feats.items():
        for v in range(V):
            feature_names.append(f"{variables[v]}_{key}")
            columns.append(arr[:, v])
    X = np.stack(columns, axis=1)

    if impute_medians is None:
        impute_medians = np.nanmedian(X, axis=0)
        impute_medians = np.nan_to_num(impute_medians, nan=0.0)
    nan_mask = np.isnan(X)
    X = np.where(nan_mask, impute_medians.reshape(1, -1), X)
    return X.astype(np.float32), feature_names, impute_medians


def prepare_xgb_data(cond, val_raw, meas, tslm, variables, train_idx, test_idx):
    X_train, names, medians = build_xgb_features(cond, val_raw[train_idx], meas[train_idx],
                                                   tslm[train_idx], variables)
    X_test, _, _ = build_xgb_features(cond, val_raw[test_idx], meas[test_idx], tslm[test_idx],
                                       variables, impute_medians=medians)
    return X_train, X_test


def run_xgboost(xgb_data, y_train, y_test, seed):
    X_train, X_test = xgb_data

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        # scale_pos_weight 제거 (기본값 1) - pos_weight 제거 실험의 핵심 변경점
        eval_metric="auc", random_state=seed, n_jobs=4,
    )
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    return exp41.evaluate(y_test, probs)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    feat_path = FEATURE_DIR / f"features_4ch_horizon_{HORIZON}h_v2.csv"
    df = pd.read_csv(feat_path)
    variables = exp41.get_variables(df.columns)
    n_vars = len(variables)
    print(f"n_rows={len(df)}, n_vars={n_vars}")

    val_raw = exp41.build_channel_tensor(df, variables, "val")
    meas = exp41.build_channel_tensor(df, variables, "meas")
    tslm = exp41.build_channel_tensor(df, variables, "tslm")
    val_ffill = exp41.forward_fill_time(val_raw)
    val_filled = np.nan_to_num(val_ffill, nan=0.0)
    y = df["label"].to_numpy()

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    folds = list(skf.split(np.arange(len(y)), y))
    print(f"n_folds={N_FOLDS}, fold sizes(test)={[len(te) for _, te in folds]}")

    lstm_channel_map = {
        "x": [val_filled],
        "x_m": [val_filled, meas],
        "x_m_dt": [val_filled, meas, tslm],
    }

    rows = []
    for cond in CONDITIONS:
        print(f"\n===== condition={cond} =====")

        for fold_idx, (train_idx, test_idx) in enumerate(folds):
            train_inner_idx, val_idx = train_test_split(
                train_idx, test_size=0.15, stratify=y[train_idx], random_state=SPLIT_SEED
            )
            print(f"--- condition={cond} fold={fold_idx} "
                  f"(n_train_inner={len(train_inner_idx)}, n_val={len(val_idx)}, n_test={len(test_idx)}) ---")

            xgb_data = prepare_xgb_data(cond, val_raw, meas, tslm, variables, train_idx, test_idx)
            grud_data = prepare_grud_data(cond, val_raw, meas, tslm, train_idx)
            X_lstm = np.concatenate(lstm_channel_map[cond], axis=2)

            auroc, auprc = run_xgboost(xgb_data, y[train_idx], y[test_idx], TRAIN_SEED)
            print(f"  [xgboost] AUROC={auroc:.4f} AUPRC={auprc:.4f}")
            rows.append({"architecture": "xgboost", "condition": cond, "fold": fold_idx,
                          "test_auroc": auroc, "test_auprc": auprc})

            auroc, auprc = run_grud(grud_data, train_inner_idx, val_idx, train_idx, test_idx, y, TRAIN_SEED)
            print(f"  [grud]    AUROC={auroc:.4f} AUPRC={auprc:.4f}")
            rows.append({"architecture": "grud", "condition": cond, "fold": fold_idx,
                          "test_auroc": auroc, "test_auprc": auprc})

            auroc, auprc = run_lstm(
                X_lstm, y, train_inner_idx, val_idx, train_idx, test_idx, n_scaled=n_vars, seed=TRAIN_SEED,
            )
            print(f"  [lstm]    AUROC={auroc:.4f} AUPRC={auprc:.4f}")
            rows.append({"architecture": "lstm", "condition": cond, "fold": fold_idx,
                          "test_auroc": auroc, "test_auprc": auprc})

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(OUT_DIR / f"runs_h{HORIZON}.csv", index=False)

    cell_summary = runs_df.groupby(["architecture", "condition"]).agg(
        auroc_mean=("test_auroc", "mean"), auroc_std=("test_auroc", "std"),
        auprc_mean=("test_auprc", "mean"), auprc_std=("test_auprc", "std"),
    ).reset_index()
    cell_summary.to_csv(OUT_DIR / f"cell_summary_h{HORIZON}.csv", index=False)
    print("\n", cell_summary.to_string(index=False))

    summary_lines = [f"# §2 아키텍처 비교 결과 (pos_weight 제거, horizon={HORIZON}h)\n"]
    summary_lines.append(f"\n## 셀별 평균±표준편차 ({N_FOLDS}-fold outer CV, train seed={TRAIN_SEED} 고정)\n")
    summary_lines.append(cell_summary.to_markdown(index=False) + "\n")

    anova_results = {}
    for metric, col in [("auroc", "test_auroc"), ("auprc", "test_auprc")]:
        model = ols(f"{col} ~ C(architecture) * C(condition)", data=runs_df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        anova_table.to_csv(OUT_DIR / f"anova_{metric}_h{HORIZON}.csv")
        anova_results[metric] = anova_table
        summary_lines.append(f"\n## 이원 ANOVA ({metric})\n")
        summary_lines.append(anova_table.to_markdown() + "\n")
        print(f"\n[ANOVA {metric}]\n", anova_table)

    p_interact_auroc = anova_results["auroc"].loc["C(architecture):C(condition)", "PR(>F)"]
    p_interact_auprc = anova_results["auprc"].loc["C(architecture):C(condition)", "PR(>F)"]

    if p_interact_auroc >= 0.05 and p_interact_auprc >= 0.05:
        decision = ("시나리오 A 채택: 상호작용항 p>=0.05 (AUROC={:.4f}, AUPRC={:.4f}) -> "
                     "'정보적 결측은 아키텍처-불변적 속성'".format(p_interact_auroc, p_interact_auprc))
    else:
        pivot = cell_summary.pivot(index="architecture", columns="condition", values="auroc_mean")
        channel_gain = (pivot["x_m_dt"] - pivot["x"])
        decision = (
            "상호작용항 p<0.05 (AUROC={:.4f}, AUPRC={:.4f}). 아키텍처별 x_t -> x_t+m_t+Δt "
            "AUROC 향상폭: {}. LSTM/GRU-D(순차모델)의 향상폭이 XGBoost보다 뚜렷이 크면 "
            "시나리오 B, 그렇지 않고 패턴이 불일치하면 재검토 필요.".format(
                p_interact_auroc, p_interact_auprc, channel_gain.round(4).to_dict())
        )
    summary_lines.append(f"\n## 판정\n\n{decision}\n")

    summary_name = "summary.md" if HORIZON == 6 else f"summary_h{HORIZON}.md"
    (OUT_DIR / summary_name).write_text("".join(summary_lines), encoding="utf-8")
    print("\nDone. Outputs written to", OUT_DIR)


if __name__ == "__main__":
    main()
