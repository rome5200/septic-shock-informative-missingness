"""
lstm_inputs: 아키텍처 비교 LSTM 재학습 - x_t 첫 측정 전 칸을 학습 평균으로 채움 (pos_weight 제거판)

XGBoost·GRU-D는 재학습하지 않고 기존 runs_h{h}_combined.csv의 fold 결과를 그대로 합침.

출력: 03_result/_experiment_noweight/full_factorial_architecture_extension_noweight_lstmmeanfill/
  runs_h{h}_lstm.csv, runs_h{h}_combined.csv(XGBoost·GRU-D 기존 + LSTM 신규), cell_summary_h{h}.csv, lstm_oof_probs_h{h}.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import train_utils as exp41

SEED = 42
HORIZONS = [6, 12, 24]
CONDITIONS = ['x', 'm', 'dt', 'x_m', 'x_dt', 'x_m_dt']
CH = {'x': ['val'], 'm': ['meas'], 'dt': ['tslm'], 'x_m': ['val', 'meas'], 'x_dt': ['val', 'tslm'],
      'x_m_dt': ['val', 'meas', 'tslm']}
OLD_DIR = Path('03_result/_experiment_noweight/full_factorial_architecture_extension_noweight')
OUT_DIR = Path('03_result/_experiment_noweight/full_factorial_architecture_extension_noweight_lstmmeanfill')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def prep_val(V, tr):
    out = np.empty_like(V)
    for i in range(V.shape[2]):
        v = V[:, :, i]
        obs = v[tr][~np.isnan(v[tr])]
        upper = np.percentile(obs, 99.5)
        v = np.where(np.isnan(v), np.nan, np.clip(v, 0, upper))
        obs = np.clip(obs, 0, upper)
        mu, sd = obs.mean(), obs.std() or 1.0
        z = exp41.forward_fill_time(((v - mu) / sd)[:, :, None])[:, :, 0]
        out[:, :, i] = np.nan_to_num(z, nan=0.0)             # 첫 측정 전 = 0 = 학습 평균
    return out


def prep_dt(D, tr):
    mu, sd = D[tr].mean(axis=(0, 1)), D[tr].std(axis=(0, 1))
    sd[sd == 0] = 1.0
    return (D - mu) / sd


def build(raw, cond, tr):
    parts = {'val': lambda: prep_val(raw['val'], tr), 'meas': lambda: raw['meas'], 'tslm': lambda: prep_dt(raw['tslm'], tr)}
    return np.concatenate([parts[c]() for c in CH[cond]], axis=2).astype(np.float32)


def run(h):
    df = pd.read_csv(f'01_data/03_model_input/features_4ch_horizon_{h}h_v2.csv')
    variables = exp41.get_variables(df.columns)
    raw = {c: exp41.build_channel_tensor(df, variables, c) for c in ('val', 'meas', 'tslm')}
    assert not np.isnan(raw['meas']).any() and not np.isnan(raw['tslm']).any()
    y = df['label'].to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(len(y)), y))
    rows, oof = [], {c: np.full(len(y), np.nan) for c in CONDITIONS}
    for cond in CONDITIONS:
        for k, (tr, te) in enumerate(folds):
            tr_in, va = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=SEED)
            X = build(raw, cond, tr_in)
            _, _, best_ep = exp41.train_one_model(X[tr_in], y[tr_in], X[va], y[va], input_dim=X.shape[2], seed=SEED)
            X = build(raw, cond, tr)                          # 재학습 단계: 학습 fold 전체로 통계 다시 계산
            model, _, _ = exp41.train_one_model(X[tr], y[tr], None, None, input_dim=X.shape[2],
                                                max_epochs=max(1, best_ep), seed=SEED)
            p = exp41.predict_probs(model, X[te])
            oof[cond][te] = p
            auroc, auprc = exp41.evaluate(y[te], p)
            rows.append({'architecture': 'lstm', 'condition': cond, 'fold': k, 'test_auroc': auroc, 'test_auprc': auprc,
                         'best_epoch': best_ep})
            print(f'h={h} {cond:7s} fold{k} ep={best_ep:2d} AUROC={auroc:.4f} AUPRC={auprc:.4f}', flush=True)
    lstm = pd.DataFrame(rows)
    lstm.to_csv(OUT_DIR / f'runs_h{h}_lstm.csv', index=False)
    pd.DataFrame({'label': y, **oof}).to_csv(OUT_DIR / f'lstm_oof_probs_h{h}.csv', index=False)

    old = pd.read_csv(OLD_DIR / f'runs_h{h}_combined.csv')
    comb = pd.concat([old[old.architecture != 'lstm'], lstm[old.columns]], ignore_index=True)
    assert len(comb) == 90 and comb.groupby(['architecture', 'condition']).size().eq(5).all()
    comb.to_csv(OUT_DIR / f'runs_h{h}_combined.csv', index=False)
    cell = comb.groupby(['architecture', 'condition']).agg(
        auroc_mean=('test_auroc', 'mean'), auroc_std=('test_auroc', 'std'),
        auprc_mean=('test_auprc', 'mean'), auprc_std=('test_auprc', 'std')).reset_index()
    cell.to_csv(OUT_DIR / f'cell_summary_h{h}.csv', index=False)
    print(cell[cell.architecture == 'lstm'].round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    print('device', exp41.device, flush=True)
    for h in HORIZONS:
        run(h)
