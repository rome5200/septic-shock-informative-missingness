"""
01_train_lstm: 채널 조합 비교 LSTM 안정화판
실행 위치: 저장소 루트, Python 환경(GPU).

환경변수: HORIZONS, CONDITIONS(기본 6개 조합), FEAT_TMPL, COHORT_TMPL, OUT_DIR(필수, 기존 결과 폴더와 섞이지 않게), SEEDS
출력(OUT_DIR): runs_h{h}.csv, runs_seed_h{h}.csv, oof_probs_h{h}.csv(열 = 조건), cell_summary_h{h}.csv
"""
import copy
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

sys.argv = sys.argv[:1]
exp41 = importlib.import_module('train_utils')
m14c = importlib.import_module('lstm_inputs')
device = exp41.device

SPLIT_SEED = 42
SEEDS = [int(s) for s in os.environ.get('SEEDS', '42,43,44,45,46').split(',')]
HORIZONS = [int(h) for h in os.environ.get('HORIZONS', '6,12,24').split(',')]
CONDITIONS = os.environ.get('CONDITIONS', 'x,m,dt,x_m,x_dt,x_m_dt').split(',')
FEAT = os.environ['FEAT_TMPL']
COH = os.environ['COHORT_TMPL']
OUT = Path(os.environ['OUT_DIR'])
OUT.mkdir(parents=True, exist_ok=True)


def gkf(y, g, n):
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SPLIT_SEED).split(np.zeros(len(y)), y, g))


def train(X_tr, y_tr, X_va, y_va, input_dim, seed, max_epochs=50, patience=10, hidden_dim=64, batch_size=64, lr=1e-3):
    """train_utils.train_one_model과 같은 모델·최적화, 조기 종료만 검증 BCE 손실 기준"""
    torch.manual_seed(seed); np.random.seed(seed)
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr).to(device), torch.FloatTensor(y_tr).view(-1, 1).to(device)),
                        batch_size=batch_size, shuffle=True)
    model = exp41.SepsisLSTM(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
    crit = nn.BCEWithLogitsLoss(); opt = optim.Adam(model.parameters(), lr=lr)
    use_val = X_va is not None
    if use_val:
        Xv = torch.FloatTensor(X_va).to(device); yv = torch.FloatTensor(y_va).view(-1, 1).to(device)
    best, best_state, best_ep, counter = np.inf, copy.deepcopy(model.state_dict()), 0, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        for bx, by in loader:
            opt.zero_grad(); loss = crit(model(bx), by); loss.backward(); opt.step()
        if use_val:
            model.eval()
            with torch.no_grad():
                vl = crit(model(Xv), yv).item()
            if vl < best:
                best, best_state, best_ep, counter = vl, copy.deepcopy(model.state_dict()), ep, 0
            else:
                counter += 1
            if counter >= patience:
                break
    if use_val:
        model.load_state_dict(best_state)
    else:
        best_ep = max_epochs
    return model, best_ep


def main():
    for h in HORIZONS:
        df = pd.read_csv(FEAT.format(h=h))
        df = df.merge(pd.read_csv(COH.format(h=h), usecols=['stay_id', 'subject_id']), on='stay_id', how='left', validate='one_to_one')
        variables = exp41.get_variables(df.columns)
        raw = {c: exp41.build_channel_tensor(df, variables, c) for c in ('val', 'meas', 'tslm')}
        y, g = df['label'].to_numpy(), df['subject_id'].to_numpy()
        folds = gkf(y, g, 5)
        runs_f, seed_f, part_f = OUT / f'runs_h{h}.csv', OUT / f'runs_seed_h{h}.csv', OUT / f'oof_partial_h{h}.csv'
        rows, srows, oof = [], [], {}
        if runs_f.exists() and seed_f.exists() and part_f.exists():
            rows = pd.read_csv(runs_f).to_dict('records'); srows = pd.read_csv(seed_f).to_dict('records')
            part = pd.read_csv(part_f); oof = {c: part[c].to_numpy(dtype=float, copy=True) for c in part.columns if c != 'label'}
            print(f'h={h}: 이어서 실행 ({len(rows)}개 완료)', flush=True)
        done = {(r['condition'], r['fold']) for r in rows}
        for cond in CONDITIONS:
            oof.setdefault(cond, np.full(len(y), np.nan))
            for k, (tr, te) in enumerate(folds):
                if (cond, k) in done:
                    continue
                i_tr, i_va = gkf(y[tr], g[tr], 7)[0]
                tr_in, va = tr[i_tr], tr[i_va]
                X_in = m14c.build(raw, cond, tr_in); X_full = m14c.build(raw, cond, tr)
                ps = []
                for s in SEEDS:
                    _, ep = train(X_in[tr_in], y[tr_in], X_in[va], y[va], X_in.shape[2], s)
                    model, _ = train(X_full[tr], y[tr], None, None, X_full.shape[2], s, max_epochs=max(1, ep))
                    p = exp41.predict_probs(model, X_full[te]); ps.append(p)
                    a, b = exp41.evaluate(y[te], p)
                    srows.append(dict(condition=cond, fold=k, seed=s, best_epoch=ep, test_auroc=a, test_auprc=b))
                p = np.mean(ps, axis=0); oof[cond][te] = p
                a, b = exp41.evaluate(y[te], p)
                rows.append(dict(architecture='lstm', condition=cond, fold=k, test_auroc=a, test_auprc=b,
                                 best_epochs='/'.join(str(r['best_epoch']) for r in srows[-len(SEEDS):])))
                print(f'h={h} {cond:7s} fold{k} AUROC={a:.4f} AUPRC={b:.4f} epochs={rows[-1]["best_epochs"]}', flush=True)
                pd.DataFrame({'label': y, **oof}).to_csv(part_f, index=False)
                pd.DataFrame(rows).to_csv(runs_f, index=False); pd.DataFrame(srows).to_csv(seed_f, index=False)
        o = pd.DataFrame({'label': y, **oof}); assert not o.isna().any().any()
        o.to_csv(OUT / f'oof_probs_h{h}.csv', index=False)
        cell = pd.DataFrame(rows).groupby(['architecture', 'condition']).agg(
            auroc_mean=('test_auroc', 'mean'), auroc_std=('test_auroc', 'std'),
            auprc_mean=('test_auprc', 'mean'), auprc_std=('test_auprc', 'std')).reset_index()
        cell.to_csv(OUT / f'cell_summary_h{h}.csv', index=False)
        print(cell.round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
