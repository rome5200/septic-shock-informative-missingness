"""
02_train_grud: GRU-D 안정화판 (LSTM과 같은 방식으로 맞춰 재학습)
실행 위치: 저장소 루트, Python 환경(GPU).

환경변수: HORIZONS, CONDITIONS(기본 x,x_m_dt), FEAT_TMPL, COHORT_TMPL, OUT_DIR(필수), SEEDS
출력(OUT_DIR): runs_h{h}.csv, runs_seed_h{h}.csv, oof_probs_h{h}.csv(열 = 조건), cell_summary_h{h}.csv
"""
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

sys.path.insert(0, str(Path(__file__).parent))
sys.argv = sys.argv[:1]
exp2 = importlib.import_module('models')
exp41 = exp2.exp41
device = exp2.device
SPLIT_SEED = 42
SEEDS = [int(s) for s in os.environ.get('SEEDS', '42,43,44,45,46').split(',')]
HORIZONS = [int(h) for h in os.environ.get('HORIZONS', '6,12,24').split(',')]
CONDITIONS = os.environ.get('CONDITIONS', 'x,x_m_dt').split(',')
FEAT = os.environ['FEAT_TMPL']
COH = os.environ['COHORT_TMPL']
OUT = Path(os.environ['OUT_DIR'])
OUT.mkdir(parents=True, exist_ok=True)


def gkf(y, g, n):
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SPLIT_SEED).split(np.zeros(len(y)), y, g))


def standardize_val(V, fit_idx):
    out = np.empty_like(V)
    for i in range(V.shape[2]):
        v = V[:, :, i]
        obs = v[fit_idx][~np.isnan(v[fit_idx])]
        upper = np.percentile(obs, 99.5)
        obs = np.clip(obs, 0, upper)
        mu, sd = obs.mean(), obs.std() or 1.0
        out[:, :, i] = (np.where(np.isnan(v), np.nan, np.clip(v, 0, upper)) - mu) / sd
    return out


def train(x_tr, m_tr, d_tr, y_tr, x_va, m_va, d_va, y_va, x_mean_np, seed, hidden_dim=64, batch_size=64, lr=1e-3, max_epochs=50, patience=10):
    """models.train_grud와 같은 모델·최적화·배치 순서, 조기 종료만 검증 BCE 손실 기준"""
    torch.manual_seed(seed); np.random.seed(seed)
    model = exp2.GRUD(x_tr.shape[2], hidden_dim=hidden_dim).to(device)
    xm = torch.FloatTensor(x_mean_np).to(device)
    T = lambda a: torch.FloatTensor(a).to(device)
    xt, mt, dt, yt = T(x_tr), T(m_tr), T(d_tr), torch.FloatTensor(y_tr).view(-1, 1).to(device)
    crit = nn.BCEWithLogitsLoss(); opt = optim.Adam(model.parameters(), lr=lr)
    n = len(y_tr); use_val = x_va is not None; rng = np.random.default_rng(seed)
    if use_val:
        xv, mv, dv, yv = T(x_va), T(m_va), T(d_va), torch.FloatTensor(y_va).view(-1, 1).to(device)
    best, best_state, best_ep, counter = np.inf, {k: v.clone() for k, v in model.state_dict().items()}, 0, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad(); loss = crit(model(xt[idx], mt[idx], dt[idx], xm), yt[idx]); loss.backward(); opt.step()
        if use_val:
            model.eval()
            with torch.no_grad():
                vl = crit(model(xv, mv, dv, xm), yv).item()
            if vl < best:
                best, best_ep, counter = vl, ep, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                counter += 1
            if counter >= patience:
                break
    if use_val:
        model.load_state_dict(best_state)
        return model, best_ep
    return model, max_epochs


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
                xi, mi, di, xmi = exp2.prepare_grud_data(cond, standardize_val(raw['val'], tr_in), raw['meas'], raw['tslm'], tr_in)
                xf, mf, dff, xmf = exp2.prepare_grud_data(cond, standardize_val(raw['val'], tr), raw['meas'], raw['tslm'], tr)
                ps = []
                for s in SEEDS:
                    _, ep = train(xi[tr_in], mi[tr_in], di[tr_in], y[tr_in], xi[va], mi[va], di[va], y[va], xmi, s)
                    model, _ = train(xf[tr], mf[tr], dff[tr], y[tr], None, None, None, None, xmf, s, max_epochs=max(1, ep))
                    p = exp2.predict_grud(model, xf[te], mf[te], dff[te], xmf); ps.append(p)
                    a, b = exp41.evaluate(y[te], p)
                    srows.append(dict(condition=cond, fold=k, seed=s, best_epoch=ep, test_auroc=a, test_auprc=b))
                p = np.mean(ps, axis=0); oof[cond][te] = p
                a, b = exp41.evaluate(y[te], p)
                rows.append(dict(architecture='grud', condition=cond, fold=k, test_auroc=a, test_auprc=b,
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
