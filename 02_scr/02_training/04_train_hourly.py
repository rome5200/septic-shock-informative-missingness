"""
04_train_hourly: 중간안 B 정의의 매시간 예측 설계에서 x_t 대 x_t+m_t+Δt 비교 (보조 분석)
USE_COL: use(체류 전체) 또는 userange(예측 구간 끝이 τinf ~ τinf + 72 h 안인 시각만).
실행 위치: 저장소 루트, Python 환경(GPU).

환경변수: USE_COL(use|usepos), HORIZONS, ARCHS(xgboost,lstm), CONDITIONS(x,x_m_dt), SEEDS(42,43,44,45,46), NEG_TRAIN, DATA_DIR, OUT_DIR(필수)
출력: runs_h{h}.csv, runs_seed_h{h}.csv, oof_h{h}.csv(stay_id, subject_id, t, label, 모델|조건별 평균 확률), cell_summary_h{h}.csv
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
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

sys.argv = sys.argv[:1]
exp41 = importlib.import_module('train_utils')
m14c = importlib.import_module('lstm_inputs')
device = exp41.device

D = os.environ.get('DATA_DIR', '01_data/25_hourly_midB')
SPLIT_SEED = 42
HORIZONS = [int(h) for h in os.environ.get('HORIZONS', '6,12,24').split(',')]
ARCHS = os.environ.get('ARCHS', 'xgboost,lstm').split(',')
CONDITIONS = os.environ.get('CONDITIONS', 'x,x_m_dt').split(',')
SEEDS = [int(s) for s in os.environ.get('SEEDS', '42,43,44,45,46').split(',')]
NEG_TRAIN = int(os.environ.get('NEG_TRAIN', '200000'))
USE_COL = os.environ.get('USE_COL', 'use')
OUT = Path(os.environ['OUT_DIR']); OUT.mkdir(parents=True, exist_ok=True)
SPEC = {'x': (1, 0, 0), 'x_m': (1, 1, 0), 'x_m_dt': (1, 1, 1), 'x_dt': (1, 0, 1), 'm': (0, 1, 0), 'dt': (0, 0, 1)}


def gkf(y, g, n):
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SPLIT_SEED).split(np.zeros(len(y)), y, g))


def train(X_tr, y_tr, X_va, y_va, input_dim, seed, max_epochs=50, patience=10):
    """조기 종료는 검증 BCE 손실 기준"""
    torch.manual_seed(seed); np.random.seed(seed)
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr).to(device), torch.FloatTensor(y_tr).view(-1, 1).to(device)), batch_size=64, shuffle=True)
    model = exp41.SepsisLSTM(input_dim=input_dim, hidden_dim=64).to(device)
    crit = nn.BCEWithLogitsLoss(); opt = optim.Adam(model.parameters(), lr=1e-3)
    use_val = X_va is not None
    if use_val:
        Xv = torch.FloatTensor(X_va).to(device); yv = torch.FloatTensor(y_va).view(-1, 1).to(device)
    best, state, best_ep, c = np.inf, copy.deepcopy(model.state_dict()), 0, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        for bx, by in loader:
            opt.zero_grad(); loss = crit(model(bx), by); loss.backward(); opt.step()
        if use_val:
            model.eval()
            with torch.no_grad():
                vl = crit(model(Xv), yv).item()
            if vl < best:
                best, state, best_ep, c = vl, copy.deepcopy(model.state_dict()), ep, 0
            else:
                c += 1
            if c >= patience:
                break
    if use_val:
        model.load_state_dict(state)
    else:
        best_ep = max_epochs
    return model, best_ep


def predict(model, X, bs=65536):
    model.eval(); out = []
    with torch.no_grad():
        for a in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.FloatTensor(X[a:a + bs]).to(device))).cpu().numpy().reshape(-1))
    return np.concatenate(out)


def xgb_feats(cond, val, meas, tslm, med=None):
    """기울기는 관측 시점에 대한 최소제곱 직선의 기울기(관측 2개 이상)"""
    iv, im, idt = SPEC[cond]; cols = []
    if iv:
        m = ~np.isnan(val); n = m.sum(axis=1).astype(np.float32)
        t = np.arange(val.shape[1], dtype=np.float32)[None, :, None]
        v0 = np.where(m, val, 0.0)
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = v0.sum(axis=1) / n
            std = np.sqrt(np.clip((v0 ** 2).sum(axis=1) / n - mean ** 2, 0, None)); std = np.where(n >= 2, std, np.nan)
            tm = (t * m).sum(axis=1) / n
            sxx = ((t - tm[:, None, :]) ** 2 * m).sum(axis=1); sxy = ((t - tm[:, None, :]) * (v0 - mean[:, None, :]) * m).sum(axis=1)
            slope = np.where((n >= 2) & (sxx > 0), sxy / sxx, np.nan)
        idx = np.where(m, np.arange(val.shape[1])[None, :, None], -1).max(axis=1)
        last = np.where(idx >= 0, np.take_along_axis(val, np.clip(idx, 0, None)[:, None, :], axis=1)[:, 0, :], np.nan)
        cols += [last, mean, std, slope]
    if im:
        cols.append(meas.sum(axis=1))
    if idt:
        cols.append(tslm[:, -1, :])
    X = np.concatenate(cols, axis=1).astype(np.float32)
    if med is None:
        med = np.nan_to_num(np.nanmedian(X, axis=0), nan=0.0)
    return np.where(np.isnan(X), med[None, :], X).astype(np.float32), med


def main():
    S = pd.read_csv(f'{D}/samples.csv')
    assert (S.met_before == 0).all() and (S.vaso_at_t == 0).all(), '11_hourly_cohort의 출력이 아님'
    VAL = np.load(f'{D}/val.npy', mmap_mode='r'); MEAS = np.load(f'{D}/meas.npy', mmap_mode='r'); TSLM = np.load(f'{D}/tslm.npy', mmap_mode='r')
    assert len(S) == len(VAL)
    for h in HORIZONS:
        ix = np.flatnonzero((S[f'{USE_COL}{h}'] == 1).values)
        raw = {'val': np.asarray(VAL[ix]), 'meas': np.asarray(MEAS[ix]).astype(np.float32), 'tslm': np.asarray(TSLM[ix]).astype(np.float32)}
        y = S[f'y{h}'].values[ix].astype(int); g = S.subject_id.values[ix]
        print(f'h={h} ({USE_COL}): 시각 {len(y):,}, 양성 {int(y.sum()):,} ({y.mean():.2%}), 환자 {len(np.unique(g)):,}, 시드 {SEEDS}', flush=True)
        folds = gkf(y, g, 5)
        keys = [f'{a}|{c}' for c in CONDITIONS for a in ARCHS]
        runs_f, seed_f, part_f = OUT / f'runs_h{h}.csv', OUT / f'runs_seed_h{h}.csv', OUT / f'oof_partial_h{h}.npz'
        oof = {k_: np.full(len(y), np.nan) for k_ in keys}; rows, srows = [], []
        if runs_f.exists() and seed_f.exists() and part_f.exists():
            rows = pd.read_csv(runs_f, keep_default_na=False).to_dict('records'); srows = pd.read_csv(seed_f).to_dict('records')
            z = np.load(part_f)
            assert len(z['label']) == len(y) and (z['label'] == y).all(), '이전 실행과 표본이 다름. 다른 OUT_DIR을 쓸 것'
            for k_ in keys:
                if k_ in z.files:
                    oof[k_] = z[k_].copy()
            print(f'h={h}: 이어서 실행 ({len(rows)}개 완료)', flush=True)
        done = {(r['architecture'], r['condition'], int(r['fold'])) for r in rows}
        for k, (tr, te) in enumerate(folds):
            todo = [(c, a) for c in CONDITIONS for a in ARCHS if (a, c, k) not in done]
            if not todo:
                continue
            rng = np.random.default_rng(SPLIT_SEED + k)
            neg = tr[y[tr] == 0]; pos = tr[y[tr] == 1]
            trs = np.sort(np.concatenate([pos, rng.choice(neg, min(NEG_TRAIN, len(neg)), replace=False)]))
            i_tr, i_va = gkf(y[trs], g[trs], 7)[0]
            sub = np.concatenate([trs, te]); n_tr = len(trs)
            rs = {c: raw[c][sub] for c in raw}                      # 학습 표본 + 시험 fold만 메모리에
            ys = y[sub]; a_tr = np.arange(n_tr); a_te = np.arange(n_tr, len(sub))
            for cond, arch in todo:
                ps, eps = [], []
                if arch == 'xgboost':
                    Xtr, med = xgb_feats(cond, rs['val'][a_tr], rs['meas'][a_tr], rs['tslm'][a_tr])
                    Xte, _ = xgb_feats(cond, rs['val'][a_te], rs['meas'][a_te], rs['tslm'][a_te], med)
                    for s in SEEDS:
                        mdl = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                                eval_metric='auc', random_state=s, n_jobs=4)
                        mdl.fit(Xtr, ys[a_tr]); ps.append(mdl.predict_proba(Xte)[:, 1]); eps.append('')
                    del Xtr, Xte
                else:
                    X = m14c.build(rs, cond, i_tr)                 # 최적 에폭: 통계는 내부 학습 표본에서
                    for s in SEEDS:
                        _, ep = train(X[i_tr], ys[i_tr], X[i_va], ys[i_va], X.shape[2], s); eps.append(ep)
                    X = m14c.build(rs, cond, a_tr)                 # 재학습: 학습 표본 전체의 통계
                    for s, ep in zip(SEEDS, eps):
                        model, _ = train(X[a_tr], ys[a_tr], None, None, X.shape[2], s, max_epochs=max(1, ep))
                        ps.append(predict(model, X[a_te]))
                        del model; torch.cuda.empty_cache()
                    del X
                for s, p_, ep in zip(SEEDS, ps, eps):
                    srows.append(dict(architecture=arch, condition=cond, fold=k, seed=s, best_epoch=ep,
                                      test_auroc=roc_auc_score(y[te], p_), test_auprc=average_precision_score(y[te], p_)))
                p = np.mean(ps, axis=0); info = '/'.join(map(str, eps)) if arch == 'lstm' else ''
                oof[f'{arch}|{cond}'][te] = p
                a, b = roc_auc_score(y[te], p), average_precision_score(y[te], p)
                rows.append(dict(architecture=arch, condition=cond, fold=k, n_test=len(te), pos_test=int(y[te].sum()), n_train=n_tr,
                                 test_auroc=a, test_auprc=b, best_epochs=info))
                print(f'h={h} fold{k} {arch:8s} {cond:7s} AUROC={a:.4f} AUPRC={b:.4f} {info}', flush=True)
                np.savez(part_f, label=y, **oof)
                pd.DataFrame(rows).to_csv(runs_f, index=False); pd.DataFrame(srows).to_csv(seed_f, index=False)
        o = S.loc[ix, ['stay_id', 'subject_id', 't']].reset_index(drop=True); o['label'] = y
        for k_ in keys:
            o[k_] = oof[k_]
        assert not o[keys].isna().any().any()
        o.to_csv(OUT / f'oof_h{h}.csv', index=False)
        runs = pd.DataFrame(rows)
        runs = runs[runs.architecture.isin(ARCHS) & runs.condition.isin(CONDITIONS)]
        cell = runs.groupby(['architecture', 'condition']).agg(auroc_mean=('test_auroc', 'mean'), auroc_std=('test_auroc', 'std'),
                                                              auprc_mean=('test_auprc', 'mean'), auprc_std=('test_auprc', 'std')).reset_index()
        cell['auroc_pooled'] = [roc_auc_score(y, oof[f'{a}|{c}']) for a, c in zip(cell.architecture, cell.condition)]
        cell['auprc_pooled'] = [average_precision_score(y, oof[f'{a}|{c}']) for a, c in zip(cell.architecture, cell.condition)]
        cell.to_csv(OUT / f'cell_summary_h{h}.csv', index=False)
        print(cell.round(4).to_string(index=False), flush=True)
        del raw


if __name__ == '__main__':
    main()
