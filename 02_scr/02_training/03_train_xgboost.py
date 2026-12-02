"""
03_train_xgboost: XGBoost 시드 평균판 (시드 5개 평균)
실행 위치: 저장소 루트, Python 환경.

환경변수: HORIZONS, CONDITIONS(기본 6개 조합), FEAT_TMPL, COHORT_TMPL, OUT_DIR(필수), SEEDS
출력(OUT_DIR): runs_h{h}.csv, runs_seed_h{h}.csv, oof_probs_h{h}.csv(열 = 조건, 01_bootstrap과 호환), cell_summary_h{h}.csv
"""
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
sys.argv = sys.argv[:1]
exp2 = importlib.import_module('models')
exp41 = exp2.exp41
SPLIT_SEED = 42
SEEDS = [int(s) for s in os.environ.get('SEEDS', '42,43,44,45,46').split(',')]
HORIZONS = [int(h) for h in os.environ.get('HORIZONS', '6,12,24').split(',')]
CONDITIONS = os.environ.get('CONDITIONS', 'x,m,dt,x_m,x_dt,x_m_dt').split(',')
FEAT = os.environ['FEAT_TMPL']
COH = os.environ['COHORT_TMPL']
OUT = Path(os.environ['OUT_DIR'])
OUT.mkdir(parents=True, exist_ok=True)


def main():
    for h in HORIZONS:
        df = pd.read_csv(FEAT.format(h=h))
        df = df.merge(pd.read_csv(COH.format(h=h), usecols=['stay_id', 'subject_id']), on='stay_id', how='left', validate='one_to_one')
        variables = exp41.get_variables(df.columns)
        raw = {c: exp41.build_channel_tensor(df, variables, c) for c in ('val', 'meas', 'tslm')}
        y, g = df['label'].to_numpy(), df['subject_id'].to_numpy()
        folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED).split(np.zeros(len(y)), y, g))
        rows, srows, oof = [], [], {}
        for cond in CONDITIONS:
            oof[cond] = np.full(len(y), np.nan)
            for k, (tr, te) in enumerate(folds):
                X_tr, X_te = exp2.prepare_xgb_data(cond, raw['val'], raw['meas'], raw['tslm'], variables, tr, te)
                ps = []
                for s in SEEDS:
                    model = exp2.xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                                   eval_metric='auc', random_state=s, n_jobs=4)
                    model.fit(X_tr, y[tr])
                    p = model.predict_proba(X_te)[:, 1]; ps.append(p)
                    a, b = exp41.evaluate(y[te], p)
                    srows.append(dict(condition=cond, fold=k, seed=s, test_auroc=a, test_auprc=b))
                p = np.mean(ps, axis=0); oof[cond][te] = p
                a, b = exp41.evaluate(y[te], p)
                rows.append(dict(architecture='xgboost', condition=cond, fold=k, test_auroc=a, test_auprc=b))
                print(f'h={h} {cond:7s} fold{k} AUROC={a:.4f} AUPRC={b:.4f}', flush=True)
        o = pd.DataFrame({'label': y, **oof}); assert not o.isna().any().any()
        o.to_csv(OUT / f'oof_probs_h{h}.csv', index=False)
        pd.DataFrame(rows).to_csv(OUT / f'runs_h{h}.csv', index=False); pd.DataFrame(srows).to_csv(OUT / f'runs_seed_h{h}.csv', index=False)
        cell = pd.DataFrame(rows).groupby(['architecture', 'condition']).agg(
            auroc_mean=('test_auroc', 'mean'), auroc_std=('test_auroc', 'std'),
            auprc_mean=('test_auprc', 'mean'), auprc_std=('test_auprc', 'std')).reset_index()
        cell.to_csv(OUT / f'cell_summary_h{h}.csv', index=False)
        print(cell.round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
