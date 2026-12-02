"""
06_dt_lookback_compare: 중간안 B에서 Δt 현재 정의(창 안 측정이 없으면 13) 대 소급 정의 비교 (재학습 없음)
실행 위치: 저장소 루트.  python 02_scr/03_analysis/06_dt_lookback_compare.py

입력
    03_result/review_midB/midB_lstm_stable/oof_probs_h{h}.csv        현재 정의 (열 label, x, m, dt, x_m, x_dt, x_m_dt)
    03_result/review_midB/dtlb/lstm/oof_probs_h{h}.csv               소급 정의 (열 label, dt, x_dt, x_m_dt). 13_dt_lookback의 특징으로 01_train_lstm을 학습
    01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv          subject_id (행 순서는 특징 파일과 같음)
계산 (01_bootstrap·02_bootstrap_multimodel과 같은 재표집·p 정의: 환자를 중복 허용으로 환자 수만큼 뽑고 뽑힌 환자의 모든 표본을 넣음. B = 10,000, 시드 42, 백분위 95% CI)
    value    조건별 AUROC·AUPRC (x, 현재 dt·x_dt·x_m_dt, 소급 dt·x_dt·x_m_dt)
    diff     소급 − 현재 (dt, x_dt, x_m_dt)
    gain     x 대비 향상 (현재 x_dt·x_m_dt, 소급 x_dt·x_m_dt)
출력: 03_result/review_midB/dtlb/compare_B10000.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.stdout.reconfigure(encoding='utf8')
MAIN = Path('03_result/review_midB/midB_lstm_stable')
LB = Path('03_result/review_midB/dtlb/lstm')
B, SEED = 10000, 42
MET = {'auroc': roc_auc_score, 'auprc': average_precision_score}
CONDS = ['dt', 'x_dt', 'x_m_dt']

rows = []
for h in (6, 12, 24):
    a = pd.read_csv(MAIN / f'oof_probs_h{h}.csv'); b = pd.read_csv(LB / f'oof_probs_h{h}.csv')
    c = pd.read_csv(f'01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv', usecols=['stay_id', 'subject_id', 'label'])
    assert len(a) == len(b) == len(c) and (a.label.values == b.label.values).all() and (a.label.values == c.label.values).all()
    y = a.label.values
    P = {'x': a.x.values, **{f'cur_{k}': a[k].values for k in CONDS}, **{f'lb_{k}': b[k].values for k in CONDS}}
    keys = list(P)
    subj = c.subject_id.values
    order = np.argsort(subj, kind='stable'); s = subj[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]; ends = np.r_[starts[1:], len(s)]
    groups = [order[i:j] for i, j in zip(starts, ends)]; n_pat = len(groups)
    point = {(k, m): fn(y, P[k]) for k in keys for m, fn in MET.items()}
    rng = np.random.default_rng(SEED)
    boot = {km: np.empty(B) for km in point}
    for i in range(B):
        idx = np.concatenate([groups[j] for j in rng.integers(0, n_pat, n_pat)])
        yy = y[idx]
        for k in keys:
            pp = P[k][idx]
            for m, fn in MET.items():
                boot[(k, m)][i] = fn(yy, pp)

    def add(kind, name, m, pt, bs, with_p):
        r = dict(horizon=h, type=kind, name=name, metric=m, value=pt, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5))
        if with_p:
            r['p_two_sided'] = min(1.0, 2 * min(((bs <= 0).sum() + 1) / (B + 1), ((bs >= 0).sum() + 1) / (B + 1)))
        rows.append(r)

    for m in MET:
        for k in keys:
            add('value', k, m, point[(k, m)], boot[(k, m)], False)
        for k in CONDS:
            add('diff', f'lb_{k} - cur_{k}', m, point[(f'lb_{k}', m)] - point[(f'cur_{k}', m)], boot[(f'lb_{k}', m)] - boot[(f'cur_{k}', m)], True)
        for v in ('cur', 'lb'):
            for k in ('x_dt', 'x_m_dt'):
                add('gain', f'{v}_{k} - x', m, point[(f'{v}_{k}', m)] - point[('x', m)], boot[(f'{v}_{k}', m)] - boot[('x', m)], True)
    print(f'[시계 {h}h] 표본 {len(y):,} (양성 {int(y.sum()):,}), 환자 {n_pat:,}', flush=True)
    pd.DataFrame(rows).to_csv(LB.parent / 'compare_B10000.csv', index=False, encoding='utf-8-sig')
R = pd.DataFrame(rows)
print(R[R.type != 'value'].round(4).to_string(index=False))
