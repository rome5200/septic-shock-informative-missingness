"""
분석 01_bootstrap: 환자 단위 군집 부트스트랩
실행 위치: 저장소 루트.  python 01_bootstrap.py <OOF 폴더> <특징 파일 틀> <코호트 파일 틀> [시계]

같은 환자의 여러 체류가 독립으로 취급되므로
이 스크립트는 환자를 군집으로 재표집한다.

방법
    OOF 예측(oof_probs_h{h}.csv, 행 순서 = 특징 파일 순서)에 subject_id를 붙인다.
    재표본마다 환자를 중복 허용으로 환자 수만큼 뽑고, 뽑힌 환자의 모든 표본을 넣는다(여러 번 뽑히면 여러 번).
    B = 10,000, 시드 42.
출력: <OOF 폴더>/cluster_bootstrap_B10000/values_h{h}.csv, contrasts_h{h}.csv, summary.csv(시계를 모두 돌린 뒤 합침)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

OOF = Path(sys.argv[1]); FEAT = sys.argv[2]; COH = sys.argv[3]
HS = [int(h) for h in sys.argv[4].split(',')] if len(sys.argv) > 4 else [6, 12, 24]
OUT = OOF / 'cluster_bootstrap_B10000'; OUT.mkdir(parents=True, exist_ok=True)
B, SEED = 10000, 42
CONDS = ['x', 'm', 'dt', 'x_m', 'x_dt', 'x_m_dt']
COMPARISONS = [('x', 'x_m'), ('x', 'x_dt'), ('x', 'x_m_dt'), ('x_m', 'x_dt'), ('x_m', 'x_m_dt'), ('x_dt', 'x_m_dt'), ('x', 'm'), ('x', 'dt')]
PRIMARY = {('x', 'x_m'), ('x', 'x_dt'), ('x', 'x_m_dt')}

for h in HS:
    d = pd.read_csv(OOF / f'oof_probs_h{h}.csv')
    f = pd.read_csv(FEAT.format(h=h), usecols=['stay_id', 'label'])
    f = f.merge(pd.read_csv(COH.format(h=h), usecols=['stay_id', 'subject_id']), on='stay_id', how='left', validate='one_to_one')
    assert len(f) == len(d) and (f.label.values == d.label.values).all()
    y = d.label.values; P = {c: d[c].values for c in CONDS}
    order = np.argsort(f.subject_id.values, kind='stable'); subj = f.subject_id.values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(subj)) + 1]; ends = np.r_[starts[1:], len(subj)]
    n_pat = len(starts)
    base = {c: (roc_auc_score(y, P[c]), average_precision_score(y, P[c])) for c in CONDS}
    rng = np.random.default_rng(SEED)
    boot = {c: np.empty((B, 2)) for c in CONDS}
    for b in range(B):
        pk = rng.integers(0, n_pat, n_pat)
        idx = order[np.concatenate([np.arange(starts[p], ends[p]) for p in pk])]
        yb = y[idx]
        for c in CONDS:
            boot[c][b] = roc_auc_score(yb, P[c][idx]), average_precision_score(yb, P[c][idx])
        if (b + 1) % 2000 == 0:
            print(f'h={h} {b + 1}/{B}', flush=True)
    vr = [dict(horizon=h, condition=c, metric=m, value=base[c][k], ci_low=np.percentile(boot[c][:, k], 2.5), ci_high=np.percentile(boot[c][:, k], 97.5),
               n=len(y), pos=int(y.sum()), patients=n_pat) for c in CONDS for k, m in enumerate(['auroc', 'auprc'])]
    pd.DataFrame(vr).to_csv(OUT / f'values_h{h}.csv', index=False)
    cr = []
    for a, n in COMPARISONS:
        for k, m in enumerate(['auroc', 'auprc']):
            diff = boot[n][:, k] - boot[a][:, k]
            r_le, r_ge = (diff <= 0).sum(), (diff >= 0).sum()
            p2 = min(1.0, 2 * min((r_le + 1) / (B + 1), (r_ge + 1) / (B + 1)))
            lo, hi = np.percentile(diff, [2.5, 97.5])
            cr.append(dict(horizon=h, base=a, new=n, metric=m, base_value=base[a][k], new_value=base[n][k], diff=base[n][k] - base[a][k],
                           ci_low=lo, ci_high=hi, p_two_sided=p2, primary=(a, n) in PRIMARY))
    pd.DataFrame(cr).to_csv(OUT / f'contrasts_h{h}.csv', index=False)

fs = [OUT / f'contrasts_h{h}.csv' for h in (6, 12, 24)]
if all(p.exists() for p in fs):
    r = pd.concat([pd.read_csv(p) for p in fs], ignore_index=True)
    pr = r.index[r.primary]; p = r.loc[pr, 'p_two_sided'].values; o = np.argsort(p); m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o])); holm = np.empty(m); holm[o] = adj
    r.loc[pr, 'p_holm'] = holm
    r.to_csv(OUT / 'summary.csv', index=False)
    pd.concat([pd.read_csv(OUT / f'values_h{h}.csv') for h in (6, 12, 24)]).to_csv(OUT / 'values.csv', index=False)
