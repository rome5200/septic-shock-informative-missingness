"""
분석 04_bootstrap_hourly: 매시간 예측 설계 결과의 환자 단위 군집 부트스트랩 (보조 분석)
실행 위치: 저장소 루트.
    python 02_scr/03_analysis/04_bootstrap_hourly.py <04_train_hourly의 OUT_DIR> <시계(쉼표)> [--base x] [--full x_m_dt] [--B 2000]

02_bootstrap_multimodel은 체류당 표본 하나인 주 설계용이라 매시간 설계(체류당 여러 시각)의 oof_h{h}.csv를 읽지 못한다. 이 스크립트는 같은 재표집·p 정의를
매시간 설계에 적용한다: 환자를 중복 허용으로 환자 수만큼 뽑고 뽑힌 환자의 모든 예측 시각을 넣는다. 모든 모델에 같은 재표본을 쓴다.
    value : 모델·조건별 AUROC, AUPRC / gain : 모델별 향상 (full − base, 모델 × 시계 × 지표 전체에 Holm 보정) / gain_diff : 모델 쌍의 향상 차이
    백분위 95% CI, 양측 p = min(1, 2·min((r_le+1)/(B+1), (r_ge+1)/(B+1))). 시각 수가 많아 기본 B = 2,000 (시드 42).
출력: <OUT_DIR>/cluster_bootstrap_B{B}/values_h{h}.csv, contrasts_h{h}.csv, summary.csv
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument('oof_dir'); ap.add_argument('horizons')
ap.add_argument('--base', default='x'); ap.add_argument('--full', default='x_m_dt'); ap.add_argument('--B', type=int, default=2000)
a = ap.parse_args()
D = Path(a.oof_dir); OUT = D / f'cluster_bootstrap_B{a.B}'; OUT.mkdir(parents=True, exist_ok=True)
METRICS = {'auroc': roc_auc_score, 'auprc': average_precision_score}


def summarize(point, boot):
    p = min(1.0, 2 * min(((boot <= 0).sum() + 1) / (len(boot) + 1), ((boot >= 0).sum() + 1) / (len(boot) + 1)))
    return dict(value=point, ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5), p_two_sided=p)


allc = []
for h in [int(x) for x in a.horizons.split(',')]:
    o = pd.read_csv(D / f'oof_h{h}.csv')
    models = sorted({c.split('|')[0] for c in o.columns if '|' in c})
    for n in models:
        assert f'{n}|{a.base}' in o.columns and f'{n}|{a.full}' in o.columns, f'{n}: {a.base}·{a.full} 조건의 예측값이 없음'
    y = o.label.values; subj = o.subject_id.values
    P = {(n, c): o[f'{n}|{c}'].values for n in models for c in (a.base, a.full)}
    order = np.argsort(subj, kind='stable'); s = subj[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]; ends = np.r_[starts[1:], len(s)]
    groups = [order[i:j] for i, j in zip(starts, ends)]; n_pat = len(groups)
    print(f'[시계 {h}h] 시각 {len(y):,} (양성 {int(y.sum()):,}), 체류 {o.stay_id.nunique():,}, 환자 {n_pat:,}, 모델 {models}', flush=True)
    keys = [(n, c, k) for n in models for c in (a.base, a.full) for k in METRICS]
    point = {(n, c, k): METRICS[k](y, P[(n, c)]) for n, c, k in keys}
    rng = np.random.default_rng(42); boot = {k: [] for k in keys}
    for _ in range(a.B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, n_pat, n_pat)]); yy = y[idx]
        if yy.min() == yy.max():
            continue
        for n, c, k in keys:
            boot[(n, c, k)].append(METRICS[k](yy, P[(n, c)][idx]))
    boot = {k: np.asarray(v) for k, v in boot.items()}
    pd.DataFrame([dict(horizon=h, model=n, condition=c, metric=k, value=point[(n, c, k)], ci_low=np.percentile(boot[(n, c, k)], 2.5),
                       ci_high=np.percentile(boot[(n, c, k)], 97.5)) for n, c, k in keys]).to_csv(OUT / f'values_h{h}.csv', index=False)
    rows = []
    for k in METRICS:
        g = {n: (point[(n, a.full, k)] - point[(n, a.base, k)], boot[(n, a.full, k)] - boot[(n, a.base, k)]) for n in models}
        for n in models:
            rows.append(dict(horizon=h, type='gain', model_a=n, model_b='', metric=k, **summarize(*g[n])))
        for n1, n2 in combinations(models, 2):
            rows.append(dict(horizon=h, type='gain_diff', model_a=n1, model_b=n2, metric=k, **summarize(g[n1][0] - g[n2][0], g[n1][1] - g[n2][1])))
    c = pd.DataFrame(rows); c['n_times'] = len(y); c['n_pos_times'] = int(y.sum()); c['n_patients'] = n_pat
    c.to_csv(OUT / f'contrasts_h{h}.csv', index=False); allc.append(c)
    print(c[c.type == 'gain'].round(4).to_string(index=False), flush=True)

S = pd.concat(allc, ignore_index=True)
prim = S.type == 'gain'
p = S.loc[prim, 'p_two_sided'].values; od = np.argsort(p); adj = np.empty(len(p)); run = 0.0
for rank, i in enumerate(od):
    run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
S['p_holm'] = np.nan; S.loc[prim, 'p_holm'] = adj
S.to_csv(OUT / 'summary.csv', index=False)
print('저장:', OUT / 'summary.csv')
