"""
분석 02_bootstrap_multimodel: 여러 모델을 함께 넣는 환자 단위 군집 부트스트랩 (01_bootstrap을 여러 모델용으로 확장)
실행 위치: 저장소 루트.
    python 02_bootstrap_multimodel.py <출력 폴더> <특징 파일 틀> <코호트 파일 틀> <시계(쉼표)> 이름=OOF폴더 [이름=OOF폴더 ...]
           [--subset 체류목록.csv] [--base x] [--full x_m_dt]

아키텍처별 향상과 아키텍처 간 향상 차이를
같은 환자 재표집으로 구한 신뢰구간으로 제시한다.

방법 (01_bootstrap과 같은 재표집·p 정의)
    각 모델의 oof_probs_h{h}.csv(행 순서 = 특징 파일 순서, 열에 base·full 조건)를 읽고 subject_id를 붙인다.
    재표본마다 환자를 중복 허용으로 환자 수만큼 뽑고 뽑힌 환자의 모든 표본을 넣는다. 모든 모델에 같은 재표본을 쓴다.
    B = 10,000, 시드 42. 백분위 95% CI, 양측 p = min(1, 2·min((r_le+1)/(B+1), (r_ge+1)/(B+1))).
    계산하는 값
        value     : 모델·조건별 AUROC, AUPRC
        gain      : 모델별 향상 (full − base)                      ← 주요 비교. 모델 × 시계 × 지표 전체에 Holm 보정
        gain_diff : 모델 쌍의 향상 차이 (모델 a의 향상 − 모델 b의 향상)
        full_diff : full 조건에서의 모델 쌍 성능 차이
    --subset: stay_id 열이 있는 CSV. 그 체류의 표본만 남겨 같은 계산을 한다(민감도 분석. 예측값은 다시 만들지 않음).
출력: <출력 폴더>/values_h{h}.csv, contrasts_h{h}.csv, summary.csv
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('feat'); ap.add_argument('coh'); ap.add_argument('horizons'); ap.add_argument('models', nargs='+')
ap.add_argument('--subset', default=None); ap.add_argument('--base', default='x'); ap.add_argument('--full', default='x_m_dt')
ap.add_argument('--B', type=int, default=10000)
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
MODELS = dict(m.split('=', 1) for m in a.models)
B, SEED = a.B, 42
METRICS = {'auroc': roc_auc_score, 'auprc': average_precision_score}
keep_stays = set(pd.read_csv(a.subset).stay_id) if a.subset else None


def summarize(point, boot):
    boot = np.asarray(boot)
    p = min(1.0, 2 * min(((boot <= 0).sum() + 1) / (len(boot) + 1), ((boot >= 0).sum() + 1) / (len(boot) + 1)))
    return dict(value=point, ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5), p_two_sided=p)


allc = []
for h in [int(x) for x in a.horizons.split(',')]:
    f = pd.read_csv(a.feat.format(h=h), usecols=['stay_id', 'label'])
    f = f.merge(pd.read_csv(a.coh.format(h=h), usecols=['stay_id', 'subject_id']), on='stay_id', how='left', validate='one_to_one')
    P = {}
    for name, d in MODELS.items():
        o = pd.read_csv(Path(d) / f'oof_probs_h{h}.csv')
        assert len(o) == len(f) and (o.label.values == f.label.values).all(), f'{name} h{h}: OOF와 특징 파일의 행이 맞지 않음'
        P[name] = {a.base: o[a.base].values, a.full: o[a.full].values}
    keep = f.stay_id.isin(keep_stays).values if keep_stays is not None else np.ones(len(f), bool)
    y = f.label.values[keep]; subj = f.subject_id.values[keep]
    P = {n: {c: v[keep] for c, v in d.items()} for n, d in P.items()}
    order = np.argsort(subj, kind='stable'); s = subj[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]; ends = np.r_[starts[1:], len(s)]
    groups = [order[i:j] for i, j in zip(starts, ends)]; n_pat = len(groups)
    print(f'[시계 {h}h] 표본 {len(y):,} (양성 {int(y.sum()):,}), 환자 {n_pat:,}, 모델 {list(MODELS)}', flush=True)

    keys = [(n, c, m) for n in MODELS for c in (a.base, a.full) for m in METRICS]
    point = {(n, c, m): METRICS[m](y, P[n][c]) for n, c, m in keys}
    rng = np.random.default_rng(SEED); boot = {k: [] for k in keys}
    for _ in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, n_pat, n_pat)]); yy = y[idx]
        if yy.min() == yy.max():
            continue
        for n, c, m in keys:
            boot[(n, c, m)].append(METRICS[m](yy, P[n][c][idx]))
    boot = {k: np.asarray(v) for k, v in boot.items()}

    vals = [dict(horizon=h, model=n, condition=c, metric=m, value=point[(n, c, m)], ci_low=np.percentile(boot[(n, c, m)], 2.5),
                 ci_high=np.percentile(boot[(n, c, m)], 97.5)) for n, c, m in keys]
    pd.DataFrame(vals).to_csv(OUT / f'values_h{h}.csv', index=False)
    rows = []
    for m in METRICS:
        g = {n: (point[(n, a.full, m)] - point[(n, a.base, m)], boot[(n, a.full, m)] - boot[(n, a.base, m)]) for n in MODELS}
        for n in MODELS:
            rows.append(dict(horizon=h, type='gain', model_a=n, model_b='', metric=m, **summarize(*g[n])))
        for n1, n2 in combinations(MODELS, 2):
            rows.append(dict(horizon=h, type='gain_diff', model_a=n1, model_b=n2, metric=m, **summarize(g[n1][0] - g[n2][0], g[n1][1] - g[n2][1])))
            rows.append(dict(horizon=h, type='full_diff', model_a=n1, model_b=n2, metric=m,
                             **summarize(point[(n1, a.full, m)] - point[(n2, a.full, m)], boot[(n1, a.full, m)] - boot[(n2, a.full, m)])))
    c = pd.DataFrame(rows); c['n'] = len(y); c['n_pos'] = int(y.sum()); c['n_patients'] = n_pat
    c.to_csv(OUT / f'contrasts_h{h}.csv', index=False); allc.append(c)
    print(c[c.type == 'gain'].round(4).to_string(index=False), flush=True)

S = pd.concat(allc, ignore_index=True)
prim = S.type == 'gain'                                   # Holm: 모델별 향상 전체(모델 × 시계 × 지표)
p = S.loc[prim, 'p_two_sided'].values; o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
for rank, i in enumerate(o):
    run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
S['p_holm'] = np.nan; S.loc[prim, 'p_holm'] = adj
S.to_csv(OUT / 'summary.csv', index=False)
print('저장:', OUT / 'summary.csv')
