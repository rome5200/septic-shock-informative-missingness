"""
11_shap_by_news2: 중간안 B SHAP 채널 기여도를 NEWS2 위험군 3군으로 집계 (재학습 없음)
실행 위치: 저장소 루트.  python 02_scr/03_analysis/11_shap_by_news2.py

위험군: 10_news2_groups의 예측 시점 NEWS2 점수(news2_scores.csv)를 NICE NG253 권고 1.6.2의 구간으로 나누되, 고·중·저 3군에 맞추려고
        초저(0점)와 저(1–4점)를 합쳐 저위험(0–4점)으로 둔다. 중위험 5–6점, 고위험 7점 이상.
        경계는 우리 자료가 아니라 지침이 정한 값이다.
출력: 03_result/review_midB/shap_lstm_h6/riskgroup_news2/ channel_share_ci.csv, composition.csv, crosstab_prob_tertile.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf8')
R = Path('03_result/review_midB/shap_lstm_h6')
OUT = R / 'riskgroup_news2'
OUT.mkdir(exist_ok=True)
D = '01_data/23_model_input_midB'
B = 10000
ORDER = ['low', 'medium', 'high']
z = np.load(R / 'shap_values_h6_x_m_dt.npz', allow_pickle=True)
V = len(z['variables'])
a = np.abs(z['shap_values'])
ch = np.stack([a[:, :, k * V:(k + 1) * V].sum(axis=(1, 2)) for k in range(3)], axis=1)      # 열 순서 [val | meas | tslm]
share = 100 * ch / ch.sum(1, keepdims=True)
share = np.column_stack([share, share[:, 1] + share[:, 2]])                                  # x, m, dt, m+dt
names = ['x', 'm', 'dt', 'm_plus_dt']
f = pd.read_csv(f'{D}/features_4ch_horizon_6h_midB.csv', usecols=['stay_id', 'label'])
f = f.merge(pd.read_csv(f'{D}/cohort_horizon_6h_midB.csv', usecols=['stay_id', 'subject_id']), on='stay_id', how='left', validate='one_to_one')
y_all = f.label.to_numpy()
assert (y_all[z['row_idx']] == z['label']).all()
_, pat = np.unique(f.subject_id.to_numpy()[z['row_idx']], return_inverse=True)
n_pat = pat.max() + 1

sc = pd.read_csv('03_result/review_midB/news2_check/news2_scores.csv')
assert (sc.stay_id.to_numpy() == f.stay_id.to_numpy()).all() and (sc.label.to_numpy() == y_all).all()
news = sc.news2.to_numpy()
g_all = np.where(news >= 7, 'high', np.where(news >= 5, 'medium', 'low'))
assert ((sc.band.isin(['very_low', 'low']).to_numpy()) == (g_all == 'low')).all()             # 10_news2_groups 구간과 대조
risk = g_all[z['row_idx']]
op = z['oof_probs']
pi = y_all.mean()
q1, q2 = np.quantile(op, [1 / 3, 2 / 3])
pt_all = np.where(op < q1, 'low', np.where(op < q2, 'mid', 'high'))

comp = []
for g, (lo_s, hi_s) in zip(ORDER, [(0, 4), (5, 6), (7, None)]):
    ma, ms = g_all == g, risk == g
    comp.append(dict(risk_group=g, news2_range=f'{lo_s}–{hi_s}' if hi_s is not None else f'{lo_s} 이상', n_all=int(ma.sum()), pos_all=int(y_all[ma].sum()),
                     rate_all_pct=100 * y_all[ma].mean(), ratio_to_prevalence=y_all[ma].mean() / pi, pos_share_pct=100 * y_all[ma].sum() / y_all.sum(),
                     median_prob=np.median(op[ma]), n_shap=int(ms.sum()), pos_shap=int(z['label'][ms].sum())))
comp = pd.DataFrame(comp)
comp.to_csv(OUT / 'composition.csv', index=False, encoding='utf-8-sig')
print(comp.round(4).to_string(index=False), flush=True)
ct = pd.crosstab(pd.Series(g_all, name='news2_group'), pd.Series(pt_all, name='prob_tertile')).reindex(index=ORDER, columns=['low', 'mid', 'high'])
ct.to_csv(OUT / 'crosstab_prob_tertile.csv', encoding='utf-8-sig')
print(ct.to_string(), flush=True)

masks = [(risk == g).astype(float) for g in ORDER]
rng = np.random.default_rng(42)
boot = np.empty((B, 3, 4))
for b in range(B):
    w = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)[pat].astype(float)
    for k, mk in enumerate(masks):
        wk = w * mk
        boot[b, k] = (wk[:, None] * share).sum(0) / wk.sum()
mean = np.array([[share[risk == g][:, j].mean() for j in range(4)] for g in ORDER])
lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
rows = []
for k, g in enumerate(ORDER):
    for j, c in enumerate(names):
        rows.append(dict(grouping='news2', risk_group=g, n=int((risk == g).sum()), n_pos=int(z['label'][risk == g].sum()), channel=c,
                         mean=mean[k, j], ci_low=lo[k, j], ci_high=hi[k, j]))
for (hi_k, lo_k) in ((2, 0), (1, 0), (2, 1)):
    dd = boot[:, hi_k] - boot[:, lo_k]
    for j, c in enumerate(names):
        rows.append(dict(grouping='news2', risk_group=f'{ORDER[hi_k]} - {ORDER[lo_k]}', n=np.nan, n_pos=np.nan, channel=c, mean=mean[hi_k, j] - mean[lo_k, j],
                         ci_low=np.percentile(dd[:, j], 2.5), ci_high=np.percentile(dd[:, j], 97.5)))
res = pd.DataFrame(rows)
res.to_csv(OUT / 'channel_share_ci.csv', index=False, encoding='utf-8-sig')
print(res.round(2).to_string(index=False), flush=True)
