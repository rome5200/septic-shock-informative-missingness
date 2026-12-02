"""
09_shap_summary: 중간안 B SHAP 결과 집계 (08_shap 다음에 실행, 재학습 없음)
실행 위치: 저장소 루트.  python 02_scr/03_analysis/09_shap_summary.py

08_shap의 shap_values_h6_x_m_dt.npz에서 채널별 상대적 기여도(표본별 전체 |SHAP| 합에서 각 채널이 차지하는 비율, %)를 위험군별로 구한다.
위험군 두 가지
    rate    : 양성률 배수 기준(예측확률 < 양성률 / 1~3배 / 3배 이상). 주 기준
    tertile : 전체 OOF 예측확률의 3분위. 투고본 3.2절(경계 0.0086, 0.0276)과 같은 정의. 투고본 결과와 견주기 위한 참고용
출력: 03_result/review_midB/shap_lstm_h6/channel_share_ci.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf8')
R = Path('03_result/review_midB/shap_lstm_h6')
D = '01_data/23_model_input_midB'
B = 10000
z = np.load(R / 'shap_values_h6_x_m_dt.npz', allow_pickle=True)
V = len(z['variables'])
a = np.abs(z['shap_values'])
ch = np.stack([a[:, :, k * V:(k + 1) * V].sum(axis=(1, 2)) for k in range(3)], axis=1)      # 열 순서 [val | meas | tslm]
share = 100 * ch / ch.sum(1, keepdims=True)
share = np.column_stack([share, share[:, 1] + share[:, 2]])                                  # x, m, dt, m+dt
names = ['x', 'm', 'dt', 'm_plus_dt']
f = pd.read_csv(f'{D}/features_4ch_horizon_6h_midB.csv', usecols=['stay_id', 'label'])
f = f.merge(pd.read_csv(f'{D}/cohort_horizon_6h_midB.csv', usecols=['stay_id', 'subject_id']), on='stay_id', how='left', validate='one_to_one')
assert (f.label.to_numpy()[z['row_idx']] == z['label']).all()
_, pat = np.unique(f.subject_id.to_numpy()[z['row_idx']], return_inverse=True)
n_pat = pat.max() + 1

ref = pd.read_csv(R / 'channel_share.csv').set_index('risk_group')                           # 08_shap(shap_core)의 값과 대조
chk = max(abs(share[z['risk_group'] == g][:, j].mean() / 100 - ref.loc[g, c]) for g in ['below_rate', '1to3x', 'over3x'] for j, c in enumerate(names))
assert chk < 1e-6
q1, q2 = np.quantile(z['oof_probs'], [1 / 3, 2 / 3])
p = z['probs']
groupings = {'rate': (z['risk_group'], ['below_rate', '1to3x', 'over3x']),
             'tertile': (np.where(p < q1, 'low', np.where(p < q2, 'mid', 'high')), ['low', 'mid', 'high'])}
print(f'표본 {len(p):,}, 환자 {n_pat:,}, 양성률 {float(z["positive_rate"]):.4f}, 3분위 경계 {q1:.4f}, {q2:.4f}, 08_shap 값과 최대 차이 {chk:.1e}', flush=True)

rows = []
for gname, (risk, order) in groupings.items():
    masks = [(risk == g).astype(float) for g in order]
    rng = np.random.default_rng(42)
    boot = np.empty((B, 3, 4))
    for b in range(B):
        w = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)[pat].astype(float)
        for k, mk in enumerate(masks):
            wk = w * mk
            boot[b, k] = (wk[:, None] * share).sum(0) / wk.sum()
    mean = np.array([[share[risk == g][:, j].mean() for j in range(4)] for g in order])
    lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
    for k, g in enumerate(order):
        for j, c in enumerate(names):
            rows.append(dict(grouping=gname, risk_group=g, n=int((risk == g).sum()), n_pos=int(z['label'][risk == g].sum()), channel=c,
                             mean=mean[k, j], ci_low=lo[k, j], ci_high=hi[k, j]))
    dd = boot[:, 2] - boot[:, 0]
    for j, c in enumerate(names):
        rows.append(dict(grouping=gname, risk_group=f'{order[2]} - {order[0]}', n=np.nan, n_pos=np.nan, channel=c, mean=mean[2, j] - mean[0, j],
                         ci_low=np.percentile(dd[:, j], 2.5), ci_high=np.percentile(dd[:, j], 97.5)))
allm = share.mean(0)
for j, c in enumerate(names):
    rows.append(dict(grouping='all', risk_group='all', n=len(p), n_pos=int(z['label'].sum()), channel=c, mean=allm[j], ci_low=np.nan, ci_high=np.nan))
res = pd.DataFrame(rows)
res.to_csv(R / 'channel_share_ci.csv', index=False, encoding='utf-8-sig')
print(res.round(2).to_string(index=False), flush=True)
