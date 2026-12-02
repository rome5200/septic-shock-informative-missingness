"""
18_window_signs: 원고 기저 특성 표에 덧붙인 다섯 행(입력 창 안 징후)의 재현
실행 위치: 저장소 루트. 재학습 없음, 입력은 읽기만 한다.  python 02_scr/03_analysis/18_window_signs.py

이 스크립트가 다섯 행 전체(n (%), p, SMD)를 만든다.
검정과 SMD는 baseline_core의 범주형 규칙을 그대로 쓴다: 2 × 2 카이제곱(기대 빈도 < 5 칸이 있으면 Fisher), smd_bin(양성 − 음성).
6 h 값은 원고 v15 표 5와 대조한다(assert).

입력: 01_data/23_model_input_midB/{cohort,features_4ch}_horizon_{h}h_midB.csv, 01_data/01_processed_files/vaso.csv, baseline_core의 smd_bin
출력: 03_result/review_midB/baseline_table/ window_signs_long.csv, window_signs_table.md
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding='utf8')
spec = importlib.util.spec_from_file_location('baseline_core', '02_scr/03_analysis/baseline_core.py')
baseline_core = importlib.util.module_from_spec(spec); spec.loader.exec_module(baseline_core)   # main()은 실행되지 않음
smd_bin = baseline_core.smd_bin
H = 3600
MB = '01_data/23_model_input_midB'
OUT = Path('03_result/review_midB/baseline_table'); OUT.mkdir(parents=True, exist_ok=True)
ITEMS = [('lactate_measured', '입력 윈도우 안 젖산 측정'), ('lactate_gt2', '입력 윈도우 안 젖산 > 2 mmol/L'),
         ('map_lt65', '입력 윈도우 안 MAP < 65 mmHg'), ('vaso_window', '입력 윈도우 안 승압제 투여'),
         ('vaso_prior', '예측 시점 전에 끝난 승압제 투여 이력')]
# 원고 v15 표 5 (6 h): 쇼크 n, 비쇼크 n, p 표기, SMD 표기
MS = {'lactate_measured': (475, 4257, '< 0.001', '1.04'), 'lactate_gt2': (314, 1167, '< 0.001', '0.98'),
      'map_lt65': (467, 9999, '< 0.001', '0.37'), 'vaso_window': (62, 1128, '< 0.001', '0.13'),
      'vaso_prior': (141, 4626, '0.235', '-0.05')}

v = pd.read_csv('01_data/01_processed_files/vaso.csv', sep='|', usecols=['stay_id', 'starttime', 'endtime'])
vg = {k: (g.starttime.values, g.endtime.values) for k, g in v.groupby('stay_id')}
fmt_p = lambda p: '< 0.001' if p < 0.001 else f'{p:.3f}'
rows = []
for h in [6, 12, 24]:
    c = pd.read_csv(f'{MB}/cohort_horizon_{h}h_midB.csv', usecols=['stay_id', 'label', 'prediction_time'])
    lc = [f'Lactate_t{t:02d}_val' for t in range(12)]; mc = [f'MAP_t{t:02d}_val' for t in range(12)]
    f = pd.read_csv(f'{MB}/features_4ch_horizon_{h}h_midB.csv', usecols=['stay_id', 'label', 'prediction_time'] + lc + mc)
    assert f.stay_id.is_unique and set(f.stay_id) == set(c.stay_id)
    f = f.set_index('stay_id').loc[c.stay_id]
    assert (f.label.values == c.label.values).all() and abs(f.prediction_time.values - c.prediction_time.values).max() < 1e-3
    c['lactate_measured'] = f[lc].notna().any(axis=1).values
    c['lactate_gt2'] = (f[lc] > 2).any(axis=1).values
    c['map_lt65'] = (f[mc] < 65).any(axis=1).values
    prior, win = [], []
    for s, p in zip(c.stay_id.values, c.prediction_time.values):
        a = vg.get(s)
        prior.append(a is not None and bool((a[0] < p).any()))
        win.append(a is not None and bool(((a[0] < p) & (a[1] > p - 12 * H)).any()))
    c['vaso_prior'], c['vaso_window'] = prior, win
    pos, neg = c[c.label == 1], c[c.label == 0]
    for var, name in ITEMS:
        t = pd.crosstab(c.label, c[var].astype(int)).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        p = stats.fisher_exact(t.values)[1] if (stats.contingency.expected_freq(t.values) < 5).any() else stats.chi2_contingency(t.values)[1]
        k1, k0 = int(pos[var].sum()), int(neg[var].sum())
        rows.append(dict(horizon=h, variable=var, item=name, n_pos=len(pos), n_neg=len(neg), k_pos=k1, k_neg=k0,
                         pos=f'{k1:,} ({100 * k1 / len(pos):.1f})', neg=f'{k0:,} ({100 * k0 / len(neg):.1f})',
                         p=p, p_fmt=fmt_p(p), smd=round(smd_bin(k1 / len(pos), k0 / len(neg)), 4)))
L = pd.DataFrame(rows)
L.to_csv(OUT / 'window_signs_long.csv', index=False, encoding='utf-8-sig')

bad = []
for var, (k1, k0, pf, sf) in MS.items():
    r = L[(L.horizon == 6) & (L.variable == var)].iloc[0]
    got = (r.k_pos, r.k_neg, r.p_fmt, f'{r.smd:.2f}')
    if got != (k1, k0, pf, sf):
        bad.append((var, got, (k1, k0, pf, sf)))
lines = ['# 18_window_signs 표 5 추가 행 (중간안 B 주 분석 표본, 체류 단위)\n',
         'n (%), 2 × 2 카이제곱(기대 빈도 < 5면 Fisher), SMD = 양성 − 음성(baseline_core smd_bin).\n',
         f'6시간 값과 원고 v15 표 5의 대조: {"모두 일치" if not bad else "불일치 " + str(bad)}\n']
for h, g in L.groupby('horizon'):
    lines.append(f'\n## {h}시간 (양성 {g.n_pos.iloc[0]:,}건, 음성 {g.n_neg.iloc[0]:,}건)\n')
    lines.append('| | Shock | Non-shock | P | SMD |\n|:--|:--|:--|:--|--:|')   # tabulate 없이 직접 씀
    lines += [f'| {r.item} | {r.pos} | {r.neg} | {r.p_fmt} | {r.smd:.2f} |' for r in g.itertuples()]
(OUT / 'window_signs_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
assert not bad, bad
