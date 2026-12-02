"""
baseline_core: 기저 특성 표 - 경과 시간 맞춤 코호트 A, 시계별 양성 대 음성
실행 위치: 저장소 루트. 재학습 없음, 입력은 읽기만 한다. 표본 단위 = 체류(시계마다 체류당 표본 1개, 한 환자가 여러 체류를 가질 수 있음).

변수와 출처
  첫 ICU 종류 : 01_processed_files/icustays.csv first_careunit
  예측 시점의 ICU 입실 후 경과 시간, 감염의심 시점(τinf) 기준 시간 : 코호트 파일 prediction_time − intime_ts, − onset_time
  입력 창(12시간) 안 기계 환기 기록 : 01_processed_files/mechvent.csv (input_start ≤ charttime < input_end, mechvent = 1)
요약: 연속형 중앙값 [IQR] + Mann-Whitney U, 범주형 n (%) + 카이제곱(기대 빈도 < 5 칸이 있으면 Fisher, 2 × 2일 때만),
      표준화 평균 차이(SMD, 연속형은 평균·SD, 범주형은 범주별 비율).
출력: 03_result/review_admit_matched/baseline_table/ baseline_long.csv, baseline_table.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding='utf8')
D = '01_data/14_model_input_v3_admitmatched'
PF = '01_data/01_processed_files'
OUT = Path('03_result/review_admit_matched/baseline_table')
OUT.mkdir(parents=True, exist_ok=True)
H = 3600
UNIT = {'Medical Intensive Care Unit (MICU)': 'MICU', 'Surgical Intensive Care Unit (SICU)': 'SICU',
        'Medical/Surgical Intensive Care Unit (MICU/SICU)': 'MICU/SICU', 'Cardiac Vascular Intensive Care Unit (CVICU)': 'CVICU',
        'Coronary Care Unit (CCU)': 'CCU', 'Trauma SICU (TSICU)': 'TSICU', 'Neuro Surgical Intensive Care Unit (Neuro SICU)': 'Neuro',
        'Neuro Intermediate': 'Neuro', 'Neuro Stepdown': 'Neuro'}

dm = pd.read_csv(f'{PF}/demog.csv', sep='|', usecols=['stay_id', 'age', 'gender', 'charlson_comorbidity_index', 'morta_hosp', 'los'])
icu = pd.read_csv(f'{PF}/icustays.csv', sep='|', usecols=['stay_id', 'first_careunit'])
mv = pd.read_csv(f'{PF}/mechvent.csv', sep='|')
mv = mv[mv.mechvent == 1]


def smd_cont(a, b):
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else 0.0


def smd_bin(p1, p0):
    s = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    return (p1 - p0) / s if s > 0 else 0.0


def main():
    rows = []
    for h in (6, 12, 24):
        c = pd.read_csv(f'{D}/cohort_horizon_{h}h_v3f_A_tm.csv')
        n0 = len(c)
        c = c.merge(dm, on='stay_id', how='left', validate='one_to_one').merge(icu, on='stay_id', how='left', validate='one_to_one')
        assert len(c) == n0 and c[['age', 'gender', 'first_careunit']].notna().all().all()
        c['male'] = (c.gender == 1).astype(int)
        c['icu_type'] = c.first_careunit.map(UNIT).fillna('Other')
        c['elapsed_icu_h'] = (c.prediction_time - c.intime_ts) / H
        c['from_tinf_h'] = (c.prediction_time - c.onset_time) / H
        m = mv.merge(c[['stay_id', 'input_start', 'input_end']], on='stay_id')
        vent = set(m.loc[(m.charttime >= m.input_start) & (m.charttime < m.input_end), 'stay_id'])
        c['mechvent_window'] = c.stay_id.isin(vent).astype(int)
        pos, neg = c[c.label == 1], c[c.label == 0]
        base = dict(horizon=h, n_pos=len(pos), n_neg=len(neg), patients_pos=pos.subject_id.nunique(), patients_neg=neg.subject_id.nunique())
        for var, name in [('age', 'Age, years'), ('charlson_comorbidity_index', 'Charlson comorbidity index'),
                          ('sofa_score', 'SOFA increase at sepsis onset'), ('elapsed_icu_h', 'Time since ICU admission, h'),
                          ('from_tinf_h', 'Time from suspected infection, h'), ('los', 'ICU length of stay, days')]:
            a, b = pos[var].dropna(), neg[var].dropna()
            q = lambda s: f'{s.median():.1f} [{s.quantile(.25):.1f}, {s.quantile(.75):.1f}]'
            rows.append(dict(base, variable=name, level='', pos=q(a), neg=q(b), p=stats.mannwhitneyu(a, b).pvalue,
                             smd=smd_cont(a, b), missing=int(c[var].isna().sum())))
        for var, name in [('male', 'Male sex'), ('mechvent_window', 'Mechanical ventilation in input window'),
                          ('morta_hosp', 'In-hospital mortality')]:
            t = pd.crosstab(c.label, c[var]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
            p = stats.fisher_exact(t.values)[1] if (stats.contingency.expected_freq(t.values) < 5).any() else stats.chi2_contingency(t.values)[1]
            k1, k0 = int(pos[var].sum()), int(neg[var].sum())
            rows.append(dict(base, variable=name, level='', pos=f'{k1:,} ({100 * k1 / len(pos):.1f})', neg=f'{k0:,} ({100 * k0 / len(neg):.1f})',
                             p=p, smd=smd_bin(k1 / len(pos), k0 / len(neg)), missing=int(c[var].isna().sum())))
        t = pd.crosstab(c.icu_type, c.label).reindex(columns=[0, 1], fill_value=0)
        p = stats.chi2_contingency(t.values)[1]
        order = ['MICU', 'MICU/SICU', 'SICU', 'TSICU', 'CVICU', 'CCU', 'Neuro', 'Other']
        for i, lv in enumerate([u for u in order if u in t.index]):
            k1, k0 = int(t.loc[lv, 1]), int(t.loc[lv, 0])
            rows.append(dict(base, variable='First ICU type', level=lv, pos=f'{k1:,} ({100 * k1 / len(pos):.1f})',
                             neg=f'{k0:,} ({100 * k0 / len(neg):.1f})', p=p if i == 0 else np.nan,
                             smd=smd_bin(k1 / len(pos), k0 / len(neg)), missing=0))
        print(f'h={h}: 양성 {len(pos):,}(환자 {base["patients_pos"]:,}), 음성 {len(neg):,}(환자 {base["patients_neg"]:,}), '
              f'ICU 종류 Other {int((c.icu_type == "Other").sum())}', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'baseline_long.csv', index=False)
    lines = ['# baseline_core 기저 특성 (경과 시간 맞춤 코호트 A, 체류 단위)\n',
             '연속형 중앙값 [IQR], Mann-Whitney U / 범주형 n (%), 카이제곱(2 × 2에서 기대 빈도 < 5면 Fisher). SMD = 양성 − 음성.\n',
             '패혈증 판정 SOFA 증가 = 창 SOFA[τinf −48 ~ +24 h] − 기저 SOFA[τinf −72 ~ −48 h]. 병원 내 사망·ICU 재원 일수는 예측 시점 이후 결과이므로 기술용.\n']
    for h, g in res.groupby('horizon'):
        r0 = g.iloc[0]
        lines.append(f'\n## {h}시간 (양성 {r0.n_pos:,}건·환자 {r0.patients_pos:,}명, 음성 {r0.n_neg:,}건·환자 {r0.patients_neg:,}명)\n')
        t = g.assign(item=np.where(g.level == '', g.variable, 'First ICU type: ' + g.level),
                     p=g.p.map(lambda v: '' if pd.isna(v) else ('<0.001' if v < 0.001 else f'{v:.3f}')),
                     smd=g.smd.map(lambda v: f'{v:.2f}'))[['item', 'pos', 'neg', 'p', 'smd']]
        lines.append(t.rename(columns={'item': '', 'pos': 'Shock', 'neg': 'Non-shock', 'p': 'P', 'smd': 'SMD'}).to_markdown(index=False))
    (OUT / 'baseline_table.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
