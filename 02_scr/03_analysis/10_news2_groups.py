"""
10_news2_groups: 예측 시점의 NEWS2 점수로 나눈 위험군의 구성 - 중간안 B 6시간 표본 (재학습 없음)
실행 위치: 저장소 루트.  python 02_scr/03_analysis/10_news2_groups.py

3단계 위험군 기준으로 NICE NG253의 NEWS2 구간(7 이상 고, 5–6 중, 1–4 저, 0 초저)을 쓴다.
이 스크립트는 그 기준이 우리 자료에서 계산되는지와 군의 구성(표본 수, 쇼크 비율)만 본다. 군별 SHAP 기여도는 계산하지 않는다(기준을 정하기 전).

NEWS2(RCP 2017) 일곱 항목과 여기서 쓴 값
  호흡수, SpO2(척도 1), 수축기 혈압, 맥박, 체온: 입력 윈도우 12시간 안의 마지막 측정값(features의 _val, _meas = 1인 마지막 구간).
      윈도우 안에 측정이 없으면 그 항목은 0점으로 둔다(가정).
  산소 투여: 윈도우 안 마지막 FiO2 측정값이 21%보다 크거나, 윈도우 안에 기계환기 기록이 있으면 2점(가정. NEWS2의 "air or oxygen").
  의식: 윈도우 안에서 세 항목(눈·언어·운동)이 같은 시각에 모두 기록된 마지막 GCS가 15 미만이면 3점(가정. NEWS2의 ACVPU를 GCS로 대신함.
      기관 삽관으로 언어 반응이 1점인 경우도 15 미만이 된다). 기록이 없으면 0점.
  SpO2 척도 2(고탄산혈증 환자용)는 쓰지 않는다.
출력: 03_result/review_midB/news2_check/composition.csv, news2_scores.csv(stay_id, 항목 점수, 합계, 구간)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf8')
D = '01_data/23_model_input_midB'
P = '01_data/01_processed_files'
OUT = Path('03_result/review_midB/news2_check'); OUT.mkdir(parents=True, exist_ok=True)
T = 12
co = pd.read_csv(f'{D}/cohort_horizon_6h_midB.csv', usecols=['stay_id', 'label', 'input_start', 'input_end'])
VARS = ['RR', 'SpO2', 'SBP', 'HR', 'Temp', 'FiO2']
cols = ['stay_id', 'label'] + [f'{v}_t{t:02d}_{s}' for v in VARS for t in range(T) for s in ('val', 'meas')]
f = pd.read_csv(f'{D}/features_4ch_horizon_6h_midB.csv', usecols=cols)
assert (f.stay_id.to_numpy() == co.stay_id.to_numpy()).all() and (f.label.to_numpy() == co.label.to_numpy()).all()


def last(v):
    val = f[[f'{v}_t{t:02d}_val' for t in range(T)]].to_numpy(float)
    ms = f[[f'{v}_t{t:02d}_meas' for t in range(T)]].to_numpy() == 1
    idx = np.where(ms.any(1), T - 1 - ms[:, ::-1].argmax(1), -1)
    out = np.where(idx >= 0, val[np.arange(len(f)), np.maximum(idx, 0)], np.nan)
    return out


x = {v: last(v) for v in VARS}
for v in VARS:
    print(f'{v}: 윈도우 안 측정 있음 {100 * np.isfinite(x[v]).mean():.1f}%, 중앙값 {np.nanmedian(x[v]):.1f}, 5–95% {np.nanpercentile(x[v], 5):.1f}–{np.nanpercentile(x[v], 95):.1f}')
fio2 = x['FiO2'] * (100 if np.nanmedian(x['FiO2']) <= 1 else 1)
if np.nanmedian(x['Temp']) > 50:                                           # 체온이 화씨로 기록되어 있으면 섭씨로 바꾼다
    x['Temp'] = (x['Temp'] - 32) * 5 / 9
    print(f'체온을 섭씨로 변환: 중앙값 {np.nanmedian(x["Temp"]):.1f}')


def band(v, edges, pts):
    """edges 오름차순 경계(이하), pts 길이 = len(edges) + 1. 결측은 0점."""
    s = np.zeros(len(v))
    ok = np.isfinite(v)
    s[ok] = np.array(pts)[np.searchsorted(edges, v[ok], side='left')]
    return s


sc = pd.DataFrame({'stay_id': co.stay_id, 'label': co.label})
sc['rr'] = band(x['RR'], [8, 11, 20, 24], [3, 1, 0, 2, 3])                 # ≤8:3, 9–11:1, 12–20:0, 21–24:2, ≥25:3
sc['spo2'] = band(x['SpO2'], [91, 93, 95], [3, 2, 1, 0])                   # ≤91:3, 92–93:2, 94–95:1, ≥96:0
sc['sbp'] = band(x['SBP'], [90, 100, 110, 219], [3, 2, 1, 0, 3])           # ≤90:3, 91–100:2, 101–110:1, 111–219:0, ≥220:3
sc['pulse'] = band(x['HR'], [40, 50, 90, 110, 130], [3, 1, 0, 1, 2, 3])    # ≤40:3, 41–50:1, 51–90:0, 91–110:1, 111–130:2, ≥131:3
sc['temp'] = band(x['Temp'], [35.0, 36.0, 38.0, 39.0], [3, 1, 0, 1, 2])    # ≤35.0:3, 35.1–36.0:1, 36.1–38.0:0, 38.1–39.0:1, ≥39.1:2

# 기계환기: 윈도우 안 기록
mv = pd.read_csv(f'{P}/mechvent.csv', sep='|')
mv = mv[(mv.mechvent == 1) & mv.stay_id.isin(co.stay_id)].merge(co[['stay_id', 'input_start', 'input_end']], on='stay_id')
vent = set(mv[(mv.charttime >= mv.input_start) & (mv.charttime <= mv.input_end)].stay_id)
sc['vent'] = sc.stay_id.isin(vent).astype(int)
sc['oxygen'] = 2 * ((np.nan_to_num(fio2, nan=21) > 21) | (sc.vent == 1)).astype(int)

# GCS: 윈도우 안에서 세 항목이 같은 시각에 모두 기록된 마지막 값
ids = set(co.stay_id); parts = []
for ch in pd.read_csv(f'{P}/gcs_raw_extract.csv', usecols=['stay_id', 'charttime', 'itemid', 'valuenum'], chunksize=2_000_000):
    parts.append(ch[ch.stay_id.isin(ids) & ch.itemid.isin([220739, 223900, 223901])])
g = pd.concat(parts)
g['ts'] = (pd.to_datetime(g.charttime) - pd.Timestamp('1970-01-01')).dt.total_seconds()
g = g.merge(co[['stay_id', 'input_start', 'input_end']], on='stay_id')
g = g[(g.ts >= g.input_start) & (g.ts <= g.input_end)]
tot = g.pivot_table(index=['stay_id', 'ts'], columns='itemid', values='valuenum', aggfunc='last').dropna()
tot['gcs'] = tot.sum(1)
lastg = tot.reset_index().sort_values('ts').groupby('stay_id').gcs.last()
sc['gcs'] = sc.stay_id.map(lastg)
sc['conscious'] = 3 * (sc.gcs < 15).astype(int)
print(f'기계환기 {100 * sc.vent.mean():.1f}%, 산소 투여 {100 * (sc.oxygen > 0).mean():.1f}%, GCS 기록 있음 {100 * sc.gcs.notna().mean():.1f}%, GCS < 15 {100 * (sc.gcs < 15).mean():.1f}%')

comp = ['rr', 'spo2', 'oxygen', 'sbp', 'pulse', 'conscious', 'temp']
sc['news2'] = sc[comp].sum(1)
sc['band'] = np.select([sc.news2 >= 7, sc.news2 >= 5, sc.news2 >= 1], ['high', 'medium', 'low'], 'very_low')
sc.to_csv(OUT / 'news2_scores.csv', index=False)
y = sc.label.to_numpy()
rows = []
for b in ['very_low', 'low', 'medium', 'high']:
    m = (sc.band == b).to_numpy()
    rows.append(dict(band=b, n=int(m.sum()), pct=100 * m.mean(), shock=int(y[m].sum()), shock_rate_pct=100 * y[m].mean() if m.any() else np.nan,
                     shock_share_pct=100 * y[m].sum() / y.sum()))
res = pd.DataFrame(rows)
res.to_csv(OUT / 'composition.csv', index=False, encoding='utf-8-sig')
print(res.round(2).to_string(index=False))
print(f'표본 {len(sc):,}, 쇼크 {int(y.sum())}, NEWS2 중앙값 {sc.news2.median():.0f} (IQR {sc.news2.quantile(.25):.0f}–{sc.news2.quantile(.75):.0f}), NEWS2 단독 AUROC {roc_auc_score(y, sc.news2):.3f}')
oof = pd.read_csv('03_result/review_midB/midB_lstm_stable/oof_probs_h6.csv')
assert (oof.label.to_numpy() == y).all()
print('NEWS2 구간별 모델 예측 확률의 중앙값:', sc.assign(p=oof.x_m_dt).groupby('band').p.median().round(4).to_dict())
print('NEWS2와 모델 예측 확률의 Spearman 상관:', round(sc.news2.corr(oof.x_m_dt, method='spearman'), 3))
