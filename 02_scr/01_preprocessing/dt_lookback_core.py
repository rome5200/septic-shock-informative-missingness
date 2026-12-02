"""
Δt 소급판 특징 (소급 범위: ICU 입실 이후 전체)
실행 위치: 저장소 루트. 입력은 읽기만 하고 출력은 01_data/12_model_input_v3_dtlookback/에 새로 쓴다.

현재 정의: tslm = 창 안 마지막 측정 구간부터 지난 구간 수, 창 안에서 그 구간까지 측정이 없으면 13 (= T + 1).
소급 정의(이 스크립트): 창 안 첫 측정 전 구간(창 안에 측정이 없으면 12개 구간 모두)의 tslm만 바꾼다.
    ICU 입실 이후 ~ 창 시작 전의 마지막 측정이 있으면: 그 측정이 놓이는 구간부터 지난 구간 수
        (창과 같은 1 h 격자를 과거로 연장: b = floor((측정 시각 − input_start) / 3600) ≤ −1, tslm = t − b)
    입실 후 측정이 한 번도 없으면: 입실 시각이 놓이는 구간부터 지난 구간 수 (= 입실 후 경과 시간)
    입실 전 기록은 쓰지 않는다. 창 안 첫 측정 이후 구간의 tslm, 그리고 val·meas·freq는 그대로 둔다.
현재 정의는 주 분석으로 유지하고, 이 특징은 dt·x_dt·x_m_dt 조건의 비교 학습에만 쓴다.

입력: 01_data/11_model_input_v3_final/{cohort,features_4ch}_horizon_{h}h_v3f_A.csv, 01_data/01_processed_files/{chartevents,labs_ce,labs_le}.csv
환경변수(2026-11-14 추가, 기본값은 원래 경로): IN_DIR, OUT_DIR, SUFFIX(입력 파일 이름 끝, 맞춤 코호트는 _tm)
출력: 01_data/12_model_input_v3_dtlookback/features_4ch_horizon_{h}h_v3f_A_dtlb.csv (열·행 순서는 입력과 같고 tslm 열만 다름),
      dt_lookback_summary.csv (시계·변수별: 창 안 측정이 없는 표본 수, 그중 입실 후 이전 측정이 있는 비율, 소급 Δt 분위수)
"""
import os

import numpy as np
import pandas as pd

PF = '01_data/01_processed_files'
IN = os.environ.get('IN_DIR', '01_data/11_model_input_v3_final')
OUT = os.environ.get('OUT_DIR', '01_data/12_model_input_v3_dtlookback')
SUF = os.environ.get('SUFFIX', '')   # 2026-11-14 추가: 맞춤 코호트는 SUFFIX=_tm (입력 *_v3f_A_tm.csv → 출력 *_v3f_A_tm_dtlb.csv)
os.makedirs(OUT, exist_ok=True)
H, T = 3600, 12
FEATURE_DEF = {'HR': [220045], 'SBP': [220179, 225309], 'DBP': [220180, 225310], 'MAP': [220052, 220181, 225312], 'RR': [220210, 224690],
               'SpO2': [220277], 'Temp': [223761, 223762], 'FiO2': [223835], 'PaO2': [220224], 'Hemoglobin': [220228, 51222],
               'Lactate': [50813, 52442], 'Creatinine': [50912], 'Platelet': [51265], 'WBC': [51301], 'Bilirubin': [50885], 'BUN': [51006],
               'Sodium': [50983], 'Potassium': [50971], 'Glucose': [50931, 220621], 'pH': [50820], 'Bicarbonate': [50882]}
I2F = {i: k for k, ids in FEATURE_DEF.items() for i in ids}
FEATS = list(FEATURE_DEF)

coh = {h: pd.read_csv(f'{IN}/cohort_horizon_{h}h_v3f_A{SUF}.csv') for h in (6, 12, 24)}
STAYS = set().union(*[set(c.stay_id) for c in coh.values()])

ev = []
for f, ren in [('chartevents.csv', {}), ('labs_ce.csv', {}), ('labs_le.csv', {'timestp': 'charttime'})]:
    cols = ['stay_id', 'timestp' if ren else 'charttime', 'itemid', 'valuenum']
    for ch in pd.read_csv(f'{PF}/{f}', sep='|', usecols=cols, chunksize=5_000_000):
        ch = ch.rename(columns=ren)
        ch = ch[ch.itemid.isin(I2F) & ch.stay_id.isin(STAYS)].dropna(subset=['valuenum'])
        ev.append(pd.DataFrame({'stay_id': ch.stay_id.values, 'charttime': ch.charttime.values, 'feature': ch.itemid.map(I2F).values}))
ev = pd.concat(ev, ignore_index=True)
print(f'사건 {len(ev):,}행 (체류 {ev.stay_id.nunique():,})', flush=True)

summ = []
for h, c in coh.items():
    f = pd.read_csv(f'{IN}/features_4ch_horizon_{h}h_v3f_A{SUF}.csv')
    assert (f.stay_id.values == c.stay_id.values).all()
    c = c.reset_index(drop=True); c['row_id'] = c.index
    m = c[['row_id', 'stay_id', 'intime_ts', 'input_start']].merge(ev, on='stay_id', how='inner')
    m = m[(m.charttime >= m.intime_ts) & (m.charttime < m.input_start)]
    last = m.groupby(['row_id', 'feature']).charttime.max().unstack('feature').reindex(index=c.row_id, columns=FEATS)
    b_meas = np.floor((last.values - c.input_start.values[:, None]) / H)            # 입실 후 창 전 마지막 측정의 구간 번호(≤ −1), 없으면 NaN
    b_adm = np.floor((c.intime_ts.values - c.input_start.values) / H)[:, None]      # 입실 시각의 구간 번호(≤ 0)
    b_pre = np.where(np.isnan(b_meas), b_adm, b_meas)
    assert (b_meas[~np.isnan(b_meas)] <= -1).all() and (b_adm <= 0).all()
    for j, ft in enumerate(FEATS):
        mcols = [f'{ft}_t{t:02d}_meas' for t in range(T)]; dcols = [f'{ft}_t{t:02d}_tslm' for t in range(T)]
        meas = f[mcols].values; old = f[dcols].values
        first = np.where(meas.any(axis=1), meas.argmax(axis=1), T)                   # 창 안 첫 측정 구간 (없으면 12)
        tt = np.arange(T)[None, :]
        before = tt < first[:, None]
        assert (old[before] == T + 1).all()                                          # 바꾸는 칸은 현재 정의에서 모두 13
        new = np.where(before, tt - b_pre[:, [j]], old).astype(int)
        assert (new[before] >= 1).all() or (b_pre[:, j] == 0).any()
        f[dcols] = new
        none = first == T
        lb = new[none, T - 1]                                                        # 창 안 측정이 없는 표본의 마지막 구간 Δt
        summ.append(dict(horizon=h, variable=ft, n=len(f), n_no_meas_in_window=int(none.sum()),
                         frac_prior_meas_since_adm=float((~np.isnan(b_meas[none, j])).mean()) if none.any() else np.nan,
                         dt_last_bin_median=float(np.median(lb)) if none.any() else np.nan,
                         dt_last_bin_p90=float(np.percentile(lb, 90)) if none.any() else np.nan,
                         dt_max=int(new.max())))
    f.to_csv(f'{OUT}/features_4ch_horizon_{h}h_v3f_A{SUF}_dtlb.csv', index=False)
    print(f'[시계 {h}h] 표본 {len(f):,}, 저장 완료', flush=True)
S = pd.DataFrame(summ); S.to_csv(f'{OUT}/dt_lookback_summary.csv', index=False)
print(S[S.horizon == 6].round(3).to_string(index=False))
