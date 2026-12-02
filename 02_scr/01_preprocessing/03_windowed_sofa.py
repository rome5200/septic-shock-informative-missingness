import pandas as pd
import numpy as np

WINDOW_BEFORE_H = 48
WINDOW_AFTER_H = 24
PF_MATCH_TOLERANCE_H = 4  # PaO2 채혈 시각 기준 이 시간 이내 FiO2 세팅을 매칭


def to_unix_seconds(series: pd.Series) -> pd.Series:
    """datetime 문자열 -> unix seconds(int64). pandas 버전에 따라 to_datetime의 내부
    해상도가 ns/us/ms로 달라질 수 있어 astype('int64')//10**9 는 버전에 따라 틀릴 수 있음
    (실제로 pandas 3.0.5에서 datetime64[us]가 기본값이라 1000배 오차가 났음).
    Timestamp 차이를 Timedelta로 나누는 방식은 해상도에 관계없이 항상 정확함."""
    dt = pd.to_datetime(series)
    return ((dt - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')).astype('int64')


def score_in_window(events, onset, value_col, score_func):
    ev = events.merge(onset[['stay_id', 'onset_time']], on='stay_id', how='inner')
    lo = ev['onset_time'] - WINDOW_BEFORE_H * 3600
    hi = ev['onset_time'] + WINDOW_AFTER_H * 3600
    ev = ev[(ev['charttime'] >= lo) & (ev['charttime'] <= hi)]
    ev = ev.copy()
    ev['score'] = ev[value_col].apply(score_func)
    return ev.groupby('stay_id')['score'].max().reset_index().rename(columns={'score': value_col + '_sofa'})


def pf_to_sofa_vent(pf_ratio, vent):
    """공식 SOFA 호흡 기준: PF<200(3점)/<100(4점)은 '호흡 보조(기계환기) 중'일 때만 부여.
    환기 중이 아니면 2점을 상한으로 캡핑 (원본 코드는 이 조건을 전혀 반영하지 않았음)."""
    if pd.isna(pf_ratio):
        return np.nan
    vent_on = (vent == 1)
    if pf_ratio < 100:
        return 4 if vent_on else 2
    if pf_ratio < 200:
        return 3 if vent_on else 2
    if pf_ratio < 300:
        return 2
    if pf_ratio < 400:
        return 1
    return 0


def gcs_to_sofa(x):
    if pd.isna(x): return np.nan
    if x < 6: return 4
    if x < 10: return 3
    if x < 13: return 2
    if x < 15: return 1
    return 0


def bili_to_sofa(x):
    if pd.isna(x): return np.nan
    if x >= 12.0: return 4
    if x >= 6.0: return 3
    if x >= 2.0: return 2
    if x >= 1.2: return 1
    return 0


def crea_to_sofa(x):
    if pd.isna(x): return np.nan
    if x >= 5.0: return 4
    if x >= 3.5: return 3
    if x >= 2.0: return 2
    if x >= 1.2: return 1
    return 0


def uo_rate_to_sofa(rate_ml_24h):
    """공식 SOFA 신장 기준의 소변량 파트: <200mL/24h -> 4점, <500mL/24h -> 3점.
    (0~2점은 소변량 기준이 정의되어 있지 않아 크레아티닌 기준에만 의존)."""
    if pd.isna(rate_ml_24h):
        return np.nan
    if rate_ml_24h < 200:
        return 4
    if rate_ml_24h < 500:
        return 3
    return np.nan  # 500mL/24h 이상이면 이 기준으로는 점수를 주지 않음(크레아티닌 기준에 위임)


def plt_to_sofa(x):
    if pd.isna(x): return np.nan
    if x < 20: return 4
    if x < 50: return 3
    if x < 100: return 2
    if x < 150: return 1
    return 0


def vaso_dose_to_cardio_sofa(vaso: pd.DataFrame) -> pd.Series:
    itemid = vaso['itemid']
    rate = vaso['rate_std']
    score = pd.Series(0.0, index=vaso.index)
    dopa = itemid == 221662
    score[dopa & (rate > 15)] = 4
    score[dopa & (rate > 5) & (rate <= 15)] = 3
    score[dopa & (rate <= 5)] = 2
    epi_norepi = itemid.isin([221289, 221906])
    score[epi_norepi & (rate > 0.1)] = 4
    score[epi_norepi & (rate <= 0.1)] = 3
    other_vaso = itemid.isin([221749, 222315])
    score[other_vaso] = np.maximum(score[other_vaso], 2)
    return score


if __name__ == '__main__':
    onset = pd.read_csv('01_data/02_sepsis_shock/onset.csv', sep='|')

    labs_ce = pd.read_csv('01_data/01_processed_files/labs_ce.csv', sep='|')
    labs_le = pd.read_csv('01_data/01_processed_files/labs_le.csv', sep='|').rename(columns={'timestp': 'charttime'})
    labs_all = pd.concat([labs_ce, labs_le], ignore_index=True)
    del labs_ce, labs_le
    chartevents = pd.read_csv('01_data/01_processed_files/chartevents.csv', sep='|')

    SOFA_ITEMIDS = {
        'pao2': [220224], 'fio2': [223835],
        'gcs_eye': [220739], 'gcs_verbal': [223900], 'gcs_motor': [223901],
        'bilirubin': [50885], 'creatinine': [50912], 'platelets': [51265],
    }

    def get_var(itemids):
        return labs_all[labs_all['itemid'].isin(itemids)].copy()

    def get_var_ce(itemids):
        return chartevents[chartevents['itemid'].isin(itemids)].copy()

    pao2 = get_var(SOFA_ITEMIDS['pao2'])[['stay_id', 'charttime', 'valuenum']].rename(columns={'valuenum': 'pao2'}).sort_values('charttime')
    fio2 = get_var_ce(SOFA_ITEMIDS['fio2'])[['stay_id', 'charttime', 'valuenum']].rename(columns={'valuenum': 'fio2'}).sort_values('charttime')
    fio2['fio2'] = fio2['fio2'].where(fio2['fio2'] <= 1, fio2['fio2'] / 100)
    # PaO2(동맥혈가스, 간헐적)와 FiO2(인공호흡기 세팅, chartevents)는 초 단위로 정확히 겹치는 경우가
    # 거의 없으므로, PaO2 채혈 시각 기준 +-4시간 이내에서 가장 가까운 FiO2 세팅을 매칭한다(exact match X).
    pf = pd.merge_asof(pao2, fio2, on='charttime', by='stay_id', direction='nearest', tolerance=PF_MATCH_TOLERANCE_H * 3600)
    pf = pf.dropna(subset=['fio2'])
    pf['val'] = pf['pao2'] / pf['fio2'].replace(0, np.nan)

    mechvent = pd.read_csv('01_data/01_processed_files/mechvent.csv', sep='|')[['stay_id', 'charttime', 'mechvent']].sort_values('charttime')
    pf = pd.merge_asof(pf.sort_values('charttime'), mechvent, on='charttime', by='stay_id', direction='nearest', tolerance=6 * 3600)
    pf['mechvent'] = pf['mechvent'].fillna(0)
    pf_win = pf.merge(onset[['stay_id', 'onset_time']], on='stay_id', how='inner')
    pf_win = pf_win[(pf_win['charttime'] >= pf_win['onset_time'] - WINDOW_BEFORE_H * 3600) &
                     (pf_win['charttime'] <= pf_win['onset_time'] + WINDOW_AFTER_H * 3600)].copy()
    pf_win['score'] = [pf_to_sofa_vent(v, m) for v, m in zip(pf_win['val'], pf_win['mechvent'])]
    sofa_resp = pf_win.groupby('stay_id')['score'].max().reset_index().rename(columns={'score': 'sofa_resp'})

    gcs_raw = pd.read_csv('01_data/01_processed_files/gcs_raw_extract.csv')
    gcs_raw['charttime'] = to_unix_seconds(gcs_raw['charttime'])
    gcs_eye = gcs_raw[gcs_raw['itemid'] == 220739][['stay_id', 'charttime', 'valuenum']].rename(columns={'valuenum': 'eye'})
    gcs_verbal = gcs_raw[gcs_raw['itemid'] == 223900][['stay_id', 'charttime', 'valuenum']].rename(columns={'valuenum': 'verbal'})
    gcs_motor = gcs_raw[gcs_raw['itemid'] == 223901][['stay_id', 'charttime', 'valuenum']].rename(columns={'valuenum': 'motor'})
    gcs = gcs_eye.merge(gcs_verbal, on=['stay_id', 'charttime'], how='outer').merge(gcs_motor, on=['stay_id', 'charttime'], how='outer')
    gcs['val'] = gcs[['eye', 'verbal', 'motor']].sum(axis=1, min_count=1)
    sofa_neuro = score_in_window(gcs, onset, 'val', gcs_to_sofa).rename(columns={'val_sofa': 'sofa_neuro'})

    map_df = chartevents[chartevents['itemid'].isin([220052, 220181, 225312])][['stay_id', 'charttime', 'valuenum']].copy()
    map_df = map_df[(map_df['valuenum'] >= 20) & (map_df['valuenum'] <= 200)]
    map_df['val'] = (map_df['valuenum'] < 70).astype(float)
    sofa_map = score_in_window(map_df, onset, 'val', lambda x: x).rename(columns={'val_sofa': 'sofa_map'})

    vaso = pd.read_csv('01_data/01_processed_files/vaso.csv', sep='|')
    vaso['cardio_score'] = vaso_dose_to_cardio_sofa(vaso)
    vaso = vaso[['stay_id', 'starttime', 'cardio_score']]

    # Dobutamine(221653)은 vasopressor 추출 파일(vaso.csv)에는 없음(inotrope라 원래 제외됨) -
    # 그러나 공식 SOFA 심혈관 기준에는 dobutamine(용량 무관 2점)이 포함되므로 raw inputevents에서 별도로 가져옴.
    dobu = pd.read_csv('01_data/01_mimic_icu/inputevents.csv', usecols=['stay_id', 'starttime', 'itemid'])
    dobu = dobu[dobu['itemid'] == 221653][['stay_id', 'starttime']].dropna()
    dobu['starttime'] = to_unix_seconds(dobu['starttime'])
    dobu['cardio_score'] = 2.0

    vaso_all = pd.concat([vaso, dobu[['stay_id', 'starttime', 'cardio_score']]], ignore_index=True)
    vaso_win = vaso_all.merge(onset, on='stay_id', how='inner')
    vaso_win = vaso_win[(vaso_win['starttime'] >= vaso_win['onset_time'] - WINDOW_BEFORE_H * 3600) &
                        (vaso_win['starttime'] <= vaso_win['onset_time'] + WINDOW_AFTER_H * 3600)]
    sofa_vaso = vaso_win.groupby('stay_id')['cardio_score'].max().reset_index().rename(columns={'cardio_score': 'sofa_vaso'})

    sofa_cardio = sofa_map.merge(sofa_vaso, on='stay_id', how='outer')
    sofa_cardio['sofa_cardio'] = sofa_cardio[['sofa_map', 'sofa_vaso']].max(axis=1)

    bili = get_var(SOFA_ITEMIDS['bilirubin'])[['stay_id', 'charttime', 'valuenum']].rename(columns={'valuenum': 'val'})
    sofa_liver = score_in_window(bili, onset, 'val', bili_to_sofa).rename(columns={'val_sofa': 'sofa_liver'})

    crea = get_var(SOFA_ITEMIDS['creatinine'])[['stay_id', 'charttime', 'valuenum']].rename(columns={'valuenum': 'val'})
    sofa_renal_crea = score_in_window(crea, onset, 'val', crea_to_sofa).rename(columns={'val_sofa': 'sofa_renal_crea'})

    uo = pd.read_csv('01_data/01_processed_files/uo.csv', sep='|')
    uo_win = uo.merge(onset[['stay_id', 'onset_time']], on='stay_id', how='inner')
    uo_win = uo_win[(uo_win['charttime'] >= uo_win['onset_time'] - WINDOW_BEFORE_H * 3600) &
                    (uo_win['charttime'] <= uo_win['onset_time'] + WINDOW_AFTER_H * 3600)]
    uo_total = uo_win.groupby('stay_id')['value'].sum().reset_index(name='uo_total_ml')
    uo_total['uo_rate_24h'] = uo_total['uo_total_ml'] / ((WINDOW_BEFORE_H + WINDOW_AFTER_H) / 24.0)
    uo_total['sofa_renal_uo'] = uo_total['uo_rate_24h'].apply(uo_rate_to_sofa)

    sofa_renal = sofa_renal_crea.merge(uo_total[['stay_id', 'sofa_renal_uo']], on='stay_id', how='outer')
    sofa_renal['sofa_renal'] = sofa_renal[['sofa_renal_crea', 'sofa_renal_uo']].max(axis=1)

    plt_df = get_var(SOFA_ITEMIDS['platelets'])[['stay_id', 'charttime', 'valuenum']].rename(columns={'valuenum': 'val'})
    sofa_hema = score_in_window(plt_df, onset, 'val', plt_to_sofa).rename(columns={'val_sofa': 'sofa_hema'})

    sofa_total = (onset[['stay_id']]
                  .merge(sofa_resp, on='stay_id', how='left').merge(sofa_neuro, on='stay_id', how='left')
                  .merge(sofa_cardio[['stay_id', 'sofa_cardio']], on='stay_id', how='left')
                  .merge(sofa_liver, on='stay_id', how='left').merge(sofa_renal[['stay_id', 'sofa_renal']], on='stay_id', how='left')
                  .merge(sofa_hema, on='stay_id', how='left'))
    sofa_cols = ['sofa_resp', 'sofa_neuro', 'sofa_cardio', 'sofa_liver', 'sofa_renal', 'sofa_hema']

    # ------------------------------------------------------------------
    # Baseline SOFA=0 가정 (명시): Sepsis-3는 "baseline 대비 SOFA 2점 이상 증가"를 요구하지만,
    # 대부분의 EHR 기반 replication처럼 baseline 정보가 없는 환자는 baseline=0으로 가정하고
    # 절대값 SOFA>=2를 그대로 "증가"로 취급한다. 이 가정이 깨질 수 있는 만성질환자(만성 신질환/
    # 만성 간질환)는 baseline이 0보다 클 수 있어 SOFA 증가량이 과대추정될 위험이 있음 -> 정량화해서
    # 논문 한계 절에 명시할 수 있도록 여기서 비율만 카운트(코호트 자체를 이 이유로 제외하지는 않음).
    # ------------------------------------------------------------------
    demog_comorbid = pd.read_csv('01_data/01_processed_files/demog.csv', sep='|')[
        ['stay_id', 'renal_disease', 'mild_liver_disease', 'severe_liver_disease']
    ]
    comorbid_flag = demog_comorbid.merge(onset[['stay_id']], on='stay_id', how='inner')
    n_chronic_renal_or_liver = ((comorbid_flag['renal_disease'] == 1) |
                                 (comorbid_flag['mild_liver_disease'] == 1) |
                                 (comorbid_flag['severe_liver_disease'] == 1)).sum()
    print(f"[baseline=0 가정 관련] 감염의심 stay 중 만성 신질환/간질환 comorbidity 있는 stay: "
          f"{n_chronic_renal_or_liver:,} / {len(onset):,} ({n_chronic_renal_or_liver/len(onset):.1%}) "
          f"-> 이들의 신장/간 SOFA는 baseline이 0이 아닐 수 있어 실제보다 과대추정될 위험 있음(한계로 명시)")

    sofa_total['sofa_score'] = sofa_total[sofa_cols].sum(axis=1, min_count=1)
    sofa_total['sofa_criteria'] = (sofa_total['sofa_score'] >= 2).astype(int)
    sofa_total.to_csv('01_data/02_sepsis_shock/sofa_windowed.csv', sep='|', index=False)

    print(f"onset 있는 stay: {len(onset):,}")
    print(f"SOFA>=2 (신 정의 패혈증): {sofa_total['sofa_criteria'].sum():,}")
    print(sofa_total[sofa_cols].describe())
