import pandas as pd
import numpy as np

MAP_LOOKBACK_H = 6
LACTATE_WINDOW_H = 24
ONSET_TO_SHOCK_CAP_H = 72  # 감염의심(onset) 이후 이 시간 이내에 발생한 쇼크만 "같은 에피소드"로 인정

if __name__ == '__main__':
    sofa = pd.read_csv('01_data/02_sepsis_shock/sofa_windowed.csv', sep='|')
    onset = pd.read_csv('01_data/02_sepsis_shock/onset.csv', sep='|')
    sepsis = sofa.loc[sofa['sofa_criteria'] == 1, ['stay_id']].merge(onset, on='stay_id', how='left')
    sepsis_stays = set(sepsis['stay_id'])
    onset_map = sepsis.set_index('stay_id')['onset_time']
    print(f"패혈증(신 정의) stay 수: {len(sepsis_stays):,}")

    vaso = pd.read_csv('01_data/01_processed_files/vaso.csv', sep='|')
    vaso = vaso[vaso['stay_id'].isin(sepsis_stays)].sort_values(['stay_id', 'starttime'])
    # (지적사항 4 반영) 쇼크는 패혈증(감염의심) 이후의 사건이어야 함 -> onset_time 이후에 시작된
    # 승압제 투여만 쇼크 후보로 인정. onset 이전 승압제(예: 수술 전 처치 등)는 제외.
    vaso['onset_time'] = vaso['stay_id'].map(onset_map)
    vaso = vaso[vaso['starttime'] >= vaso['onset_time']]
    n_dropped_pre_onset = None  # (참고용, 아래 진단 출력에서 계산)

    chartevents = pd.read_csv('01_data/01_processed_files/chartevents.csv', sep='|')
    map_df = chartevents[chartevents['itemid'].isin([220052, 220181, 225312])][['stay_id', 'charttime', 'valuenum']]
    map_low = map_df[(map_df['valuenum'] >= 20) & (map_df['valuenum'] < 65)][['stay_id', 'charttime']]
    map_low = map_low[map_low['stay_id'].isin(sepsis_stays)]

    labs_ce = pd.read_csv('01_data/01_processed_files/labs_ce.csv', sep='|')
    labs_le = pd.read_csv('01_data/01_processed_files/labs_le.csv', sep='|').rename(columns={'timestp': 'charttime'})
    labs_all = pd.concat([labs_ce, labs_le], ignore_index=True)
    lac = labs_all[labs_all['itemid'].isin([50813, 52442])][['stay_id', 'charttime', 'valuenum']]
    lac = lac[(lac['valuenum'] > 2.0) & (lac['valuenum'] <= 30)][['stay_id', 'charttime']]
    lac = lac[lac['stay_id'].isin(sepsis_stays)]

    shock_rows = []
    n_stays_with_postonset_vaso = vaso['stay_id'].nunique()
    for stay_id, ep in vaso.groupby('stay_id'):
        m = map_low.loc[map_low['stay_id'] == stay_id, 'charttime'].values
        l = lac.loc[lac['stay_id'] == stay_id, 'charttime'].values
        if len(m) == 0 or len(l) == 0:
            continue
        for _, row in ep.iterrows():
            map_hit = m[(m >= row['starttime'] - MAP_LOOKBACK_H * 3600) & (m <= row['endtime'])]
            if len(map_hit) == 0:
                continue
            lac_hit = l[(l >= row['starttime'] - LACTATE_WINDOW_H * 3600) & (l <= row['starttime'] + LACTATE_WINDOW_H * 3600)]
            if len(lac_hit) == 0:
                continue
            shock_time = max(row['starttime'], map_hit.min())
            shock_rows.append({'stay_id': stay_id, 'shock_time': shock_time, 'onset_time': row['onset_time']})
            break

    shock_df = pd.DataFrame(shock_rows).drop_duplicates('stay_id')
    shock_df['gap_h'] = (shock_df['shock_time'] - shock_df['onset_time']) / 3600.0

    print(f"패혈증 stay 중 onset 이후 승압제 투여가 있는 stay: {n_stays_with_postonset_vaso:,}")
    print(f"패혈성 쇼크(신 정의, onset 이후 + 동시성 체크, cutoff 없음) stay 수: {len(shock_df):,}")
    if len(shock_df):
        print(f"  onset->shock 소요시간(시간): median={shock_df['gap_h'].median():.1f}, "
              f"mean={shock_df['gap_h'].mean():.1f}, min={shock_df['gap_h'].min():.1f}, max={shock_df['gap_h'].max():.1f}")

    shock_df_capped = shock_df[shock_df['gap_h'] <= ONSET_TO_SHOCK_CAP_H].drop(columns=['gap_h'])
    shock_df_capped.to_csv('01_data/02_sepsis_shock/shock_concurrent.csv', sep='|', index=False)
    n_dropped_by_cap = len(shock_df) - len(shock_df_capped)
    print(f"패혈성 쇼크(신 정의, onset+{ONSET_TO_SHOCK_CAP_H}h cutoff 적용) stay 수: {len(shock_df_capped):,} "
          f"(cutoff으로 {n_dropped_by_cap:,}건 제외, {n_dropped_by_cap/len(shock_df):.1%})")
