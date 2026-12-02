"""
feature 재추출

- 입력: 01_data/03_model_input/cohort_horizon_{h}h_v2.csv (05_prediction_times에서 새로 만든 코호트)
- 출력: 01_data/03_model_input/features_4ch_horizon_{h}h_v2.csv (val/meas/freq/tslm 4채널 x 21변수 x 12시간)
"""
import os
import pandas as pd
import numpy as np
from tqdm import tqdm

DATA_DIR = '01_data/01_processed_files'
COHORT_DIR = '01_data/03_model_input'
OUT_DIR = '01_data/03_model_input'

FEATURE_DEF = {
    'HR'         : ([220045],                'ce'),
    'SBP'        : ([220179, 225309],         'ce'),
    'DBP'        : ([220180, 225310],         'ce'),
    'MAP'        : ([220052, 220181, 225312], 'ce'),
    'RR'         : ([220210, 224690],         'ce'),
    'SpO2'       : ([220277],                 'ce'),
    'Temp'       : ([223761, 223762],         'ce'),
    'FiO2'       : ([223835],                 'ce'),
    'PaO2'       : ([220224],                 'ce'),
    'Hemoglobin' : ([220228, 51222],          'both'),
    'Lactate'    : ([50813, 52442],           'le'),
    'Creatinine' : ([50912],                  'le'),
    'Platelet'   : ([51265],                  'le'),
    'WBC'        : ([51301],                  'le'),
    'Bilirubin'  : ([50885],                  'le'),
    'BUN'        : ([51006],                  'le'),
    'Sodium'     : ([50983],                  'le'),
    'Potassium'  : ([50971],                  'le'),
    'Glucose'    : ([50931, 220621],          'both'),
    'pH'         : ([50820],                  'le'),
    'Bicarbonate': ([50882],                  'le'),
}

ITEMID_TO_FEAT = {}
for feat, (itemids, _) in FEATURE_DEF.items():
    for iid in itemids:
        ITEMID_TO_FEAT[iid] = feat
ALL_ITEMIDS = list(ITEMID_TO_FEAT.keys())
FEATURE_NAMES = list(FEATURE_DEF.keys())

print("chartevents 로딩 중... (필요한 itemid만 필터링)")
chartevents = pd.read_csv(os.path.join(DATA_DIR, 'chartevents.csv'), sep='|',
                           usecols=['stay_id', 'charttime', 'itemid', 'valuenum'])
chartevents = chartevents[chartevents['itemid'].isin(ALL_ITEMIDS)].copy()
print(f"  chartevents 필터 후: {len(chartevents):,} 행")

print("labs_ce 로딩 중...")
labs_ce = pd.read_csv(os.path.join(DATA_DIR, 'labs_ce.csv'), sep='|',
                       usecols=['stay_id', 'charttime', 'itemid', 'valuenum'])
labs_ce = labs_ce[labs_ce['itemid'].isin(ALL_ITEMIDS)].copy()
print(f"  labs_ce 필터 후: {len(labs_ce):,} 행")

print("labs_le 로딩 중...")
labs_le = pd.read_csv(os.path.join(DATA_DIR, 'labs_le.csv'), sep='|',
                       usecols=['stay_id', 'timestp', 'itemid', 'valuenum'])
labs_le = labs_le.rename(columns={'timestp': 'charttime'})
labs_le = labs_le[labs_le['itemid'].isin(ALL_ITEMIDS)].copy()
print(f"  labs_le 필터 후: {len(labs_le):,} 행")

all_data = pd.concat([chartevents, labs_ce, labs_le], ignore_index=True)
all_data['feature'] = all_data['itemid'].map(ITEMID_TO_FEAT)
all_data = all_data.dropna(subset=['feature', 'valuenum'])
all_data = all_data[['stay_id', 'charttime', 'feature', 'valuenum']]
del chartevents, labs_ce, labs_le

print(f"\n전체 필터링된 데이터: {len(all_data):,} 행")

T = 12


def extract_features_vectorized(cohort: pd.DataFrame) -> pd.DataFrame:
    cohort = cohort.reset_index(drop=True).copy()
    cohort['row_id'] = cohort.index

    merged = cohort[['row_id', 'stay_id', 'input_start', 'input_end']].merge(all_data, on='stay_id', how='inner')
    merged = merged[(merged['charttime'] >= merged['input_start']) & (merged['charttime'] < merged['input_end'])].copy()
    merged['t_bin'] = ((merged['charttime'] - merged['input_start']) / 3600).astype(int).clip(0, T - 1)

    agg = merged.groupby(['row_id', 'feature', 't_bin'])['valuenum'].agg(['mean', 'count']).reset_index()

    grid = pd.MultiIndex.from_product(
        [cohort['row_id'].values, FEATURE_NAMES, range(T)], names=['row_id', 'feature', 't_bin']
    ).to_frame(index=False)
    full = grid.merge(agg, on=['row_id', 'feature', 't_bin'], how='left')

    full['meas'] = full['count'].notna().astype(int)
    full['freq'] = full['count'].fillna(0).astype(int)
    full['val'] = full['mean']

    full = full.sort_values(['row_id', 'feature', 't_bin'])
    full['measured_t'] = np.where(full['meas'] == 1, full['t_bin'], np.nan)
    full['last_measured_t'] = full.groupby(['row_id', 'feature'])['measured_t'].ffill()
    full['tslm'] = np.where(full['last_measured_t'].notna(),
                             full['t_bin'] - full['last_measured_t'], T + 1).astype(int)

    full['col_prefix'] = full['feature'] + '_t' + full['t_bin'].astype(str).str.zfill(2)

    out = cohort[['row_id', 'stay_id', 'label', 'prediction_time']].set_index('row_id')
    for ch in ['val', 'meas', 'freq', 'tslm']:
        piv = full.pivot(index='row_id', columns='col_prefix', values=ch)
        piv.columns = [f'{c}_{ch}' for c in piv.columns]
        out = out.join(piv, how='left')

    return out.reset_index(drop=True)


if __name__ == '__main__':
    for horizon in [6, 12, 24]:
        print(f"\n[Horizon {horizon}h] 4채널 피처 추출 중 (벡터화)...")
        cohort = pd.read_csv(os.path.join(COHORT_DIR, f'cohort_horizon_{horizon}h_v2.csv'))
        for col in ['prediction_time', 'input_start', 'input_end']:
            cohort[col] = pd.to_numeric(cohort[col], errors='coerce')

        feat_df = extract_features_vectorized(cohort)
        out_path = os.path.join(OUT_DIR, f'features_4ch_horizon_{horizon}h_v2.csv')
        feat_df.to_csv(out_path, index=False)
        print(f"  저장 완료: {out_path}")
        print(f"  샘플 수: {len(feat_df):,}, 컬럼 수: {len(feat_df.columns):,}")
