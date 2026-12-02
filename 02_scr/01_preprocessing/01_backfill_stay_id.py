import pandas as pd
import numpy as np


def backfill_stay_id(events: pd.DataFrame, demog: pd.DataFrame, time_col: str, key_col: str) -> pd.Series:
    """events[key_col]으로 demog와 조인해서 events.index와 같은 인덱스의 stay_id Series를 반환.
    key_col: 'subject_id'(bacterio) 또는 'hadm_id'(abx). 모든 시간 컬럼은 이미 unix seconds(int64)."""
    ev = events.reset_index().rename(columns={'index': '_row'})
    if 'stay_id' in ev.columns:
        ev = ev.drop(columns=['stay_id'])
    cand = ev.merge(demog[[key_col, 'stay_id', 'intime', 'outtime']], on=key_col, how='left')
    in_window = (cand[time_col] >= cand['intime'] - 48 * 3600) & (cand[time_col] <= cand['outtime'] + 48 * 3600)
    ok = cand[in_window].sort_values(['_row', 'intime']).drop_duplicates('_row', keep='first')

    result = pd.Series(np.nan, index=events.index, dtype='float64')
    result.loc[events.index[ok['_row'].values]] = ok['stay_id'].values

    # 후보가 정확히 1개뿐이면 시간창 무시하고 배정
    counts = demog.groupby(key_col).size()
    single_keys = set(counts[counts == 1].index)
    still_missing = result.isna()
    single_mask = still_missing & events[key_col].isin(single_keys)
    if single_mask.any():
        single_map = demog.drop_duplicates(key_col).set_index(key_col)['stay_id']
        result.loc[events.index[single_mask]] = events.loc[single_mask, key_col].map(single_map).values

    return result


if __name__ == '__main__':
    demog = pd.read_csv('01_data/01_processed_files/demog.csv', sep='|')
    demog = demog[['subject_id', 'hadm_id', 'stay_id', 'intime', 'outtime']]

    abx = pd.read_csv('01_data/01_processed_files/abx.csv', sep='|')
    n_abx_raw = len(abx)
    abx['stay_id'] = backfill_stay_id(abx, demog, 'starttime', 'hadm_id')
    abx = abx.dropna(subset=['stay_id'])
    abx['stay_id'] = abx['stay_id'].astype(int)
    abx.to_csv('01_data/02_sepsis_shock/abx_with_stay.csv', sep='|', index=False)
    print(f"abx: {len(abx):,} / {n_abx_raw:,} rows matched to a stay_id ({len(abx)/n_abx_raw:.1%})")

    microbio = pd.read_csv('01_data/01_processed_files/microbio.csv', sep='|')
    culture = pd.read_csv('01_data/01_processed_files/culture.csv', sep='|')
    microbio['charttime'] = microbio['charttime'].fillna(microbio.get('chartdate'))
    bacterio = pd.concat([microbio.drop(columns=['chartdate'], errors='ignore'), culture], sort=False, ignore_index=True)
    n_bact_raw = len(bacterio)
    if 'stay_id' not in bacterio.columns:
        bacterio['stay_id'] = np.nan
    need_fill = bacterio['stay_id'].isna()
    bacterio.loc[need_fill, 'stay_id'] = backfill_stay_id(bacterio.loc[need_fill], demog, 'charttime', 'subject_id')
    bacterio = bacterio.dropna(subset=['stay_id'])
    bacterio['stay_id'] = bacterio['stay_id'].astype(int)
    bacterio.to_csv('01_data/02_sepsis_shock/bacterio_with_stay.csv', sep='|', index=False)
    print(f"bacterio: {len(bacterio):,} / {n_bact_raw:,} rows matched to a stay_id ({len(bacterio)/n_bact_raw:.1%})")
