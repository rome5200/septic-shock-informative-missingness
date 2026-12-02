import pandas as pd
import numpy as np


def find_infection_onset(abx: pd.DataFrame, bact: pd.DataFrame) -> pd.DataFrame:
    abx = abx.dropna(subset=['stay_id', 'starttime']).sort_values('starttime')
    bact = bact.dropna(subset=['stay_id', 'charttime']).sort_values('charttime')

    merged = pd.merge_asof(
        abx[['stay_id', 'starttime']], bact[['stay_id', 'charttime']],
        left_on='starttime', right_on='charttime', by='stay_id', direction='nearest'
    )
    merged = merged.dropna(subset=['charttime'])
    gap_h = (merged['starttime'] - merged['charttime']).abs() / 3600.0
    abx_first = merged['starttime'] <= merged['charttime']
    qualifies = (abx_first & (gap_h <= 24)) | (~abx_first & (gap_h <= 72))
    merged['onset_time'] = np.where(abx_first, merged['starttime'], merged['charttime'])

    onset = (merged[qualifies]
             .sort_values(['stay_id', 'starttime'])
             .drop_duplicates('stay_id', keep='first')[['stay_id', 'onset_time']])
    return onset


if __name__ == '__main__':
    abx = pd.read_csv('01_data/02_sepsis_shock/abx_with_stay.csv', sep='|')
    bact = pd.read_csv('01_data/02_sepsis_shock/bacterio_with_stay.csv', sep='|')
    onset = find_infection_onset(abx, bact)
    onset.to_csv('01_data/02_sepsis_shock/onset.csv', sep='|', index=False)
    print(f"감염의심(onset) 확정 stay 수: {len(onset):,}")
