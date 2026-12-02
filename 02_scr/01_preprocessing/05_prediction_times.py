import random
import numpy as np
import pandas as pd

INPUT_WINDOW_H = 12
HORIZONS_H = [6, 12, 24]


def to_unix_seconds(series: pd.Series) -> pd.Series:
    """03_windowed_sofa와 동일한 해상도-불변 변환 (pandas 3.0 datetime64[us] 버그 회피).
    outtime 등 일부 NaT가 있을 수 있어 int64로 강제 캐스팅하지 않고 float로 유지(NaN 보존)."""
    dt = pd.to_datetime(series)
    return (dt - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)

    icustays = pd.read_csv('01_data/01_processed_files/icustays.csv', sep='|')
    icustays['intime_ts'] = to_unix_seconds(icustays['intime'])
    icustays['outtime_ts'] = to_unix_seconds(icustays['outtime'])
    n_bad_time = icustays['intime_ts'].isna().sum() + icustays['outtime_ts'].isna().sum()
    if n_bad_time:
        print(f"[경고] intime/outtime 파싱 실패(NaT) {n_bad_time}건 -> 해당 stay는 이후 필터에서 자동 제외됨")

    sofa = pd.read_csv('01_data/02_sepsis_shock/sofa_windowed.csv', sep='|')
    onset = pd.read_csv('01_data/02_sepsis_shock/onset.csv', sep='|')
    shock = pd.read_csv('01_data/02_sepsis_shock/shock_concurrent.csv', sep='|')  # 72h cutoff 적용된 최종본

    sepsis = sofa.loc[sofa['sofa_criteria'] == 1, ['stay_id', 'sofa_score']].merge(onset, on='stay_id', how='left')

    icustays_shock = (icustays[['subject_id', 'hadm_id', 'stay_id', 'intime_ts', 'outtime_ts']]
                       .merge(sepsis, on='stay_id', how='left')
                       .merge(shock[['stay_id', 'shock_time']], on='stay_id', how='left'))
    icustays_shock['has_shock'] = icustays_shock['shock_time'].notna().astype(int)

    print(f"전체 ICU stays: {len(icustays_shock):,}")
    print(f"패혈증(신 정의): {icustays_shock['onset_time'].notna().sum():,}")
    print(f"패혈성 쇼크(신 정의, 72h cutoff): {icustays_shock['has_shock'].sum():,}")

    keep_cols = ['stay_id', 'subject_id', 'hadm_id', 'label', 'prediction_time', 'input_start', 'input_end',
                 'onset_time', 'shock_time', 'sofa_score', 'intime_ts']

    for horizon in HORIZONS_H:
        horizon_sec = horizon * 3600
        input_window_sec = INPUT_WINDOW_H * 3600

        pos = icustays_shock[icustays_shock['has_shock'] == 1].copy()
        pos['prediction_time'] = pos['shock_time'] - horizon_sec
        pos = pos[(pos['prediction_time'] >= pos['intime_ts'] + input_window_sec) &
                  (pos['prediction_time'] <= pos['outtime_ts'])].copy()
        pos['label'] = 1
        pos['input_start'] = pos['prediction_time'] - input_window_sec
        pos['input_end'] = pos['prediction_time']

        neg_pool = icustays_shock[icustays_shock['onset_time'].notna() & (icustays_shock['has_shock'] == 0)].copy()
        neg_pool['pred_start_valid'] = neg_pool['intime_ts'] + input_window_sec + horizon_sec
        neg_pool['pred_end_valid'] = neg_pool['outtime_ts'] - horizon_sec
        neg_pool = neg_pool[neg_pool['pred_end_valid'] > neg_pool['pred_start_valid']].copy()
        neg_pool['prediction_time'] = neg_pool.apply(
            lambda row: random.uniform(row['pred_start_valid'], row['pred_end_valid']), axis=1)
        neg_pool['label'] = 0
        neg_pool['input_start'] = neg_pool['prediction_time'] - input_window_sec
        neg_pool['input_end'] = neg_pool['prediction_time']

        dataset = (pd.concat([pos[keep_cols], neg_pool[keep_cols]], ignore_index=True)
                   .sort_values('stay_id').reset_index(drop=True))

        out_path = f'01_data/03_model_input/cohort_horizon_{horizon}h_v2.csv'
        dataset.to_csv(out_path, index=False)

        n_pos, n_neg = len(pos), len(neg_pool)
        n_total = n_pos + n_neg
        print(f"\n[Horizon {horizon}h] 양성 {n_pos:,} / 음성 {n_neg:,} / 전체 {n_total:,} / "
              f"양성비율 {n_pos/n_total:.1%} -> {out_path}")
