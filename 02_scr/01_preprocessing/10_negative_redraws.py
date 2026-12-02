"""
10_negative_redraws: 중간안 B 음성 추출 반복
실행 위치: 저장소 루트.  python 02_scr/01_preprocessing/10_negative_redraws.py
환경변수: SEEDS(기본 101~110), HORIZONS(기본 6,12,24), CHECK_ONLY=1이면 대조만 하고 끝

취지
    중간안 B(09_final_cohort)의 음성은 투고본(05_prediction_times)이 시드 42로 한 번 뽑은 예측 시점을 그대로 쓴다.
    여기서는 투고본과 같은 규칙으로 음성 예측 시점만 시드를 바꿔 다시 뽑고, 09_final_cohort와 같은 제외 기준을 적용한다.
    양성은 중간안 B 그대로(예측 시점이 쇼크 시각으로 정해지므로 다시 뽑을 것이 없음).

규칙
    음성 후보  투고본 코호트의 음성 체류 전체(05_prediction_times의 neg_pool과 같은 집합), 체류당 표본 1개
    예측 시점  [입실 + 12 h + h, 퇴실 − h]에서 균등 추출 (05_prediction_times와 같은 구간. 난수 생성기는 numpy, 시드 [seed, h])
    제외       E1·E2는 체류 단위라 09_final_cohort의 flags_all.csv 값을 그대로 씀
               X1(예측 시점까지 관측된 기록만으로 쇼크 기준 세 가지 충족)과 X2(예측 시점에 승압제 투여 중)는
               새 예측 시점으로 다시 계산. X1은 07_prior_shock_flags의 INF, X2는 09_final_cohort와 같은 정의
    특징       06_features.py의 extract_features_vectorized를 그대로 실행

대조 (assert)
    - 투고본 예측 시점으로 다시 계산한 X1·X2가 09_final_cohort의 flags_all.csv와 전 표본 일치
    - 투고본 음성 예측 시점이 모두 [입실 + 12 h + h, 퇴실 − h] 안
    - 투고본 예측 시점으로 다시 뽑은 특징(6 h 음성 2,000개)이 중간안 B 특징 파일과 일치

입력 (읽기 전용)
    01_data/03_model_input/cohort_horizon_{h}h_v2.csv, 01_data/23_model_input_midB/*, 01_data/01_processed_files/*
출력: 01_data/24_model_input_midB_rep/
    s{시드}/cohort_horizon_{h}h_midB.csv, s{시드}/features_4ch_horizon_{h}h_midB.csv, summary.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf8')
PF = '01_data/01_processed_files'
SRC = Path('01_data/03_model_input')
MIDB = Path('01_data/23_model_input_midB')
OUT = Path('01_data/24_model_input_midB_rep')
OUT.mkdir(parents=True, exist_ok=True)
H, W = 3600, 12 * 3600
SEEDS = [int(s) for s in os.environ.get('SEEDS', ','.join(str(s) for s in range(101, 111))).split(',')]
HS = [int(h) for h in os.environ.get('HORIZONS', '6,12,24').split(',')]
CHECK_ONLY = os.environ.get('CHECK_ONLY') == '1'

# 06_features.py의 이벤트 로딩·추출 코드를 그대로 실행 (__main__ 이전까지)
src = Path('02_scr/01_preprocessing/06_features.py').read_text(encoding='utf-8')
ns = {}
exec(compile(src.split("if __name__ == '__main__':")[0], '06_features.py', 'exec'), ns)
extract, all_data = ns['extract_features_vectorized'], ns['all_data']

coh = {h: pd.read_csv(SRC / f'cohort_horizon_{h}h_v2.csv') for h in HS}
ids = set().union(*[set(c.stay_id) for c in coh.values()])
icu = pd.read_csv(f'{PF}/icustays.csv', sep='|', usecols=['stay_id', 'outtime'])
out_ts = ((pd.to_datetime(icu.outtime) - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')).values.astype(float)
out_ts = pd.Series(out_ts, index=icu.stay_id.values)
flags = pd.read_csv(MIDB / 'flags_all.csv', encoding='utf-8-sig')

# ---------------------------------------------------------------- X1용 구간 표 (07_prior_shock_flags와 같은 규칙)
d = all_data[all_data.stay_id.isin(ids)]
mp = d[(d.feature == 'MAP') & (d.valuenum >= 20) & (d.valuenum < 65)]
lac = d[(d.feature == 'Lactate') & (d.valuenum > 2.0) & (d.valuenum <= 30)]
mpg = {k: np.sort(g.charttime.values.astype(float)) for k, g in mp.groupby('stay_id')}
lg = {k: np.sort(g.charttime.values.astype(float)) for k, g in lac.groupby('stay_id')}
vaso = pd.read_csv(f'{PF}/vaso.csv', sep='|', usecols=['stay_id', 'starttime', 'endtime'])
vaso = vaso[vaso.stay_id.isin(ids)].dropna(subset=['starttime', 'endtime']).sort_values(['stay_id', 'starttime'])


def first_in(arr, lo, hi):
    i = np.searchsorted(arr, lo, side='left')
    v = np.where(i < len(arr), arr[np.minimum(i, len(arr) - 1)], np.nan)
    return np.where(v <= hi, v, np.nan)


iv, merged = {}, {}
for sid, g in vaso.groupby('stay_id'):
    st, en = g.starttime.values.astype(float), g.endtime.values.astype(float)
    segs = []                                               # X2: 1 h 이내 간격 병합 (09_final_cohort와 같음)
    for a, b in zip(st, en):
        if segs and a <= segs[-1][1] + H:
            segs[-1][1] = max(segs[-1][1], b)
        else:
            segs.append([a, b])
    merged[sid] = np.array(segs)
    m, l = mpg.get(sid), lg.get(sid)
    if m is None or l is None:
        continue
    m1 = first_in(m, st - 6 * H, en)
    l1 = first_in(l, st - 24 * H, st + 24 * H)
    ok = ~np.isnan(m1) & ~np.isnan(l1)
    if ok.any():
        iv[sid] = (st[ok], np.maximum.reduce([st[ok], m1[ok], l1[ok]]))   # (구간 시작, 정보 기준 충족 시각)


def x1(sid, p):
    v = iv.get(sid)
    return v is not None and bool(((v[0] <= p) & (v[1] <= p)).any())


def x2(sid, p):
    s = merged.get(sid)
    return s is not None and bool(((s[:, 0] <= p) & (s[:, 1] >= p)).any())


def flag(c, fn):
    return np.array([fn(s, p) for s, p in zip(c.stay_id.values, c.prediction_time.values)])


# ---------------------------------------------------------------- 대조
for h in HS:
    c = coh[h]
    f = flags[flags.h == h].set_index('stay_id').loc[c.stay_id]
    assert (flag(c, x1) == f.X1_already_met.values).all(), f'h={h}: X1 재계산이 09_final_cohort와 다름'
    assert (flag(c, x2) == f.X2_vaso_at_p.values).all(), f'h={h}: X2 재계산이 09_final_cohort와 다름'
    n = c[c.label == 0]
    lo, hi = n.intime_ts.values + W + h * H, n.stay_id.map(out_ts).values - h * H
    assert (hi > lo).all() and ((n.prediction_time.values >= lo) & (n.prediction_time.values <= hi)).all(), \
        f'h={h}: 투고본 음성 예측 시점이 추출 구간 밖'
print('대조 통과: X1·X2 재계산 = 09_final_cohort의 플래그, 투고본 음성 예측 시점은 모두 추출 구간 안', flush=True)

h0 = HS[0]
fb = pd.read_csv(MIDB / f'features_4ch_horizon_{h0}h_midB.csv')
FCOLS = list(fb.columns)
cb = pd.read_csv(MIDB / f'cohort_horizon_{h0}h_midB.csv')
chk = cb[cb.label == 0].sample(2000, random_state=0)
a = extract(chk).set_index('stay_id').sort_index()
assert set(a.columns) == set(FCOLS) - {'stay_id'}, '특징 열 구성이 중간안 B 파일과 다름'
b = fb.set_index('stay_id').loc[a.index, a.columns]
diff = float(np.nanmax(np.abs(a.values.astype(float) - b.values.astype(float))))
assert diff < 1e-6 and (a.isna().values == b.isna().values).all(), f'특징 재추출이 중간안 B 파일과 다름 (최대 차이 {diff})'
print(f'대조 통과: 특징 재추출 2,000건 최대 차이 {diff:.1e}', flush=True)
if CHECK_ONLY:
    sys.exit(0)

# ---------------------------------------------------------------- 반복 추출
rows = []
for seed in SEEDS:
    od = OUT / f's{seed}'
    od.mkdir(exist_ok=True)
    for h in HS:
        c = coh[h]
        f = flags[flags.h == h].set_index('stay_id')
        pos_c = pd.read_csv(MIDB / f'cohort_horizon_{h}h_midB.csv')
        pos_c = pos_c[pos_c.label == 1]
        pos_f = pd.read_csv(MIDB / f'features_4ch_horizon_{h}h_midB.csv')
        pos_f = pos_f[pos_f.label == 1]
        assert set(pos_c.stay_id) == set(pos_f.stay_id)

        n = c[c.label == 0].sort_values('stay_id').copy()
        lo, hi = n.intime_ts.values + W + h * H, n.stay_id.map(out_ts).values - h * H
        rng = np.random.default_rng([seed, h])
        n['prediction_time'] = rng.uniform(lo, hi)
        n['input_start'], n['input_end'] = n.prediction_time - W, n.prediction_time
        e1 = f.loc[n.stay_id, 'E1_not_sepsis'].values.astype(bool)
        e2 = f.loc[n.stay_id, 'E2_late_shock_neg'].values.astype(bool)
        a1, a2 = flag(n, x1), flag(n, x2)
        keep = ~e1 & ~e2 & ~a1 & ~a2
        neg = n[keep]
        neg_f = extract(neg)[FCOLS]
        assert (neg_f.stay_id.values == neg.stay_id.values).all()

        oc = pd.concat([pos_c, neg]).sort_values('stay_id').reset_index(drop=True)
        of = pd.concat([pos_f[FCOLS], neg_f]).sort_values('stay_id').reset_index(drop=True)
        assert oc.stay_id.is_unique and (oc.stay_id.values == of.stay_id.values).all()
        assert (oc.label.values == of.label.values).all() and np.allclose(oc.prediction_time, of.prediction_time)
        oc.to_csv(od / f'cohort_horizon_{h}h_midB.csv', index=False)
        of.to_csv(od / f'features_4ch_horizon_{h}h_midB.csv', index=False)
        el = (neg.prediction_time - neg.intime_ts) / H
        rows.append(dict(seed=seed, h=h, positives=len(pos_c), neg_pool=len(n), E1=int(e1.sum()), E2=int((~e1 & e2).sum()),
                         X1=int((~e1 & ~e2 & a1).sum()), X2=int((~e1 & ~e2 & ~a1 & a2).sum()), negatives=len(neg),
                         total=len(oc), patients=oc.subject_id.nunique(), neg_elapsed_icu_median_h=round(el.median(), 1)))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(OUT / 'summary.csv', index=False, encoding='utf-8-sig')
print('done')
