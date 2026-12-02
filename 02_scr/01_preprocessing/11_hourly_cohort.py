"""
11_hourly_cohort: 중간안 B 정의의 매시간 예측 설계 코호트와 입력 텐서 (보조 분석)
실행 위치: 저장소 루트.  python 02_scr/01_preprocessing/11_hourly_cohort.py   (CHECK_ONLY=1이면 대조와 표본 수까지만)

취지
    중간안 B(09_final_cohort)는 투고본처럼 체류당 표본 하나(음성은 무작위 시점)를 쓴다. 여기서는 판정과 제외 기준을 중간안 B와 같게 두고
    음성을 뽑지 않는다: 체류의 모든 1시간 간격 시각을 표본으로 쓴다.

판정 (중간안 B와 같음. 모두 원자료에서 다시 계산해 09_final_cohort의 flags_all.csv와 대조)
    패혈증   투고본 sofa_windowed.csv에서 요량(창 합계 ÷ 창 안 ICU 시간, 24 h 미만이면 미판정)과
             GCS(세 항목이 모두 있는 기록만)를 고친 뒤 SOFA ≥ 2 인 체류 (E1)
    쇼크 시각 T0 = 투고본 shock_concurrent.csv (τinf 이후 시작한 승압제 행, τinf + 72 h 이내)
    늦은 쇼크 τinf 이후 첫 쇼크가 72 h를 넘는 체류는 제외 (E2. 투고본에서는 음성이던 체류)
표본
    예측 시각 t_k = ICU 입실 + (12 + k) h, k = 0, 1, 2, ...  쇼크 체류는 t_k < T0, 비쇼크 체류는 t_k ≤ 퇴실
    라벨      y_h = 1 if 0 < T0 − t_k ≤ h
    elig_h    비쇼크 체류는 t_k + h ≤ 퇴실일 때만 인정, 쇼크 체류는 항상 인정
    X1        t_k까지 관측된 기록만으로 쇼크 기준 세 가지를 이미 충족한 시각 제외 (07_prior_shock_flags의 INF. 첫 충족 시각 이후 전부)
    X2        t_k에 승압제 투여 중인 시각 제외 (vaso.csv 행을 1 h 이내 간격이면 병합, 시작 ≤ t_k ≤ 끝)
    use_h      = elig_h & ~X1 & ~X2                        체류 전체 (투고본 음성 추출 구간처럼 범위 제한 없음)
    userange_h = use_h & (τinf ≤ t_k + h ≤ τinf + 72 h)    예측 구간의 끝이 쇼크로 판정될 수 있는 범위 안인 시각만.
                 양성·음성 시각에 똑같이 적용 (T0는 정의상 τinf ~ τinf + 72 h 에만 있음)
입력 텐서: t_k 직전 12 h × 21개 변수의 val(구간 평균)·meas·tslm(창 안 마지막 측정 이후 구간 수, 없으면 13)

출력: 01_data/25_hourly_midB/ samples.csv, val.npy (N,12,21 float32), meas.npy (uint8), tslm.npy (uint8), variables.txt, counts.csv
      시계 h의 표본은 samples.csv에서 use{h} = 1 (범위 제한판은 userange{h} = 1) 인 행
"""
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf8')
PF = '01_data/01_processed_files'
SS = '01_data/02_sepsis_shock'
MIDB = '01_data/23_model_input_midB'
OUT = '01_data/25_hourly_midB'
os.makedirs(OUT, exist_ok=True)
CHECK_ONLY = os.environ.get('CHECK_ONLY') == '1'
H, T, CAP_H = 3600, 12, 72
HS = (6, 12, 24)
MAP_IDS, LAC_IDS, CREA_ID = [220052, 220181, 225312], [50813, 52442], 50912
FEATURE_DEF = {'HR': [220045], 'SBP': [220179, 225309], 'DBP': [220180, 225310], 'MAP': [220052, 220181, 225312], 'RR': [220210, 224690],
               'SpO2': [220277], 'Temp': [223761, 223762], 'FiO2': [223835], 'PaO2': [220224], 'Hemoglobin': [220228, 51222],
               'Lactate': [50813, 52442], 'Creatinine': [50912], 'Platelet': [51265], 'WBC': [51301], 'Bilirubin': [50885], 'BUN': [51006],
               'Sodium': [50983], 'Potassium': [50971], 'Glucose': [50931, 220621], 'pH': [50820], 'Bicarbonate': [50882]}
VARS = sorted(FEATURE_DEF)                                   # train_utils.get_variables와 같은 순서(이름 정렬)
I2V = {i: VARS.index(k) for k, ids in FEATURE_DEF.items() for i in ids}


def unix(s):
    return (pd.to_datetime(s) - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')


# ================================================================ 체류 (투고본 패혈증 체류 전체로 시작, E1·E2는 뒤에서 적용)
icu = pd.read_csv(f'{PF}/icustays.csv', sep='|', usecols=['subject_id', 'stay_id', 'intime', 'outtime'])
icu['intime'] = unix(icu.intime); icu['outtime'] = unix(icu.outtime)
onset = pd.read_csv(f'{SS}/onset.csv', sep='|')
sofa = pd.read_csv(f'{SS}/sofa_windowed.csv', sep='|')
shock = pd.read_csv(f'{SS}/shock_concurrent.csv', sep='|')[['stay_id', 'shock_time']]
st = (sofa.loc[sofa.sofa_criteria == 1, ['stay_id']].merge(onset, on='stay_id').merge(icu, on='stay_id')
      .merge(shock, on='stay_id', how='left').dropna(subset=['intime', 'outtime', 'onset_time']).reset_index(drop=True))
upper = np.where(st.shock_time.notna(), st.shock_time, st.outtime + 1)          # 쇼크: t < T0, 비쇼크: t ≤ 퇴실
st['K'] = np.clip(np.ceil((upper - st.intime - T * H) / H), 0, None).astype(int)
st = st[st.K > 0].reset_index(drop=True)
st_i = pd.Series(np.arange(len(st)), index=st.stay_id.values)
nb = st.K.values + T                                         # 마지막 시각 k = K−1의 창은 구간 K−1 .. K+10
off = np.r_[0, np.cumsum(nb)]
intime = st.intime.values
print(f'투고본 패혈증 체류 가운데 예측 시각이 있는 체류 {len(st):,} (쇼크 {int(st.shock_time.notna().sum()):,}), '
      f'예측 시각 {int(st.K.sum()):,}, 격자 행 {off[-1]:,}', flush=True)

# ================================================================ 이벤트 한 번 읽기: 1 h 격자 + MAP < 65·젖산·크레아티닌
tot = np.zeros((off[-1], len(VARS)), dtype=np.float64); cn = np.zeros((off[-1], len(VARS)), dtype=np.int32)
mp, lab = [], []
for f, tc in [('chartevents.csv', 'charttime'), ('labs_ce.csv', 'charttime'), ('labs_le.csv', 'timestp')]:
    for ch in pd.read_csv(f'{PF}/{f}', sep='|', usecols=['stay_id', tc, 'itemid', 'valuenum'], chunksize=5_000_000):
        ch = ch[ch.stay_id.isin(st_i.index)].dropna(subset=['valuenum']).rename(columns={tc: 'charttime'})
        if f == 'chartevents.csv':
            m = ch[ch.itemid.isin(MAP_IDS) & (ch.valuenum >= 20) & (ch.valuenum < 65)]
            mp.append(m[['stay_id', 'charttime']])
        else:
            lab.append(ch[ch.itemid.isin(LAC_IDS + [CREA_ID])][['stay_id', 'charttime', 'itemid', 'valuenum']])
        ch = ch[ch.itemid.isin(I2V.keys())]
        if not len(ch):
            continue
        s = st_i[ch.stay_id.values].values
        j = np.floor((ch.charttime.values - intime[s]) / H).astype(np.int64)
        ok = (j >= 0) & (j < nb[s])
        row = off[s[ok]] + j[ok]; col = ch.itemid.map(I2V).values[ok]
        np.add.at(tot, (row, col), ch.valuenum.values[ok]); np.add.at(cn, (row, col), 1)
mp = pd.concat(mp); lab = pd.concat(lab)
print(f'이벤트 읽기 끝: 측정된 칸 비율 {(cn > 0).mean():.3f}, MAP < 65 {len(mp):,}건', flush=True)

# ================================================================ E1: SOFA 요량·GCS 수정 (08_exclusion_flags의 E절 C1 + C2와 같은 코드)
win = onset.merge(icu[['stay_id', 'intime', 'outtime']], on='stay_id')
win['lo'], win['hi'] = win.onset_time - 48 * H, win.onset_time + 24 * H
win['icu_h'] = ((np.minimum(win.hi, win.outtime) - np.maximum(win.lo, win.intime)).clip(lower=0)) / H


def in_win(ev):
    e = ev.merge(win[['stay_id', 'lo', 'hi']], on='stay_id')
    return e[(e.charttime >= e.lo) & (e.charttime <= e.hi)]


def crea_s(x):
    return 4 if x >= 5 else 3 if x >= 3.5 else 2 if x >= 2 else 1 if x >= 1.2 else 0


def uo_s(r):
    return 4 if r < 200 else 3 if r < 500 else np.nan


def gcs_s(x):
    return 4 if x < 6 else 3 if x < 10 else 2 if x < 13 else 1 if x < 15 else 0


crea = in_win(lab[lab.itemid == CREA_ID])
crea = crea.assign(s=crea.valuenum.map(crea_s)).groupby('stay_id').s.max().rename('crea')
uo_raw = pd.read_csv(f'{PF}/uo.csv', sep='|')
uo_raw = uo_raw[uo_raw.stay_id.isin(st_i.index)]
uo = in_win(uo_raw).groupby('stay_id').value.sum().rename('uo_ml').to_frame().join(win.set_index('stay_id').icu_h)
uo['s_orig'] = (uo.uo_ml / 3.0).map(uo_s)
uo['s_c1'] = (uo.uo_ml / (uo.icu_h / 24)).where(uo.icu_h >= 24).map(uo_s)
ren = pd.concat([crea, uo[['s_orig', 's_c1']]], axis=1)
ren['renal_orig'] = ren[['crea', 's_orig']].max(axis=1)
ren['renal_c1'] = ren[['crea', 's_c1']].max(axis=1)
g = pd.read_csv(f'{PF}/gcs_raw_extract.csv', usecols=['stay_id', 'charttime', 'itemid', 'valuenum'])
g = g[g.stay_id.isin(st_i.index)]
g['charttime'] = unix(g.charttime)
g = g.pivot_table(index=['stay_id', 'charttime'], columns='itemid', values='valuenum', aggfunc='first').reset_index()
g['n_comp'] = g[[220739, 223900, 223901]].notna().sum(axis=1)
g['tot'] = g[[220739, 223900, 223901]].sum(axis=1, min_count=1)
g = in_win(g)
gc = g[g.n_comp == 3]
neuro_full = gc.assign(s=gc.tot.map(gcs_s)).groupby('stay_id').s.max().rename('neuro_full')
SF = sofa.set_index('stay_id').loc[st.stay_id].join([ren[['renal_orig', 'renal_c1']], neuro_full])
agree = (SF.renal_orig.fillna(-1) == SF.sofa_renal.fillna(-1)).mean()
X = SF[['sofa_resp', 'sofa_neuro', 'sofa_cardio', 'sofa_liver', 'sofa_renal', 'sofa_hema']].copy()
X['sofa_renal'], X['sofa_neuro'] = SF.renal_c1, SF.neuro_full
c12 = set(X.index[X.sum(axis=1, min_count=1) >= 2])
print(f'E1: 투고본 신장 점수 재현 일치 {agree:.2%}, 수정 뒤에도 패혈증인 체류 {len(c12):,} / {len(st):,}', flush=True)

# ================================================================ 승압제 행 판정 (04_shock_onset의 규칙, 07_prior_shock_flags·08_exclusion_flags와 같은 코드)
mpg = {k: np.sort(x.charttime.values.astype(float)) for k, x in mp.groupby('stay_id')}
lac = lab[lab.itemid.isin(LAC_IDS) & (lab.valuenum > 2.0) & (lab.valuenum <= 30)]
lg = {k: np.sort(x.charttime.values.astype(float)) for k, x in lac.groupby('stay_id')}
vaso = pd.read_csv(f'{PF}/vaso.csv', sep='|', usecols=['stay_id', 'starttime', 'endtime'])
vaso = vaso[vaso.stay_id.isin(st_i.index)].dropna(subset=['starttime', 'endtime']).sort_values(['stay_id', 'starttime'])
om = st.set_index('stay_id').onset_time


def first_in(arr, lo, hi):
    i = np.searchsorted(arr, lo, side='left')
    v = np.where(i < len(arr), arr[np.minimum(i, len(arr) - 1)], np.nan)
    return np.where(v <= hi, v, np.nan)


met, merged, shock_rep = {}, {}, {}
for sid, x in vaso.groupby('stay_id'):
    a, b = x.starttime.values.astype(float), x.endtime.values.astype(float)
    segs = []                                               # X2: 1 h 이내 간격 병합
    for s0, e0 in zip(a, b):
        if segs and s0 <= segs[-1][1] + H:
            segs[-1][1] = max(segs[-1][1], e0)
        else:
            segs.append([s0, e0])
    merged[sid] = np.array(segs)
    m, l = mpg.get(sid), lg.get(sid)
    if m is None or l is None:
        continue
    m1 = first_in(m, a - 6 * H, b)                          # 창 안의 첫 MAP < 65
    l1 = first_in(l, a - 24 * H, a + 24 * H)                # 창 안의 첫 젖산 > 2
    ok = ~np.isnan(m1) & ~np.isnan(l1)
    if not ok.any():
        continue
    met[sid] = np.maximum.reduce([a[ok], m1[ok], l1[ok]]).min()        # X1: 정보 기준 첫 충족 시각
    post = ok & (a >= om[sid])                                        # 투고본 규칙: τinf 이후 시작 행 가운데 첫 충족 행
    if post.any():
        i0 = np.flatnonzero(post)[0]
        shock_rep[sid] = max(a[i0], m1[i0])
shock_rep = pd.Series(shock_rep, dtype=float)
late = set(shock_rep.index[(shock_rep - om[shock_rep.index].values) / H > CAP_H])
met = pd.Series(met, dtype=float)

# ================================================================ 대조: 투고본 쇼크 시각, 09_final_cohort의 플래그 네 가지
rep72 = shock_rep[~shock_rep.index.isin(late)]
sc = st.set_index('stay_id').shock_time.dropna()
assert set(rep72.index) == set(sc.index) and np.allclose(rep72[sc.index].values, sc.values), '투고본 쇼크 시각 재현 실패'
fl = pd.read_csv(f'{MIDB}/flags_all.csv', encoding='utf-8-sig')
for h in HS:
    c = pd.read_csv(f'01_data/03_model_input/cohort_horizon_{h}h_v2.csv')
    f = fl[fl.h == h].set_index('stay_id').loc[c.stay_id]
    assert c.stay_id.isin(st_i.index).all()
    p = c.prediction_time.values
    assert ((~c.stay_id.isin(c12)).values == f.E1_not_sepsis.values).all(), f'h={h}: E1 불일치'
    assert (((c.label == 0) & c.stay_id.isin(late)).values == f.E2_late_shock_neg.values).all(), f'h={h}: E2 불일치'
    assert ((c.stay_id.map(met).values <= p) == f.X1_already_met.values).all(), f'h={h}: X1 불일치'
    x2 = np.array([(lambda s: s is not None and bool(((s[:, 0] <= t) & (s[:, 1] >= t)).any()))(merged.get(sid))
                   for sid, t in zip(c.stay_id.values, p)])
    assert (x2 == f.X2_vaso_at_p.values).all(), f'h={h}: X2 불일치'
print(f'대조 통과: 투고본 쇼크 시각 {len(sc):,}건 재현, E1·E2·X1·X2가 09_final_cohort의 flags_all.csv와 전 표본 일치. 늦은 쇼크 체류 {len(late):,}', flush=True)

# ================================================================ 표본 표
keep_st = st.stay_id.isin(c12).values & ~st.stay_id.isin(late).values
log = [dict(step='투고본 패혈증', stays=len(st), shock_stays=int(st.shock_time.notna().sum())),
       dict(step='E1 SOFA 수정', stays=int(st.stay_id.isin(c12).sum()), shock_stays=int((st.stay_id.isin(c12) & st.shock_time.notna()).sum())),
       dict(step='E2 늦은 쇼크 체류 제외', stays=int(keep_st.sum()), shock_stays=int((keep_st & st.shock_time.notna().values).sum()))]
print(pd.DataFrame(log).to_string(index=False), flush=True)
K = np.where(keep_st, st.K.values, 0)
rep = np.repeat(np.arange(len(st)), K)
k = np.concatenate([np.arange(n) for n in K])
S = pd.DataFrame({'stay_id': st.stay_id.values[rep], 'subject_id': st.subject_id.values[rep], 'k': k})
S['t'] = intime[rep] + (T + k) * H
T0 = st.shock_time.values[rep]; out_ = st.outtime.values[rep]; tinf = st.onset_time.values[rep]
S['shock_stay'] = (~np.isnan(T0)).astype('int8')
S['met_before'] = (st.stay_id.map(met).values[rep] <= S.t.values).astype('int8')
va = np.zeros(len(S), bool)
so = np.r_[0, np.cumsum(K)]
for i in np.flatnonzero(K > 0):
    sg = merged.get(st.stay_id.values[i])
    if sg is None:
        continue
    t = S.t.values[so[i]:so[i + 1]]
    j = np.searchsorted(sg[:, 0], t, side='right') - 1
    va[so[i]:so[i + 1]] = (j >= 0) & (t <= sg[np.clip(j, 0, None), 1])
S['vaso_at_t'] = va.astype('int8')
S['hours_since_admit'] = T + k
S['hours_since_onset'] = (S.t.values - tinf) / H


def cnt(d, h):
    y = d[f'y{h}']
    return dict(times=len(d), pos_times=int(y.sum()), pos_stays=int(d.loc[y == 1, 'stay_id'].nunique()), stays=int(d.stay_id.nunique()),
                patients=int(d.subject_id.nunique()))


rows = []
for h in HS:
    S[f'y{h}'] = ((T0 - S.t.values > 0) & (T0 - S.t.values <= h * H)).astype('int8')
    S[f'elig{h}'] = (S.shock_stay.values.astype(bool) | (S.t.values + h * H <= out_)).astype('int8')
    end_rel = (S.t.values + h * H - tinf) / H
    a0 = S[f'elig{h}'] == 1
    a1 = a0 & (S.met_before == 0)
    a2 = a1 & (S.vaso_at_t == 0)
    a3 = a2 & (end_rel >= 0) & (end_rel <= CAP_H)
    S[f'use{h}'] = a2.astype('int8'); S[f'userange{h}'] = a3.astype('int8')
    for nm, m in [('전체 시각', a0), ('X1 이미 기준 충족 제외', a1), ('X2 승압제 투여 중 제외 (use)', a2), ('예측 구간 끝이 τinf ~ +72 h (userange)', a3)]:
        rows.append(dict(horizon=h, step=nm, **cnt(S[m], h)))
    pos = a2 & (S[f'y{h}'] == 1)
    rows[-1].update(pos_times_dropped_by_range=int((pos & ~a3).sum()), neg_times_before=int((a2 & ~pos & (end_rel < 0)).sum()),
                    neg_times_after=int((a2 & ~pos & (end_rel > CAP_H)).sum()))
C = pd.DataFrame(rows)
C.to_csv(f'{OUT}/counts.csv', index=False, encoding='utf-8-sig')
print(C.to_string(index=False), flush=True)

keep = S[[f'use{h}' for h in HS]].any(axis=1).values
base = (off[rep] + k)[keep]                                  # 표본의 첫 구간 행 (격자는 투고본 패혈증 체류 전체 기준)
S = S[keep].reset_index(drop=True)
N = len(S)
print(f'저장할 시각 {N:,} (체류 {S.stay_id.nunique():,}), 텐서 약 {N * T * len(VARS) * 6 / 1e9:.1f} GB', flush=True)
if CHECK_ONLY:
    sys.exit(0)
S.to_csv(f'{OUT}/samples.csv', index=False)

# ================================================================ 창 텐서
G = np.where(cn > 0, tot / np.maximum(cn, 1), np.nan).astype(np.float32)
del tot, cn
val = np.lib.format.open_memmap(f'{OUT}/val.npy', mode='w+', dtype=np.float32, shape=(N, T, len(VARS)))
meas = np.lib.format.open_memmap(f'{OUT}/meas.npy', mode='w+', dtype=np.uint8, shape=(N, T, len(VARS)))
tslm = np.lib.format.open_memmap(f'{OUT}/tslm.npy', mode='w+', dtype=np.uint8, shape=(N, T, len(VARS)))
ar = np.arange(T)
for a in range(0, N, 100_000):
    b = min(N, a + 100_000)
    w = G[base[a:b, None] + ar[None, :]]             # (n, 12, V)
    m = ~np.isnan(w)
    last = np.where(m, ar[None, :, None], -1)
    last = np.maximum.accumulate(last, axis=1)
    val[a:b] = w; meas[a:b] = m
    tslm[a:b] = np.where(last >= 0, ar[None, :, None] - last, T + 1)
val.flush(); meas.flush(); tslm.flush()
open(f'{OUT}/variables.txt', 'w').write('\n'.join(VARS))
print(f'저장: {OUT} (표본 {N:,})', flush=True)
