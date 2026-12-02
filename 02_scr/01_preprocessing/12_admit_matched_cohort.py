"""
12_admit_matched_cohort: 중간안 B의 입실 후 경과 시간 맞춤 코호트 (보조 분석)
실행 위치: 저장소 루트.  python 02_scr/01_preprocessing/12_admit_matched_cohort.py   (DRY_RUN=1이면 표본 수와 분포만)

문제: 중간안 B의 음성 예측 시점은 투고본이 [입실 + 12 h + h, 퇴실 − h]에서 균등 추출한 것이라 입실 후 경과 시간 분포가 양성과 다르다
      (중앙값 6/12/24 h: 양성 30.0/32.5/35.1 h, 음성 36.6/44.3/61.2 h. 양성의 23/35/52%는 음성이 없는 경과 시간대에 있음).
방법
    양성: 중간안 B의 양성 그대로(예측 시점 T0 − h).
    음성 후보 체류: SOFA 수정 뒤에도 패혈증이고(E1) 투고본 쇼크도 늦은 쇼크도(E2) 아닌 체류 전체.
                    투고본에 뽑혔던 음성으로 한정하지 않는다. 판정은 11_hourly_cohort의 앞부분 코드를 그대로 실행해 얻는다(09_final_cohort의 플래그와 대조 포함).
    유효한 예측 시점 t: 입실 + 12 h ≤ t ≤ 퇴실 − h   (하한은 양성과 같게 입실 + 12 h. 투고본 음성 하한은 입실 + 12 h + h)
                        t 이전에 쇼크 기준 세 가지를 이미 충족하지 않음 (X1), t에 승압제 투여 중이 아님 (X2)
    맞춤: 양성의 입실 후 경과 시간 u = t − 입실을 크기순으로 N_BINS(10)개 구간으로 같은 수씩 나눈다.
          음성 체류마다 구간 하나를 배정하되 구간별 음성 수의 비율이 양성과 같게 한다(빈도 맞춤).
          체류는 그 구간의 양성 u 값 가운데 자기에게 유효한 값이 하나라도 있을 때만 그 구간에 배정될 수 있다.
          배정은 후보가 적은 뒤쪽 구간부터 무작위(시드 42). 배정된 구간의 유효한 양성 u 값 하나를 무작위로 골라 t = 입실 + u.
    음성 수: 중간안 B의 음성 수와 같게 해 양성 비율을 주 분석과 같게 둔다. 그 수를 구간 비율대로 배정할 수 없으면 가능한 최대 수.
    특징: 06_features.py의 extract_features_vectorized를 그대로 실행. 양성의 특징은 중간안 B 파일 그대로.

출력: 01_data/26_model_input_midB_tm/ cohort_horizon_{h}h_midB_tm.csv, features_4ch_horizon_{h}h_midB_tm.csv, summary.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf8')
MIDB = Path('01_data/23_model_input_midB')
OUT = Path('01_data/26_model_input_midB_tm')
OUT.mkdir(parents=True, exist_ok=True)
SEED, N_BINS = 42, int(os.environ.get('N_BINS', '10'))
DRY = os.environ.get('DRY_RUN') == '1'

# 11_hourly_cohort의 판정 부분(체류 표 st, c12, late, met, merged)을 그대로 실행. 09_final_cohort의 플래그와 대조하는 assert가 들어 있다.
src34 = Path('02_scr/01_preprocessing/11_hourly_cohort.py').read_text(encoding='utf-8')
g34 = {'__name__': 'm34'}
os.environ.pop('CHECK_ONLY', None)
exec(compile(src34.split('# ================================================================ 표본 표')[0], '11_hourly_cohort.py(판정)', 'exec'), g34)
st, c12, late, met, merged, H = g34['st'], g34['c12'], g34['late'], g34['met'], g34['merged'], g34['H']
for k in ('tot', 'cn', 'mp', 'lab'):
    g34.pop(k, None)
W = 12 * H

icu_h = pd.read_csv('01_data/01_processed_files/icustays.csv', sep='|', usecols=['stay_id', 'hadm_id'])
sofa_sc = pd.read_csv('01_data/02_sepsis_shock/sofa_windowed.csv', sep='|', usecols=['stay_id', 'sofa_score'])
pool = st[st.stay_id.isin(c12) & ~st.stay_id.isin(late) & st.shock_time.isna()].merge(icu_h, on='stay_id').merge(sofa_sc, on='stay_id')
pool = pool.rename(columns={'intime': 'intime_ts', 'outtime': 'outtime_ts'}).sort_values('stay_id').reset_index(drop=True)
pool['met'] = pool.stay_id.map(met).fillna(np.inf)
print(f'음성 후보 체류 {len(pool):,}', flush=True)


def q(x):
    return np.percentile(x, [10, 25, 50, 75, 90])


def ks(a, b):
    """두 표본 경험분포함수의 최대 차이"""
    a, b = np.sort(a), np.sort(b); g = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, g, 'right') / len(a) - np.searchsorted(b, g, 'right') / len(b)).max())


def vaso_running(sid, t):
    s = merged.get(sid)
    if s is None:
        return np.zeros(len(t), bool)
    j = np.searchsorted(s[:, 0], t, side='right') - 1
    return (j >= 0) & (t <= s[np.clip(j, 0, None), 1])


cohorts, summ = {}, []
rng = np.random.default_rng(SEED)
for h in (6, 12, 24):
    c = pd.read_csv(MIDB / f'cohort_horizon_{h}h_midB.csv')
    KEEP = list(c.columns)
    pos, neg0 = c[c.label == 1].copy(), c[c.label == 0]
    assert not pos.stay_id.isin(pool.stay_id).any()
    up = np.sort((pos.prediction_time - pos.intime_ts).values)                       # 양성의 입실 후 경과 시간(초), 크기순
    parts = np.array_split(np.arange(len(up)), N_BINS)
    s_k = np.array([p[0] for p in parts]); e_k = np.array([p[-1] + 1 for p in parts])
    share = (e_k - s_k) / len(up)
    # V[i, j]: 후보 체류 i에서 t = 입실 + up[j] 가 유효한 예측 시점인가
    t = pool.intime_ts.values[:, None] + up[None, :]
    V = (up[None, :] >= W) & (t <= (pool.outtime_ts.values - h * H)[:, None]) & (t < pool.met.values[:, None])
    for i in np.flatnonzero(pool.stay_id.isin(merged.keys()).values & V.any(axis=1)):
        V[i] &= ~vaso_running(pool.stay_id.values[i], t[i])
    del t
    elig = np.stack([V[:, s:e].any(axis=1) for s, e in zip(s_k, e_k)], axis=1)

    def assign(n_total, gen):
        need = np.floor(share * n_total).astype(int)
        need[np.argsort(-(share * n_total - need), kind='stable')[:n_total - need.sum()]] += 1
        used = np.zeros(len(pool), bool); bin_of = np.full(len(pool), -1)
        for kb in range(N_BINS - 1, -1, -1):                                         # 후보가 적은 뒤쪽 구간부터
            cand = np.flatnonzero(elig[:, kb] & ~used)
            if len(cand) < need[kb]:
                return None
            pick = gen.choice(cand, need[kb], replace=False); used[pick] = True; bin_of[pick] = kb
        return bin_of

    n_main = len(neg0)
    L, R = 0, int(elig.any(axis=1).sum())
    while L < R:
        M = (L + R + 1) // 2
        L, R = (M, R) if assign(M, np.random.default_rng(SEED)) is not None else (L, M - 1)
    n_max = L
    n_total = min(n_main, n_max)
    bin_of = assign(n_total, rng)
    assert bin_of is not None
    sel = np.flatnonzero(bin_of >= 0)
    u = np.empty(len(sel))
    for a, i in enumerate(sel):
        js = s_k[bin_of[i]] + np.flatnonzero(V[i, s_k[bin_of[i]]:e_k[bin_of[i]]])
        u[a] = up[rng.choice(js)]
    neg = pool.iloc[sel].copy()
    neg['prediction_time'] = neg.intime_ts.values + u; neg['label'] = 0; neg['shock_time'] = np.nan
    neg['input_start'] = neg.prediction_time - W; neg['input_end'] = neg.prediction_time
    pt = neg.prediction_time.values
    assert ((pt >= neg.intime_ts.values + W) & (pt <= neg.outtime_ts.values - h * H) & (pt < neg.met.values)).all()
    assert not any(vaso_running(s, np.array([p]))[0] for s, p in zip(neg.stay_id.values, pt))
    m = pd.concat([pos[KEEP], neg[KEEP]]).sort_values('stay_id').reset_index(drop=True)
    assert m.stay_id.is_unique
    cohorts[h] = m
    t_adm = lambda d: ((d.prediction_time - d.intime_ts) / H).values
    t_on = lambda d: ((d.prediction_time - d.onset_time) / H).values
    r = dict(horizon=h, n_pos=len(pos), n_neg_main=n_main, n_neg_max=n_max, n_neg_matched=len(neg), pos_rate=len(pos) / len(m),
             patients=int(m.subject_id.nunique()), neg_stays_matchable=int(elig.any(axis=1).sum()),
             neg_also_in_main_cohort=int(neg.stay_id.isin(neg0.stay_id).sum()),
             ks_admit_main=ks(t_adm(pos), t_adm(neg0)), ks_admit_matched=ks(t_adm(pos), t_adm(neg)),
             ks_onset_main=ks(t_on(pos), t_on(neg0)), ks_onset_matched=ks(t_on(pos), t_on(neg)))
    for nm, d in [('pos', pos), ('neg_main', neg0), ('neg_matched', neg)]:
        for lab, x in [('admit', t_adm(d)), ('onset', t_on(d))]:
            r.update({f'{lab}_{nm}_p{p}': val for p, val in zip((10, 25, 50, 75, 90), q(x))})
    summ.append(r)
    f1 = lambda x: '/'.join(f'{z:.1f}' for z in q(x))
    print(f'[시계 {h}h] 양성 {len(pos):,}, 맞춤 음성 {len(neg):,} (중간안 B 음성 {n_main:,}, 배정 가능한 최대 {n_max:,}, 배정 가능 체류 {r["neg_stays_matchable"]:,}), '
          f'양성 비율 {r["pos_rate"]:.1%}, 환자 {r["patients"]:,}\n'
          f'    입실 후 시간 10/25/50/75/90 백분위: 양성 {f1(t_adm(pos))} | 중간안 B 음성 {f1(t_adm(neg0))} (KS {r["ks_admit_main"]:.3f}) | 맞춤 음성 {f1(t_adm(neg))} (KS {r["ks_admit_matched"]:.3f})\n'
          f'    τinf 후 시간  10/25/50/75/90 백분위: 양성 {f1(t_on(pos))} | 중간안 B 음성 {f1(t_on(neg0))} (KS {r["ks_onset_main"]:.3f}) | 맞춤 음성 {f1(t_on(neg))} (KS {r["ks_onset_matched"]:.3f})', flush=True)
    del V
pd.DataFrame(summ).to_csv(OUT / ('summary_dry.csv' if DRY else 'summary.csv'), index=False, encoding='utf-8-sig')
if DRY:
    raise SystemExit

# ---------------------------------------------------------------- 특징: 06_features의 함수로 음성만 추출, 양성은 중간안 B 파일 그대로
src07 = Path('02_scr/01_preprocessing/06_features.py').read_text(encoding='utf-8')
ns = {}
exec(compile(src07.split("if __name__ == '__main__':")[0], '06_features.py', 'exec'), ns)
extract = ns['extract_features_vectorized']
for h, m in cohorts.items():
    old = pd.read_csv(MIDB / f'features_4ch_horizon_{h}h_midB.csv')
    FCOLS = list(old.columns)
    neg = m[m.label == 0]
    nf = extract(neg)[FCOLS]
    assert (nf.stay_id.values == neg.stay_id.values).all()
    if h == 6:                                   # 추출 함수 대조: 중간안 B 음성 2,000건을 다시 뽑아 파일과 비교
        cb = pd.read_csv(MIDB / f'cohort_horizon_{h}h_midB.csv')
        chk = cb[cb.label == 0].sample(2000, random_state=0)
        a = extract(chk).set_index('stay_id').sort_index(); b = old.set_index('stay_id').loc[a.index, a.columns]
        diff = float(np.nanmax(np.abs(a.values.astype(float) - b.values.astype(float))))
        assert diff < 1e-6 and (a.isna().values == b.isna().values).all(), f'특징 재추출이 중간안 B 파일과 다름 ({diff})'
        print(f'대조 통과: 특징 재추출 2,000건 최대 차이 {diff:.1e}', flush=True)
    feat = pd.concat([old[old.label == 1][FCOLS], nf]).sort_values('stay_id').reset_index(drop=True)
    assert (feat.stay_id.values == m.stay_id.values).all() and (feat.label.values == m.label.values).all()
    assert np.allclose(feat.prediction_time, m.prediction_time)
    m.to_csv(OUT / f'cohort_horizon_{h}h_midB_tm.csv', index=False)
    feat.to_csv(OUT / f'features_4ch_horizon_{h}h_midB_tm.csv', index=False)
    print(f'[시계 {h}h] 표본 {len(feat):,} 저장 완료', flush=True)
