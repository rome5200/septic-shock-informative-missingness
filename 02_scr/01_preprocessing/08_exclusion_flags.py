"""
점검 08_exclusion_flags (읽기 전용: 원본 데이터·결과 파일은 바꾸지 않음, 재학습 없음)

목적: v3 코호트 계획(C1~C4, 규칙 ②·③·④)을 구현하기 전에 반대 입장에서 검증하기 위한 수치
  A. 평가 단계 근사: 원고 OOF 예측(LSTM 6조합, 구조 비교)에 v3 제외 규칙을 차례로 적용해
     xt 대비 xt+mt+Δt 증분이 어떻게 바뀌는지(환자 군집 부트스트랩 95% CI). 음성 p 재추출·하한 변경(C4)·
     재학습은 흉내 낼 수 없으므로 '방향 점검'용
  B. 규칙 ④가 젖산 결측 신호에 주는 영향: 군별 관찰창 안 젖산 측정 비율, ④ 제외 음성의 예측 위험
  C. 쇼크 시작이 '이미 진행 중인 승압제 투여 중간'에 잡히는지: vaso.csv 행 단위 구간을 1 h 이내 간격으로
     병합했을 때 τshock 행보다 앞서 시작된 연속 투여가 있는 양성 비율, p 시점 투여 중 비율 (v3 남는 양성 기준)
  D. 음성 라벨 오염: τinf 이전에 시작한 구간을 포함해 (p, p + h] 안에 쇼크 기준(04_shock_onset 규칙)을 충족하거나
     판정 불가(젖산 미측정)인 구간이 있는 음성 수 (C3을 'τinf 이후 쇼크 없음'으로 해석할 때 남는 오염)
  E. SOFA 소변량: 원고(창 합계 ÷ 3일) / C1(창 합계 ÷ 창 안 ICU 시간, 24 h 미만 미판정) /
     mimic-code 방식(각 소변 기록에서 직전 24 h 합계 ÷ 관측 시간 × 24, 관측 시간 22~30 h일 때만)
     으로 패혈증 판정 수 비교 (GCS는 세 점수 모두 있는 기록만, C2)

입력 (모두 읽기 전용)
  03_result/review_r2m1_prior_shock/r04_sample_flags.csv (INF = 규칙 ③)
출력: 03_result/review_v3_verification/ r06_*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.stdout.reconfigure(encoding='utf8')
DATA = '01_data'
PF = f'{DATA}/01_processed_files'
OUT = Path('03_result/review_v3_verification')
OUT.mkdir(parents=True, exist_ok=True)
H = 3600
HS = [6, 12, 24]
NB = 1000
SEED = 20261112
MAP_IDS = [220052, 220181, 225312]
LAC_IDS = [50813, 52442]
# [GitHub release] Optional: out-of-fold predictions of the originally submitted models (parts A-D only).
OOF_CH = f'{DATA}/05_manuscript_outputs/groupkfold/channel_archlstm/oof_probs_h{{h}}.csv'
OOF_AR = f'{DATA}/05_manuscript_outputs/groupkfold/architecture_x_vs_full_grudstd/oof_probs_h{{h}}.csv'
HAVE_OOF = all(Path(t.format(h=h)).exists() for t in (OOF_CH, OOF_AR) for h in HS)


def ts(s):
    return (pd.to_datetime(s) - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')


def any_in(a, lo, hi):
    return a is not None and bool(((a >= lo) & (a <= hi)).any())


# ================================================================ 데이터
icu = pd.read_csv(f'{PF}/icustays.csv', sep='|', usecols=['subject_id', 'stay_id', 'intime', 'outtime'])
icu['intime_ts'], icu['outtime_ts'] = ts(icu.intime), ts(icu.outtime)
onset = pd.read_csv(f'{DATA}/02_sepsis_shock/onset.csv', sep='|')
sofa = pd.read_csv(f'{DATA}/02_sepsis_shock/sofa_windowed.csv', sep='|')
coh = {h: pd.read_csv(f'{DATA}/03_model_input/cohort_horizon_{h}h_v2.csv') for h in HS}
flags = pd.read_csv('03_result/review_r2m1_prior_shock/r04_sample_flags.csv')
ids = set().union(*[set(c.stay_id) for c in coh.values()])
om = onset.set_index('stay_id').onset_time
sep_ids = set(sofa.loc[sofa.sofa_criteria == 1, 'stay_id'])

print('MAP·젖산 읽는 중', flush=True)
mp = []
for ch in pd.read_csv(f'{PF}/chartevents.csv', sep='|', usecols=['stay_id', 'charttime', 'itemid', 'valuenum'],
                      chunksize=5_000_000):
    ch = ch[ch.itemid.isin(MAP_IDS) & ch.stay_id.isin(ids)]
    mp.append(ch[(ch.valuenum >= 20) & (ch.valuenum < 65)][['stay_id', 'charttime']])
mpg = {k: np.sort(g.charttime.values) for k, g in pd.concat(mp).groupby('stay_id')}
labs = []
for f, tc in [('labs_ce.csv', 'charttime'), ('labs_le.csv', 'timestp')]:
    for ch in pd.read_csv(f'{PF}/{f}', sep='|', chunksize=5_000_000):
        ch = ch.rename(columns={tc: 'charttime'})
        labs.append(ch[ch.itemid.isin(LAC_IDS + [50912])][['stay_id', 'charttime', 'itemid', 'valuenum']])
labs = pd.concat(labs).dropna(subset=['valuenum'])
la = labs[labs.itemid.isin(LAC_IDS) & labs.stay_id.isin(ids) & (labs.valuenum > 0) & (labs.valuenum <= 30)]
lany = {k: np.sort(g.charttime.values) for k, g in la.groupby('stay_id')}
lhi = {k: np.sort(g.charttime.values) for k, g in la[la.valuenum > 2].groupby('stay_id')}

vaso_all = pd.read_csv(f'{PF}/vaso.csv', sep='|', usecols=['stay_id', 'starttime', 'endtime'])
vaso_all = vaso_all[vaso_all.stay_id.isin(ids)].sort_values(['stay_id', 'starttime'])

# ================================================================ 구간 판정 (τinf 제한 없음, 04_shock_onset 규칙)
# 각 vaso.csv 행: status = shock(충족) / undet(MAP<65 있으나 젖산 측정 없음) / no, t_shock = max(st, 첫 MAP<65)
ep_rows = []
for sid, g in vaso_all.groupby('stay_id'):
    m = mpg.get(sid)
    for st, en in zip(g.starttime.values, g.endtime.values):
        status, tsh = 'no', np.nan
        if m is not None:
            mh = m[(m >= st - 6 * H) & (m <= en)]
            if len(mh):
                if any_in(lhi.get(sid), st - 24 * H, st + 24 * H):
                    status, tsh = 'shock', max(st, mh.min())
                elif not any_in(lany.get(sid), st - 24 * H, st + 24 * H):
                    status = 'undet'
        ep_rows.append((sid, st, en, status, tsh))
EP = pd.DataFrame(ep_rows, columns=['stay_id', 'st', 'en', 'status', 'tshock'])
EP['on'] = EP.stay_id.map(om)
EP['post'] = EP.st >= EP.on

# 원고 쇼크 재현 + ④ 중도절단
post = EP[EP.post]
shock_rep, censor, censor_st, shock_row_st = {}, {}, {}, {}
for sid, g in post.groupby('stay_id'):
    c, cs = np.inf, np.inf
    for st, stt, tsh in zip(g.st.values, g.status.values, g.tshock.values):
        if stt == 'shock':
            shock_rep[sid], shock_row_st[sid] = tsh, st
            break
        if stt == 'undet':
            c, cs = min(c, st - 6 * H), min(cs, st)
    if c < np.inf:
        censor[sid], censor_st[sid] = c, cs
shock_rep, censor, censor_st = pd.Series(shock_rep), pd.Series(censor, dtype=float), pd.Series(censor_st, dtype=float)

# 상한 없는 τinf 이후 쇼크 (C3 대상: 72 h 초과)
late = {}
for sid, t in shock_rep.items():
    if (t - om.get(sid, np.nan)) / H > 72:
        late[sid] = t
late = pd.Series(late, dtype=float)
print(f'τinf 이후 상한 없는 쇼크 {len(shock_rep):,}, 72 h 초과 {len(late):,} (코호트 체류 기준)', flush=True)

# ================================================================ E. SOFA (C1·C2·mimic-code 방식)
print('E. SOFA 재계산', flush=True)
B, A = 48 * H, 24 * H
win = onset.merge(icu[['stay_id', 'intime_ts', 'outtime_ts']], on='stay_id')
win['lo'], win['hi'] = win.onset_time - B, win.onset_time + A
win['icu_h'] = ((np.minimum(win.hi, win.outtime_ts) - np.maximum(win.lo, win.intime_ts)).clip(lower=0)) / H


def in_win(ev):
    e = ev.merge(win[['stay_id', 'lo', 'hi']], on='stay_id')
    return e[(e.charttime >= e.lo) & (e.charttime <= e.hi)]


def crea_s(x):
    return 4 if x >= 5 else 3 if x >= 3.5 else 2 if x >= 2 else 1 if x >= 1.2 else 0


def uo_s(r):
    return 4 if r < 200 else 3 if r < 500 else np.nan


def gcs_s(x):
    return 4 if x < 6 else 3 if x < 10 else 2 if x < 13 else 1 if x < 15 else 0


crea = in_win(labs[labs.itemid == 50912])
crea = crea.assign(s=crea.valuenum.map(crea_s)).groupby('stay_id').s.max().rename('crea')
uo_raw = pd.read_csv(f'{PF}/uo.csv', sep='|')
uo_raw = uo_raw[uo_raw.stay_id.isin(set(onset.stay_id))]
uo = in_win(uo_raw).groupby('stay_id').value.sum().rename('uo_ml').to_frame().join(win.set_index('stay_id').icu_h)
uo['s_orig'] = (uo.uo_ml / 3.0).map(uo_s)
uo['s_c1'] = (uo.uo_ml / (uo.icu_h / 24)).where(uo.icu_h >= 24).map(uo_s)
# mimic-code urine_output_rate + sofa: 각 기록 시각에서 직전 24 h(그 기록 포함) 합계와 관측 시간
# 관측 시간 = 각 기록의 '직전 기록 이후 경과'(첫 기록은 입실 이후) 합계. 22~30 h일 때만 rate = 합계/관측시간×24
u = uo_raw.merge(icu[['stay_id', 'intime_ts']], on='stay_id').groupby(['stay_id', 'charttime'], as_index=False).agg(
    value=('value', 'sum'), intime_ts=('intime_ts', 'first')).sort_values(['stay_id', 'charttime'])
u['prev'] = u.groupby('stay_id').charttime.shift(1)
u['tm'] = (u.charttime - u.prev.fillna(u.intime_ts)) / H
rates = []
for sid, g in u.groupby('stay_id'):
    t, v, tm = g.charttime.values, g.value.values, g.tm.values
    cv, ctm = np.concatenate([[0], np.cumsum(v)]), np.concatenate([[0], np.cumsum(tm)])
    j0 = np.searchsorted(t, t - 24 * H, side='right')          # 직전 24 h: (t − 24 h, t]
    k = np.arange(len(t)) + 1
    s24, tm24 = cv[k] - cv[j0], ctm[k] - ctm[j0]
    ok = (tm24 >= 22) & (tm24 <= 30)
    rates.append(pd.DataFrame({'stay_id': sid, 'charttime': t[ok], 'rate': s24[ok] / tm24[ok] * 24}))
rates = pd.concat(rates)
r_w = in_win(rates)
uo_std = r_w.assign(s=r_w.rate.map(uo_s)).groupby('stay_id').s.max().rename('s_std')
ren = pd.concat([crea, uo[['s_orig', 's_c1']], uo_std], axis=1)
for k in ['orig', 'c1', 'std']:
    ren[f'renal_{k}'] = ren[['crea', f's_{k}']].max(axis=1)

g = pd.read_csv(f'{PF}/gcs_raw_extract.csv', usecols=['stay_id', 'charttime', 'itemid', 'valuenum'])
g['charttime'] = ts(g.charttime)
g = g.pivot_table(index=['stay_id', 'charttime'], columns='itemid', values='valuenum', aggfunc='first').reset_index()
g['n_comp'] = g[[220739, 223900, 223901]].notna().sum(axis=1)
g['tot'] = g[[220739, 223900, 223901]].sum(axis=1, min_count=1)
g = in_win(g)
gc = g[g.n_comp == 3]
neuro_full = gc.assign(s=gc.tot.map(gcs_s)).groupby('stay_id').s.max().rename('neuro_full')
S = sofa.set_index('stay_id').join([ren[['renal_orig', 'renal_c1', 'renal_std']], neuro_full])
print(f'  재현: 신장 원고 일치 {(S.renal_orig.fillna(-1) == S.sofa_renal.fillna(-1)).mean():.2%}')
cols = ['sofa_resp', 'sofa_neuro', 'sofa_cardio', 'sofa_liver', 'sofa_renal', 'sofa_hema']
sep_sets = {}
erows = []
for name, rep in [('원고', {}), ('C1', {'sofa_renal': 'renal_c1'}), ('C1+C2', {'sofa_renal': 'renal_c1', 'sofa_neuro': 'neuro_full'}),
                  ('mimic소변', {'sofa_renal': 'renal_std'}), ('mimic소변+C2', {'sofa_renal': 'renal_std', 'sofa_neuro': 'neuro_full'})]:
    X = S[cols].copy()
    for k, c in rep.items():
        X[k] = S[c]
    new = set(X.index[X.sum(axis=1, min_count=1) >= 2])
    sep_sets[name] = new
    erows.append(dict(rule=name, sepsis=len(new), lost_vs_orig=len(sep_ids - new), gained_vs_orig=len(new - sep_ids)))
E = pd.DataFrame(erows)
c12, std2 = sep_sets['C1+C2'], sep_sets['mimic소변+C2']
E = pd.concat([E, pd.DataFrame([dict(rule='C1+C2 vs mimic소변+C2 불일치', sepsis=len(c12 ^ std2),
                                     lost_vs_orig=len(c12 - std2), gained_vs_orig=len(std2 - c12))])])
# 소변량 점수가 3~4점인 의심 감염 stay 비율: 원고/C1/mimic
for k in ['orig', 'c1', 'std']:
    E.loc[len(E)] = dict(rule=f'소변 3-4점 stay 수({k})', sepsis=int(ren[f's_{k}'].notna().sum()), lost_vs_orig=np.nan,
                         gained_vs_orig=np.nan)
E.to_csv(OUT / 'r06_E_sofa_uo.csv', index=False, encoding='utf-8-sig')
print(E.to_string(index=False), flush=True)

# ================================================================ 표본별 플래그
subj = icu.set_index('stay_id').subject_id
merged = {}   # stay -> 병합 투여 구간 배열 (1 h 이내 간격 병합)
for sid, gg in vaso_all.groupby('stay_id'):
    segs = []
    for st, en in zip(gg.starttime.values, gg.endtime.values):
        if segs and st <= segs[-1][1] + 1 * H:
            segs[-1][1] = max(segs[-1][1], en)
        else:
            segs.append([st, en])
    merged[sid] = np.array(segs, dtype=float)


def running_since(sid, t):
    """t에 투여 중인 병합 구간이 있으면 그 시작 시각, 없으면 nan"""
    s = merged.get(sid)
    if s is None:
        return np.nan
    k = (s[:, 0] <= t) & (s[:, 1] >= t)
    return s[k, 0].min() if k.any() else np.nan


EPg = {k: g for k, g in EP.groupby('stay_id')}
allrows = []
for h in HS:
    c = coh[h].merge(flags[flags.horizon_h == h][['stay_id', 'INF']], on='stay_id', validate='one_to_one')
    feat = pd.read_csv(f'{DATA}/03_model_input/features_4ch_horizon_{h}h_v2.csv',
                       usecols=['stay_id', 'label'] + [f'Lactate_t{i:02d}_meas' for i in range(12)])
    df = feat[['stay_id', 'label']].copy()
    df['lac_meas'] = (feat[[f'Lactate_t{i:02d}_meas' for i in range(12)]].sum(axis=1) > 0).values
    if HAVE_OOF:
        ch = pd.read_csv(OOF_CH.format(h=h))
        ar = pd.read_csv(OOF_AR.format(h=h))
        assert (ch.label.values == feat.label.values).all() and (ar.label.values == feat.label.values).all()
        for col in ['x', 'x_m_dt']:
            df[f'lstm_{col}'] = ch[col].values
        for a in ['xgboost', 'grud']:
            for col in ['x', 'x_m_dt']:
                df[f'{a}_{col}'] = ar[f'{a}|{col}'].values
    df = df.merge(c[['stay_id', 'subject_id', 'prediction_time', 'onset_time', 'intime_ts', 'INF']], on='stay_id',
                  validate='one_to_one')
    p, pos = df.prediction_time.values, df.label.values == 1
    end = p + h * H
    df['h'] = h
    df['c12_lost'] = ~df.stay_id.isin(c12)
    df['std_lost'] = ~df.stay_id.isin(std2)
    df['late_neg'] = (~pos) & df.stay_id.isin(late.index)
    df['late_after_ph'] = df.late_neg & (df.stay_id.map(late) > end)
    cs = df.stay_id.map(censor).values
    df['r4'] = np.where(np.isnan(cs), False, cs < end)
    cst = df.stay_id.map(censor_st).values
    df['r4_st'] = np.where(np.isnan(cst), False, cst < end)          # c = st(−6 h 없이)로 바꿨을 때
    df['r2'] = p < df.onset_time.values
    # C: 승압제 연속 투여
    run_p, run_shock = [], []
    for sid, pp, lab in zip(df.stay_id.values, p, df.label.values):
        run_p.append(running_since(sid, pp))
        # 쇼크를 정한 vaso.csv 행의 시작 시각에 이미 (1 h 이내 간격으로 이어진) 투여가 진행 중이었는지
        run_shock.append(running_since(sid, shock_row_st.get(sid, np.nan) - 60) if lab == 1 else np.nan)
    df['vaso_at_p'] = ~np.isnan(np.array(run_p))
    df['vaso_hours_at_p'] = (p - np.array(run_p)) / H
    df['vaso_before_shock'] = ~np.isnan(np.array(run_shock))
    df['vaso_hours_before_shock'] = (p + h * H - np.array(run_shock)) / H   # 연속 투여 시작 → τshock
    if pos.any():
        rep = df.loc[pos, 'stay_id'].map(shock_rep)
        print(f'h={h}: 원고 쇼크 시각 재현 {(np.abs(rep.values - end[pos]) < 60).mean():.1%}', flush=True)
    # D: 음성의 (p, p+h] 안 쇼크 기준 충족 / 판정 불가 구간 (τinf 이전 포함)
    d_shock, d_undet, d_shock_pre = [], [], []
    for sid, pp, lab in zip(df.stay_id.values, p, df.label.values):
        e = EPg.get(sid)
        if lab == 1 or e is None:
            d_shock.append(False), d_undet.append(False), d_shock_pre.append(False)
            continue
        hit = (e.status == 'shock') & (e.tshock > pp) & (e.tshock <= pp + h * H)
        d_shock.append(bool(hit.any()))
        d_shock_pre.append(bool((hit & ~e.post).any()))
        d_undet.append(bool(((e.status == 'undet') & (e.st > pp) & (e.st <= pp + h * H)).any()))
    df['neg_shock_in_horizon'] = d_shock
    df['neg_shock_in_horizon_pre'] = d_shock_pre
    df['neg_undet_in_horizon'] = d_undet
    allrows.append(df)
D = pd.concat(allrows, ignore_index=True)
D.drop(columns=[c for c in D.columns if c.startswith(('lstm_', 'xgboost_', 'grud_'))]).to_csv(
    OUT / 'r06_sample_flags.csv', index=False, encoding='utf-8-sig')
print('표본 플래그 저장', flush=True)
if not HAVE_OOF:
    # [GitHub release] The submission-era OOF predictions are needed only for parts A-D below.
    # r06_sample_flags.csv (input of 09_final_cohort.py) and part E do not use them.
    print('submission-era OOF predictions not found: skipping parts A-D', flush=True)
    sys.exit(0)


# ================================================================ A. 평가 단계 근사 (환자 군집 부트스트랩)
def boot_gain(d, a, rng):
    y = d.label.values
    px, pf = d[f'{a}_x'].values, d[f'{a}_x_m_dt'].values
    sub = d.subject_id.values
    us, inv = np.unique(sub, return_inverse=True)
    base = dict(auroc_x=roc_auc_score(y, px), auroc_full=roc_auc_score(y, pf),
                auprc_x=average_precision_score(y, px), auprc_full=average_precision_score(y, pf))
    gr, gp = [], []
    for _ in range(NB):
        wpat = rng.multinomial(len(us), np.full(len(us), 1 / len(us)))
        w = wpat[inv].astype(float)
        if w[y == 1].sum() == 0:
            continue
        gr.append(roc_auc_score(y, pf, sample_weight=w) - roc_auc_score(y, px, sample_weight=w))
        gp.append(average_precision_score(y, pf, sample_weight=w) - average_precision_score(y, px, sample_weight=w))
    return dict(base, gain_auroc=base['auroc_full'] - base['auroc_x'], gain_auroc_lo=np.percentile(gr, 2.5),
                gain_auroc_hi=np.percentile(gr, 97.5), gain_auprc=base['auprc_full'] - base['auprc_x'],
                gain_auprc_lo=np.percentile(gp, 2.5), gain_auprc_hi=np.percentile(gp, 97.5),
                ci_width_auroc=np.percentile(gr, 97.5) - np.percentile(gr, 2.5))


rng = np.random.default_rng(SEED)
steps = [('S0 원고 전체', lambda d: np.ones(len(d), bool)),
         ('S1 +C1·C2', lambda d: ~d.c12_lost.values),
         ('S2 +C3', lambda d: ~d.c12_lost.values & ~d.late_neg.values),
         ('S3 +③', lambda d: ~d.c12_lost.values & ~d.late_neg.values & ~d.INF.astype(bool).values),
         ('S4 +④', lambda d: ~d.c12_lost.values & ~d.late_neg.values & ~d.INF.astype(bool).values & ~d.r4.values),
         ('S5 +②(음성은 p<τinf 제외로 근사)', lambda d: ~d.c12_lost.values & ~d.late_neg.values & ~d.INF.astype(bool).values
          & ~d.r4.values & ~d.r2.values),
         ('only ④', lambda d: ~d.r4.values),
         ('only ③', lambda d: ~d.INF.astype(bool).values)]
arows = []
for h in HS:
    d0 = D[D.h == h]
    for name, f in steps:
        d = d0[f(d0)]
        archs = ['lstm', 'xgboost', 'grud'] if name.startswith(('S0', 'S4', 'S5')) else ['lstm']
        for a in archs:
            r = boot_gain(d, a, rng)
            arows.append(dict(h=h, step=name, arch=a, n=len(d), pos=int(d.label.sum()), prev=d.label.mean(),
                              patients=d.subject_id.nunique(), **r))
        print(h, name, flush=True)
Ares = pd.DataFrame(arows)
Ares.to_csv(OUT / 'r06_A_eval_only_gain.csv', index=False, encoding='utf-8-sig')
pd.set_option('display.width', 250)
print(Ares.round(4).to_string(index=False))

# ================================================================ B·C·D 요약
brows = []
for h in HS:
    d = D[D.h == h]
    keep34 = ~d.c12_lost & ~d.late_neg & ~d.INF.astype(bool) & ~d.r4
    pos, neg = d.label == 1, d.label == 0
    groups = {'양성 전체': pos, '양성 v3(③④)': pos & keep34, '양성 v3(②③④)': pos & keep34 & ~d.r2,
              '음성 전체': neg, '음성 ④ 제외분': neg & d.r4, '음성 v3(③④)': neg & keep34,
              '음성 v3 중 p<τinf': neg & keep34 & d.r2}
    for gname, m in groups.items():
        x = d[m]
        brows.append(dict(h=h, group=gname, n=int(m.sum()), lac_meas_in_window=x.lac_meas.mean(),
                          vaso_at_p=x.vaso_at_p.mean(), vaso_hours_at_p_median=x.vaso_hours_at_p.median(),
                          vaso_before_shock=x.vaso_before_shock.mean() if gname.startswith('양성') else np.nan,
                          vaso_hours_before_shock_median=x.vaso_hours_before_shock.median() if gname.startswith('양성') else np.nan,
                          lstm_x_mean=x.lstm_x.mean(), lstm_full_mean=x.lstm_x_m_dt.mean(),
                          neg_shock_in_horizon=int(x.neg_shock_in_horizon.sum()),
                          neg_shock_in_horizon_pre=int(x.neg_shock_in_horizon_pre.sum()),
                          neg_undet_in_horizon=int(x.neg_undet_in_horizon.sum()),
                          late_after_ph=int(x.late_after_ph.sum()), r4_st_only=int((x.r4 & ~x.r4_st).sum()),
                          std_lost=int(x.std_lost.sum()), c12_lost=int(x.c12_lost.sum())))
Bres = pd.DataFrame(brows)
Bres.to_csv(OUT / 'r06_BCD_group_summary.csv', index=False, encoding='utf-8-sig')
print(Bres.round(3).to_string(index=False))
