"""
점검 07_prior_shock_flags (읽기 전용: 원본 데이터·결과 파일은 바꾸지 않음)

목적
    예측 시점 이전에 쇼크 판정 기준을 이미 충족했는지 확인.
    원고 코호트(시계 h = 6, 12, 24 h)의 각 표본에 대해 예측 시점 p(prediction_time) 이전에
    쇼크 판정 기준 세 가지(승압제 + MAP < 65 + 젖산 > 2)가 이미 모두 충족된 적이 있는지 계산한다.

쇼크 판정 규칙 (02_scr/01_preprocessing/04_shock_onset.py와 같음)
    승압제 구간 [st, en] 하나가 다음 두 조건을 모두 만족하면 쇼크 기준 충족
      - [st − 6 h, en] 안에 MAP < 65 기록 (itemid 220052, 220181, 225312, 20 ≤ 값 < 65)
      - [st − 24 h, st + 24 h] 안에 젖산 > 2 기록 (itemid 50813, 52442, 2 < 값 ≤ 30)
    구간의 쇼크 시각 = max(st, 창 안의 첫 MAP < 65)
    원고는 τinf 이후 시작 구간만, τinf + 72 h까지만 인정한다. 이 점검은 τinf 제한과 72 h 상한을 모두
    없애고 ICU 체류 전체의 구간을 본다.

지표 (표본 단위)
    DEF  정의 기준 : st < p 이고 쇼크 시각 ≤ p 인 충족 구간이 있음. 젖산은 정의대로 st ± 24 h이므로
                     p 이후의 젖산도 인정
    INF  정보 기준 : p까지 관측된 기록만으로 세 조건 충족. st ≤ p, 창 안의 첫 MAP < 65 ≤ p,
                     창 안의 첫 젖산 > 2 ≤ p. 충족 시각 = max(st, 첫 MAP < 65, 첫 젖산 > 2)
                     (INF ⊂ DEF: INF 충족 시각 ≥ 같은 구간의 DEF 쇼크 시각)
    *_PRE / *_POST : p 이전에 가장 먼저 충족된 구간이 τinf 이전(st < τinf) / 이후(st ≥ τinf)에 시작
                     (PRE + POST = 전체)
    *_ANYPOST      : τinf 이후에 시작한 충족 구간이 하나라도 있음 (양성에서는 0이어야 함, 아래 점검)
    시간 분포 : 양성에서 p − 처음 충족된 시각(h). 관찰창 [p − 12 h, p] 안 / 그 이전 비율
    선행 예측 양성 : INF를 한 번도 충족하지 않은 양성 수 (S2 민감도 실험의 규모 가늠)
    신뢰구간 : 시계 × 라벨별로 환자(subject_id)를 복원 추출하는 군집 부트스트랩 2,000회, 백분위 95% CI

점검 (assert)
    - 코호트 onset_time = onset.csv, 양성 shock_time = shock_concurrent.csv = p + h
    - 원고 규칙(τinf 이후 구간, 시작 순서대로 첫 충족 구간)을 이 스크립트의 구간 표로 재현하면
      양성의 shock_concurrent.csv 쇼크 시각과 같아야 함
    - 양성에서 τinf 이후 시작한 구간이 p 이전에 충족되면(DEF_ANYPOST) 원고 쇼크 시각(p + h)과 모순이므로 0

출력: 03_result/review_r2m1_prior_shock/
    r04_prior_shock_rates.csv, r04_time_since_first_met.csv, r04_true_ahead_positives.csv,
    r04_sample_flags.csv (표본별 지표; S2 민감도 실험 재사용용), fig1_prior_shock_criteria.(png|svg)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf8')

DATA = '01_data'
PF = '01_data/01_processed_files'
OUT = Path('03_result/review_r2m1_prior_shock')
OUT.mkdir(parents=True, exist_ok=True)
H = 3600
WIN = 12 * H
HORIZONS = [6, 12, 24]
N_BOOT = 2000
SEED = 20261112
MAP_IDS = [220052, 220181, 225312]
LAC_IDS = [50813, 52442]

# ---------------------------------------------------------------- 데이터
coh = {h: pd.read_csv(f'{DATA}/03_model_input/cohort_horizon_{h}h_v2.csv') for h in HORIZONS}
ids = set().union(*[set(c.stay_id) for c in coh.values()])
onset = pd.read_csv(f'{DATA}/02_sepsis_shock/onset.csv', sep='|').set_index('stay_id').onset_time
shock = pd.read_csv(f'{DATA}/02_sepsis_shock/shock_concurrent.csv', sep='|').set_index('stay_id').shock_time
icu = pd.read_csv(f'{PF}/icustays.csv', sep='|', usecols=['subject_id', 'stay_id']).set_index('stay_id').subject_id

print('원시 데이터 로딩...', flush=True)
mp = []
for ch in pd.read_csv(f'{PF}/chartevents.csv', sep='|', usecols=['stay_id', 'charttime', 'itemid', 'valuenum'],
                      chunksize=5_000_000):
    ch = ch[ch.itemid.isin(MAP_IDS) & ch.stay_id.isin(ids)]
    mp.append(ch[(ch.valuenum >= 20) & (ch.valuenum < 65)][['stay_id', 'charttime']])
mp = pd.concat(mp)
labs = []
for f, tc in [('labs_ce.csv', 'charttime'), ('labs_le.csv', 'timestp')]:
    for ch in pd.read_csv(f'{PF}/{f}', sep='|', chunksize=5_000_000):
        ch = ch[ch.itemid.isin(LAC_IDS) & ch.stay_id.isin(ids)].rename(columns={tc: 'charttime'})
        labs.append(ch[['stay_id', 'charttime', 'valuenum']])
lac_all = pd.concat(labs).dropna(subset=['valuenum'])
lac = lac_all[(lac_all.valuenum > 2.0) & (lac_all.valuenum <= 30)]
vaso = pd.read_csv(f'{PF}/vaso.csv', sep='|', usecols=['stay_id', 'starttime', 'endtime'])
vaso = vaso[vaso.stay_id.isin(ids)].dropna(subset=['starttime', 'endtime'])
print(f'MAP<65 {len(mp):,}건, 젖산>2 {len(lac):,}건, 승압제 구간 {len(vaso):,}개 (코호트 stay {len(ids):,})', flush=True)

# ---------------------------------------------------------------- 구간 표: 구간마다 DEF 쇼크 시각, INF 충족 시각
mpg = {k: np.sort(g.charttime.values.astype(float)) for k, g in mp.groupby('stay_id')}
lg = {k: np.sort(g.charttime.values.astype(float)) for k, g in lac.groupby('stay_id')}


def first_in(arr, lo, hi):
    """정렬된 arr에서 [lo, hi] 안의 첫 값(없으면 nan). lo, hi는 배열."""
    i = np.searchsorted(arr, lo, side='left')
    v = np.where(i < len(arr), arr[np.minimum(i, len(arr) - 1)], np.nan)
    return np.where(v <= hi, v, np.nan)


parts = []
for sid, g in vaso.groupby('stay_id'):
    m, l = mpg.get(sid), lg.get(sid)
    if m is None or l is None:
        continue
    st, en = g.starttime.values.astype(float), g.endtime.values.astype(float)
    m1 = first_in(m, st - 6 * H, en)                        # 창 안의 첫 MAP < 65
    l1 = first_in(l, st - 24 * H, st + 24 * H)              # 창 안의 첫 젖산 > 2
    ok = ~np.isnan(m1) & ~np.isnan(l1)
    if ok.any():
        parts.append(pd.DataFrame({'stay_id': sid, 'st': st[ok], 'en': en[ok],
                                   'def_t': np.maximum(st[ok], m1[ok]),
                                   'inf_t': np.maximum.reduce([st[ok], m1[ok], l1[ok]])}))
iv = pd.concat(parts, ignore_index=True)
iv['tau'] = iv.stay_id.map(onset)
iv['post'] = iv.st >= iv.tau
print(f'쇼크 기준을 충족한 승압제 구간 {len(iv):,}개 (stay {iv.stay_id.nunique():,}), τinf 이후 시작 {iv.post.mean():.1%}')

# 원고 규칙 재현: τinf 이후 구간을 시작 순서로 보아 첫 충족 구간의 쇼크 시각
ivp = iv[iv.post].sort_values(['stay_id', 'st', 'def_t'])
rep = ivp.groupby('stay_id').def_t.first()

# ---------------------------------------------------------------- 표본별 지표
def sample_flags(c):
    x = c[['stay_id', 'prediction_time']].reset_index().merge(iv, on='stay_id', how='inner')
    p = x.prediction_time
    out = pd.DataFrame(index=c.index)
    for b, cond, tcol in [('DEF', (x.st < p) & (x.def_t <= p), 'def_t'), ('INF', (x.st <= p) & (x.inf_t <= p), 'inf_t')]:
        y = x[cond].sort_values(['index', tcol])
        first = y.groupby('index').first()                   # p 이전에 가장 먼저 충족된 구간
        out[b] = c.index.isin(first.index)
        out[f'{b}_time'] = first[tcol].reindex(c.index)
        out[f'{b}_PRE'] = out[b] & ~first.post.reindex(c.index, fill_value=False).astype(bool)
        out[f'{b}_POST'] = out[b] & ~out[f'{b}_PRE']
        out[f'{b}_ANYPOST'] = c.index.isin(y.loc[y.post, 'index'])
    return out


def cluster_boot(df, cols, rng):
    """subject_id 군집 부트스트랩: 환자를 복원 추출해 여러 비율을 한꺼번에 다시 계산. (len(cols), 2) %"""
    g = df.groupby('subject_id')[cols].agg('sum')
    n = df.groupby('subject_id').size().reindex(g.index).values.astype(float)
    k = g.values.astype(float)
    m = len(g)
    est = np.empty((N_BOOT, len(cols)))
    for s in range(0, N_BOOT, 200):
        w = np.stack([np.bincount(rng.integers(0, m, m), minlength=m) for _ in range(min(200, N_BOOT - s))])
        est[s:s + len(w)] = (w @ k) / (w @ n)[:, None]
    return np.percentile(est, [2.5, 97.5], axis=0).T * 100


METRICS = ['DEF', 'DEF_PRE', 'DEF_POST', 'DEF_ANYPOST', 'INF', 'INF_PRE', 'INF_POST', 'INF_ANYPOST']
E_REF = {1: dict(vaso=58.5, lac_gt2=50.4, map_lt65=64.0), 0: dict(vaso=12.2, lac_gt2=5.5, map_lt65=49.9)}
lac_ag = {k: (g.charttime.values, g.valuenum.values) for k, g in lac_all.groupby('stay_id')}
mp_ag = {k: g.charttime.values for k, g in mp.groupby('stay_id')}
va_ag = {k: (g.starttime.values, g.endtime.values) for k, g in vaso.groupby('stay_id')}
EMPTY = (np.array([]), np.array([]))

rng = np.random.default_rng(SEED)
rate_rows, time_rows, ahead_rows, flag_parts = [], [], [], []
for h in HORIZONS:
    c = coh[h]
    pos = c.label == 1
    # 정의·식별자 대조
    assert np.allclose(c.input_end - c.prediction_time, 0) and np.allclose(c.prediction_time - c.input_start, WIN)
    assert (c.subject_id.values == icu.reindex(c.stay_id).values).all()
    assert np.allclose(c.onset_time, c.stay_id.map(onset))
    assert np.allclose(c.loc[pos, 'stay_id'].map(shock), c.loc[pos, 'shock_time'])
    assert np.allclose(c.loc[pos, 'shock_time'] - c.loc[pos, 'prediction_time'], h * H)
    # 원고 쇼크 시각 재현 (양성)
    r = c.loc[pos, 'stay_id'].map(rep)
    assert r.notna().all() and np.allclose(r, c.loc[pos, 'shock_time']), '원고 쇼크 규칙 재현 실패'

    f = sample_flags(c)
    # 양성: τinf 이후 구간이 p 이전에 충족되면 원고 쇼크 시각(p + h)과 모순
    assert not f.loc[pos, 'DEF_ANYPOST'].any() and not f.loc[pos, 'INF_ANYPOST'].any(), 'τinf 이후 구간이 p 이전 충족'
    assert not (f.INF & ~f.DEF).any() and (f.INF_time.dropna() >= f.DEF_time[f.INF]).all()
    c = c.join(f)

    e = []
    for sid, a, b in zip(c.stay_id.values, c.input_start.values, c.input_end.values):
        t, val = lac_ag.get(sid, EMPTY)
        m = mp_ag.get(sid, np.array([]))
        s_, e_ = va_ag.get(sid, EMPTY)
        e.append((((t >= a) & (t < b) & (val > 2.0)).any(), ((m >= a) & (m < b)).any(), ((s_ < b) & (e_ > a)).any()))
    c = c.join(pd.DataFrame(e, index=c.index, columns=['lac_gt2', 'map_lt65', 'vaso']))
    chk = c.groupby('label')[['vaso', 'lac_gt2', 'map_lt65']].mean() * 100
    print(f'\n[h={h}] 관찰창 안 지표 (%)' + (' (기준값: 6 h)' if h == 6 else ''))
    print(chk.round(1).to_string())
    if h == 6:
        for lab, ref in E_REF.items():
            for k_, v_ in ref.items():
                assert abs(chk.loc[lab, k_] - v_) < 0.06, f'E절 불일치 label={lab} {k_}: {chk.loc[lab, k_]:.2f} vs {v_}'

    for lab, name in [(1, '양성'), (0, '음성')]:
        d = c[c.label == lab]
        ci = cluster_boot(d, METRICS, rng)
        for j, mtr in enumerate(METRICS):
            rate_rows.append(dict(horizon_h=h, label=lab, group=name, metric=mtr, n_stays=len(d),
                                  n_patients=d.subject_id.nunique(), k=int(d[mtr].sum()),
                                  pct=d[mtr].mean() * 100, ci_lo=ci[j, 0], ci_hi=ci[j, 1]))
    d = c[pos]
    for b in ['DEF', 'INF']:
        t = ((d.prediction_time - d[f'{b}_time']) / H).dropna()
        q = t.quantile([.25, .5, .75])
        time_rows.append(dict(horizon_h=h, basis=b, n=len(t), median=q[.5], p25=q[.25], p75=q[.75],
                              pct_within_window=(t <= 12).mean() * 100, pct_before_window=(t > 12).mean() * 100,
                              pct_pos_within_window=(t <= 12).sum() / len(d) * 100,
                              pct_pos_before_window=(t > 12).sum() / len(d) * 100))
    never = d[~d.INF]
    ahead_rows.append(dict(horizon_h=h, n_pos=len(d), n_pos_patients=d.subject_id.nunique(),
                           n_never_inf=len(never), pct_never_inf=len(never) / len(d) * 100,
                           n_never_inf_patients=never.subject_id.nunique(),
                           n_never_def=int((~d.DEF).sum()), pct_never_def=(~d.DEF).mean() * 100,
                           n_never_inf_and_no_vaso_in_window=int((~d.INF & ~d.vaso).sum())))
    flag_parts.append(c[['stay_id', 'subject_id', 'label', 'prediction_time', 'onset_time'] + METRICS
                        + ['DEF_time', 'INF_time']].assign(horizon_h=h))

rates = pd.DataFrame(rate_rows)
tsum = pd.DataFrame(time_rows)
ahead = pd.DataFrame(ahead_rows)
rates.to_csv(OUT / 'r04_prior_shock_rates.csv', index=False, encoding='utf-8-sig', float_format='%.2f')
tsum.to_csv(OUT / 'r04_time_since_first_met.csv', index=False, encoding='utf-8-sig', float_format='%.2f')
ahead.to_csv(OUT / 'r04_true_ahead_positives.csv', index=False, encoding='utf-8-sig', float_format='%.2f')
pd.concat(flag_parts).to_csv(OUT / 'r04_sample_flags.csv', index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------- stdout 표
print('\n=== 예측 시점 이전 쇼크 기준 충족 (%, 환자 군집 부트스트랩 95% CI, 2,000회)')
print('DEF = 정의 기준, INF = 정보 기준, _PRE/_POST = 처음 충족된 구간이 τinf 이전/이후 시작')
for h in HORIZONS:
    for lab in [1, 0]:
        rr = rates[(rates.horizon_h == h) & (rates.label == lab)].set_index('metric')
        cells = '  '.join(f'{m} {rr.loc[m, "pct"]:5.1f} ({rr.loc[m, "ci_lo"]:.1f}–{rr.loc[m, "ci_hi"]:.1f})'
                          for m in ['DEF', 'DEF_PRE', 'DEF_POST', 'INF', 'INF_PRE', 'INF_POST'])
        print(f'h={h:>2} {rr.group.iloc[0]} n={int(rr.n_stays.iloc[0]):>6,}: {cells}')
print('\n=== 양성: p − 처음 충족 시각 (h), 관찰창 [p − 12 h, p] 안/이전')
print(tsum.round(1).to_string(index=False))
print('\n=== 정보 기준으로 p 이전에 한 번도 충족하지 않은 양성 (선행 예측 양성)')
print(ahead.round(1).to_string(index=False))

# ---------------------------------------------------------------- 그림
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'figure.facecolor': '#ffffff', 'axes.facecolor': '#ffffff'})
POS_C, NEG_C = '#2a78d6', '#eb6834'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
BLAB = {'DEF': '정의 기준\n(젖산 ±24 h 인정)', 'INF': '정보 기준\n(p까지 관측된 기록만)'}

fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True)
x = np.arange(2)
bw = 0.34
for ax, h in zip(axes, HORIZONS):
    r = rates[rates.horizon_h == h]
    for off, lab, col, nm in [(-bw / 2 - 0.01, 1, POS_C, '양성'), (bw / 2 + 0.01, 0, NEG_C, '음성')]:
        rr = r[r.label == lab].set_index('metric').loc[['DEF', 'INF']]
        ax.bar(x + off, rr.pct, bw, color=col, label=nm, zorder=2, edgecolor='#ffffff', linewidth=1)
        ax.errorbar(x + off, rr.pct, yerr=[rr.pct - rr.ci_lo, rr.ci_hi - rr.pct], fmt='none',
                    ecolor=INK2, elinewidth=1, capsize=2.5, zorder=3)
        for xi, v, hi in zip(x + off, rr.pct, rr.ci_hi):
            ax.text(xi, hi + 1.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=7.5, color=INK, zorder=4)
    npos = int(r[r.label == 1].n_stays.iloc[0])
    nneg = int(r[r.label == 0].n_stays.iloc[0])
    ax.set_title(f'시계 {h} h\n(양성 n = {npos:,}, 음성 n = {nneg:,})', fontsize=9.5, color=INK)
    ax.set_xticks(x, [BLAB[b] for b in ['DEF', 'INF']], fontsize=8)
    ax.set_ylim(0, 50)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.tick_params(axis='x', length=0)
axes[0].set_ylabel('p 이전에 쇼크 기준을 이미 충족한 표본 (%)')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05), fontsize=8.5)
fig.text(0.01, -0.04, '쇼크 기준 = 승압제 구간 + [시작 - 6 h, 종료] 안 MAP < 65 + 시작 ± 24 h 안 젖산 > 2. p = 예측 시점. '
         '원고 정의의 τinf 제한과 72 h 상한을 없애고 ICU 체류 전체의 승압제 구간을 봄.\n'
         '오차 막대: 환자(subject_id) 군집 부트스트랩 95% CI (2,000회). 양성에서 p 이전에 충족된 구간은 모두 τinf 이전에 시작한 구간임 '
         '(τinf 이후 구간이 p 이전에 충족되면 원고 쇼크 시각과 모순).', fontsize=7.5, color=INK2, va='top')
fig.tight_layout()
for ext in ['png', 'svg']:
    fig.savefig(OUT / f'fig1_prior_shock_criteria.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)
print(f'\n저장: {OUT}')
