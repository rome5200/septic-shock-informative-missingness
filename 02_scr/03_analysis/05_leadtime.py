"""
분석 05_leadtime: 매시간 예측 설계의 선행 시간 구간별 성능 (04_bootstrap_hourly와 짝)
실행 위치: 저장소 루트.
    python 02_scr/03_analysis/05_leadtime.py <04_train_hourly의 OUT_DIR> <시계(쉼표)> [--base x] [--full x_m_dt] [--B 2000] [--edges 0,1,3,6,12,24] [--spec 0.90]

선행 시간 = T0 − t (쇼크 시각까지 남은 시간, 양성 시각에서만 정의. 매시간 설계의 라벨은 0 < T0 − t ≤ h).
양성 시각을 선행 시간 구간 (0, 1], (1, 3], (3, 6], (6, 12], (12, 24] h 가운데 시계 h 이하인 구간으로 나누고, 구간마다 아래를 낸다.
    auroc        그 구간의 양성 시각 대 음성 시각 전체. 음성은 모든 구간이 함께 쓰므로 구간 사이의 차이는 양성 쪽에서만 나온다
    sens_spec90  음성 시각 전체에서 특이도 90%가 되는 문턱(모델·조건마다 따로)을 넘는 양성 시각의 비율
    구간 'all'은 양성 시각 전체(auroc는 04_bootstrap_hourly의 값과 같아야 함)
    gain = full − base (기본 x → x_m_dt). 모델별로.
불확실성: 환자 단위 군집 부트스트랩(04_bootstrap_hourly와 같은 방식: 환자를 중복 허용으로 환자 수만큼 뽑고 뽑힌 환자의 모든 시각을 넣음, 시드 42).
    재표본을 행으로 펼치지 않고 환자별 뽑힌 횟수를 가중치로 써서 계산한다(같은 값, 훨씬 빠름). 백분위 95% CI,
    양측 p = min(1, 2·min((r_le+1)/(B+1), (r_ge+1)/(B+1))). p_holm은 auroc의 gain 가운데 'all'을 뺀 행 전체(모델 × 시계 × 구간)에 Holm 보정.
    구간 경계 0, 1, 3, 6, 12, 24 h는 실제 결과에 이 스크립트를 돌리기 전에 고정했다(--edges의 기본값. 바꾸지 말 것).
출력: <OUT_DIR>/leadtime_B{B}/leadtime_h{h}.csv, summary.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('oof_dir'); ap.add_argument('horizons')
ap.add_argument('--base', default='x'); ap.add_argument('--full', default='x_m_dt'); ap.add_argument('--B', type=int, default=2000)
ap.add_argument('--edges', default='0,1,3,6,12,24'); ap.add_argument('--spec', type=float, default=0.90)
ap.add_argument('--shock', default='01_data/07_sepsis_shock_v3/shock_v3.csv')
a = ap.parse_args()
D = Path(a.oof_dir); OUT = D / f'leadtime_B{a.B}'; OUT.mkdir(parents=True, exist_ok=True)
EDGES = [float(x) for x in a.edges.split(',')]
T0 = pd.read_csv(a.shock, sep='|').set_index('stay_id').shock_time
SENS = f'sens_spec{int(round(a.spec * 100))}'


def summarize(point, boot):
    boot = boot[~np.isnan(boot)]
    p = min(1.0, 2 * min(((boot <= 0).sum() + 1) / (len(boot) + 1), ((boot >= 0).sum() + 1) / (len(boot) + 1)))
    return point, np.percentile(boot, 2.5), np.percentile(boot, 97.5), p


class Scorer:
    """한 모델·조건의 점수에 대해, 환자 가중치가 주어지면 구간별 auroc와 민감도를 낸다. 음성 점수는 한 번만 정렬한다."""

    def __init__(self, score, y, pat, bins_of_pos):
        neg = np.flatnonzero(y == 0); self.pos = np.flatnonzero(y == 1)
        o = np.argsort(score[neg], kind='stable'); self.neg_pat = pat[neg][o]; sn = score[neg][o]
        sp = score[self.pos]
        self.left = np.searchsorted(sn, sp, 'left'); self.right = np.searchsorted(sn, sp, 'right')     # 양성 점수보다 낮은 / 낮거나 같은 음성 수
        self.pos_pat = pat[self.pos]; self.masks = bins_of_pos

    def __call__(self, w):
        cw = np.concatenate([[0.0], np.cumsum(w[self.neg_pat])]); wn = cw[-1]; wp = w[self.pos_pat]
        conc = cw[self.left] + 0.5 * (cw[self.right] - cw[self.left])                                   # 양성마다: 자기보다 낮은 음성의 가중치 합(동점은 절반)
        thr = np.searchsorted(cw, a.spec * wn, 'left')                                                  # 음성 가중치의 spec 분위 위치. 그 위치보다 위에 있는 양성을 탐지로 봄
        hit = self.left >= thr
        out = []
        for mk in self.masks:
            s = wp[mk].sum()
            out.append((np.nan, np.nan) if s == 0 else ((wp[mk] * conc[mk]).sum() / (s * wn), (wp[mk] * hit[mk]).sum() / s))
        return np.array(out)                                                                            # (구간 수, 2)


allr = []
for h in [int(x) for x in a.horizons.split(',')]:
    o = pd.read_csv(D / f'oof_h{h}.csv')
    models = sorted({c.split('|')[0] for c in o.columns if '|' in c})
    y = o.label.values.astype(int); pat = np.unique(o.subject_id.values, return_inverse=True)[1]; n_pat = pat.max() + 1   # 환자 번호순. 04_bootstrap_hourly와 같은 재표본이 됨
    lead = (o.stay_id.map(T0).values - o.t.values) / 3600.0
    assert not np.isnan(lead[y == 1]).any() and (lead[y == 1] > 0).all() and (lead[y == 1] <= h + 1e-9).all(), '양성 시각의 선행 시간이 (0, h]를 벗어남'
    lp = lead[y == 1]; stay_p = o.stay_id.values[y == 1]
    bins = [(lo, hi) for lo, hi in zip(EDGES[:-1], EDGES[1:]) if hi <= h]
    names = [f'{lo:g}-{hi:g}h' for lo, hi in bins] + ['all']
    masks = [(lp > lo) & (lp <= hi) for lo, hi in bins] + [np.ones(len(lp), bool)]
    assert sum(int(mk.sum()) for mk in masks[:-1]) == len(lp), '선행 시간 구간이 양성 시각 전체를 덮지 못함 (--edges 확인)'
    print(f'[시계 {h}h] 시각 {len(y):,}, 양성 시각 {int(y.sum()):,}, 환자 {n_pat:,}, 모델 {models}, 구간 ' + ', '.join(f'{nm} {int(mk.sum()):,}' for nm, mk in zip(names, masks)), flush=True)
    S = {(n, c): Scorer(o[f'{n}|{c}'].values, y, pat, masks) for n in models for c in (a.base, a.full)}
    one = np.ones(n_pat); point = {k: s(one) for k, s in S.items()}
    rng = np.random.default_rng(42); boot = {k: np.empty((a.B, len(masks), 2)) for k in S}
    for b in range(a.B):
        w = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat).astype(float)
        for k, s in S.items():
            boot[k][b] = s(w)
    rows = []
    for n in models:
        for j, nm in enumerate(names):
            for mi, metric in enumerate(('auroc', SENS)):
                pb, pf = point[(n, a.base)][j, mi], point[(n, a.full)][j, mi]
                bb, bf = boot[(n, a.base)][:, j, mi], boot[(n, a.full)][:, j, mi]
                g = summarize(pf - pb, bf - bb)
                rows.append(dict(horizon=h, lead_bin=nm, model=n, metric=metric, n_pos_times=int(masks[j].sum()), n_pos_stays=int(len(np.unique(stay_p[masks[j]]))),
                                 base=pb, base_ci_low=np.nanpercentile(bb, 2.5), base_ci_high=np.nanpercentile(bb, 97.5),
                                 full=pf, full_ci_low=np.nanpercentile(bf, 2.5), full_ci_high=np.nanpercentile(bf, 97.5),
                                 gain=g[0], gain_ci_low=g[1], gain_ci_high=g[2], p_two_sided=g[3]))
    r = pd.DataFrame(rows); r['n_times'] = len(y); r['n_patients'] = n_pat
    r.to_csv(OUT / f'leadtime_h{h}.csv', index=False); allr.append(r)
    print(r[r.metric == 'auroc'][['lead_bin', 'model', 'n_pos_times', 'base', 'full', 'gain', 'gain_ci_low', 'gain_ci_high', 'p_two_sided']].round(4).to_string(index=False), flush=True)

R = pd.concat(allr, ignore_index=True)
prim = ((R.metric == 'auroc') & (R.lead_bin != 'all')).values
p = R.loc[prim, 'p_two_sided'].values; od = np.argsort(p); adj = np.empty(len(p)); run = 0.0
for rank, i in enumerate(od):
    run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
R['p_holm'] = np.nan; R.loc[prim, 'p_holm'] = adj
R.to_csv(OUT / 'summary.csv', index=False)
print('저장:', OUT / 'summary.csv')
