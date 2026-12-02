"""
ablation_summary_core: 입력 단위 누적 제거(12_ablation) 결과 집계 - 단계별 AUROC·AUPRC 변화와 환자 단위 군집 부트스트랩 CI
실행 위치: 저장소 루트. 재학습 없음, 12_ablation·01_train_lstm 출력은 읽기만 한다.

입력: ablation_lstm_h6/<shap|random_101..105>/oof_probs.csv(열 step_1..10), 단계 0 = A_tm_lstm_stable/oof_probs_h6.csv의 x_m_dt.
대비(단계 k = 1~10마다, AUROC와 AUPRC):
  shap − base, random 평균 − base, shap − random 평균 (random 평균 = 무작위 순서 5개의 지표 평균)
CI: 환자 단위 군집 부트스트랩 B = 10,000(시드 42), 각 표본의 가중치 = 그 환자가 뽑힌 횟수.
  지표는 가중 AUROC(동점 0.5)·가중 평균 정밀도(sklearn average_precision과 같은 정의)로 계산하고, 원 표본에서 sklearn 값과 대조한다.
  양측 p = 2 × min(P(차이 ≤ 0), P(차이 ≥ 0)) (+1 보정), 다중 비교 보정 없음(기술용).
출력: 03_result/review_admit_matched/ablation_lstm_h6/summary/ contrasts.csv, values.csv, summary.md

2026-11-15 추가: SET=pattern이면 패턴 단위만 누적 제거한 순서(shap_pattern, random_pattern_101..105)를 집계한다.
  대비를 두 개 더 계산: shap − x, random 평균 − x (x = A_tm_lstm_stable의 x 조건 OOF. "남은 향상" = 패턴을 k개 뺀 뒤에도 x 단독보다 높은 정도).
  shap_pattern에 단계 21(패턴 전부 제거)이 있으면 x 조건 OOF와 같은지 대조한다. 출력 폴더는 summary_pattern.
  SET을 주지 않으면(기본 unit) 계산과 출력이 이전과 같다.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.stdout.reconfigure(encoding='utf8')
H = 6
D = '01_data/14_model_input_v3_admitmatched'
R = Path('03_result/review_admit_matched')
AB = R / 'ablation_lstm_h6'
SET = os.environ.get('SET', 'unit')
assert SET in ('unit', 'pattern')
SFX = '' if SET == 'unit' else '_pattern'
OUT = AB / ('summary' + SFX)
OUT.mkdir(parents=True, exist_ok=True)
B = int(os.environ.get('B', '10000'))
STEPS = 10
SHAP = 'shap' + SFX
RANDOM = [f'random{SFX}_{s}' for s in range(101, 106)]
ORDERS = [SHAP] + RANDOM


def prep(y, p):
    """점수 내림차순 정렬과 동점 묶음(같은 점수의 마지막 위치)."""
    o = np.argsort(-p, kind='mergesort')
    ps = p[o]
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]
    grp = np.repeat(np.arange(len(last)), np.diff(np.r_[-1, last]))
    return o, grp, last


def wmetrics(y, w, cache):
    """가중 AUROC와 평균 정밀도. w: 표본 가중치(부트스트랩 횟수)."""
    o, grp, last = cache
    yp, wp = y[o], w[o]
    tp = np.cumsum(wp * yp)[last]
    fp = np.cumsum(wp * (1 - yp))[last]
    P, N = tp[-1], fp[-1]
    dtp, dfp = np.diff(np.r_[0, tp]), np.diff(np.r_[0, fp])
    # AUROC: 내림차순 묶음마다 양성 가중치 × (그보다 낮은 음성 + 0.5 × 같은 묶음 음성)
    auroc = np.sum(dtp * ((N - fp) + 0.5 * dfp)) / (P * N)
    prec = tp / np.maximum(tp + fp, 1e-300)
    ap = np.sum(dtp * prec) / P
    return auroc, ap


def main():
    f = pd.read_csv(f'{D}/features_4ch_horizon_{H}h_v3f_A_tm.csv', usecols=['stay_id', 'label'])
    f = f.merge(pd.read_csv(f'{D}/cohort_horizon_{H}h_v3f_A_tm.csv', usecols=['stay_id', 'subject_id']), on='stay_id',
                how='left', validate='one_to_one')
    y = f.label.to_numpy().astype(float)
    _, pat = np.unique(f.subject_id.to_numpy(), return_inverse=True)
    n_pat = pat.max() + 1
    base = pd.read_csv(R / f'A_tm_lstm_stable/oof_probs_h{H}.csv')
    assert (base.label.to_numpy() == y).all()
    preds = {('base', 0): base.x_m_dt.to_numpy()}
    for od in ORDERS:
        o = pd.read_csv(AB / od / 'oof_probs.csv')
        s = pd.read_csv(AB / od / 'steps.csv')
        s = s.set_index('step')
        assert (o.label.to_numpy() == y).all() and set(range(1, STEPS + 1)) <= set(s.index) and not o.isna().any().any()
        for k in range(1, STEPS + 1):
            p = o[f'step_{k}'].to_numpy()
            preds[(od, k)] = p
            # steps.csv(12_ablation이 기록한 값)와 대조
            assert abs(roc_auc_score(y, p) - s.oof_auroc[k]) < 1e-9 and abs(average_precision_score(y, p) - s.oof_auprc[k]) < 1e-9
        if SET == 'pattern' and od == SHAP and 'step_21' in o:
            d21 = float(np.abs(o.step_21.to_numpy() - base.x.to_numpy()).max())
            print(f'단계 21(패턴 전부 제거)과 01_train_lstm의 x 조건 OOF 최대 차이 {d21:.1e}', flush=True)
    if SET == 'pattern':
        preds[('x', 0)] = base.x.to_numpy()
    cache = {k: prep(y, p) for k, p in preds.items()}
    w1 = np.ones(len(y))
    point = {k: wmetrics(y, w1, cache[k]) for k in preds}
    chk = max(max(abs(point[k][0] - roc_auc_score(y, p)), abs(point[k][1] - average_precision_score(y, p))) for k, p in preds.items())
    print(f'원 표본 가중 계산과 sklearn 최대 차이 {chk:.1e}', flush=True)
    assert chk < 1e-9

    keys = list(preds)
    rng = np.random.default_rng(42)
    boot = np.empty((B, len(keys), 2))
    for b in range(B):
        w = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)[pat].astype(float)
        for j, k in enumerate(keys):
            boot[b, j] = wmetrics(y, w, cache[k])
        if (b + 1) % 1000 == 0:
            print(f'부트스트랩 {b + 1:,}/{B:,}', flush=True)
    pt = np.array([point[k] for k in keys])
    idx = {k: j for j, k in enumerate(keys)}

    vals, rows = [], []
    for mi, met in enumerate(['auroc', 'auprc']):
        for k in [0] + list(range(1, STEPS + 1)):
            for od in ((['base'] + (['x'] if SET == 'pattern' else [])) if k == 0 else ORDERS):
                j = idx[(od, k)]
                lo, hi = np.percentile(boot[:, j, mi], [2.5, 97.5])
                vals.append(dict(metric=met, step=k, order=od, value=pt[j, mi], ci_low=lo, ci_high=hi))
        jb = idx[('base', 0)]
        for k in range(1, STEPS + 1):
            js = idx[(SHAP, k)]
            jr = [idx[(od, k)] for od in RANDOM]
            series = {
                'shap - base': (pt[js, mi] - pt[jb, mi], boot[:, js, mi] - boot[:, jb, mi]),
                'random_mean - base': (pt[jr, mi].mean() - pt[jb, mi], boot[:, jr, mi].mean(1) - boot[:, jb, mi]),
                'shap - random_mean': (pt[js, mi] - pt[jr, mi].mean(), boot[:, js, mi] - boot[:, jr, mi].mean(1)),
            }
            if SET == 'pattern':
                jx = idx[('x', 0)]
                series['shap - x'] = (pt[js, mi] - pt[jx, mi], boot[:, js, mi] - boot[:, jx, mi])
                series['random_mean - x'] = (pt[jr, mi].mean() - pt[jx, mi], boot[:, jr, mi].mean(1) - boot[:, jx, mi])
            for name, (d, bd) in series.items():
                lo, hi = np.percentile(bd, [2.5, 97.5])
                p = min(1.0, 2 * min((np.sum(bd <= 0) + 1) / (B + 1), (np.sum(bd >= 0) + 1) / (B + 1)))
                rows.append(dict(metric=met, step=k, contrast=name, diff=d, ci_low=lo, ci_high=hi, p_two_sided=p,
                                 random_min=pt[jr, mi].min(), random_max=pt[jr, mi].max()))
    vals, res = pd.DataFrame(vals), pd.DataFrame(rows)
    vals.to_csv(OUT / 'values.csv', index=False)
    res.to_csv(OUT / 'contrasts.csv', index=False)

    fmt = lambda r: f"{r['diff']:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
    title = '입력 단위 누적 제거' if SET == 'unit' else '패턴 단위만 누적 제거(값 단위 21개 유지)'
    lines = [f'# ablation_summary_core {title} 요약 (6시간 LSTM x+m+Δt, 경과 시간 맞춤 코호트, 군집 부트스트랩 B = {B:,})\n',
             f"단계 0 AUROC {point[('base', 0)][0]:.3f}, AUPRC {point[('base', 0)][1]:.3f}. random 평균 = 무작위 순서 5개(101~105) 지표 평균. p는 보정 없음.\n"]
    if SET == 'pattern':
        lines.append(f"x 단독 AUROC {point[('x', 0)][0]:.3f}, AUPRC {point[('x', 0)][1]:.3f}. 남은 향상 = 그 단계 값 − x 단독 값.\n")
    for met in ['auroc', 'auprc']:
        lines.append(f'\n## {met.upper()}\n')
        t = []
        for k in range(1, STEPS + 1):
            g = res[(res.metric == met) & (res.step == k)].set_index('contrast')
            sv = vals[(vals.metric == met) & (vals.step == k) & (vals.order == SHAP)].iloc[0]
            t.append({'단계': k, '제거 단위(SHAP 순)': pd.read_csv(AB / SHAP / 'steps.csv').set_index('step').removed_unit[k],
                      'SHAP 순서 값': f'{sv.value:.3f}',
                      '무작위 5개 범위': f"{g.loc['shap - base'].random_min:.3f}–{g.loc['shap - base'].random_max:.3f}",
                      'SHAP − 단계 0': fmt(g.loc['shap - base']),
                      '무작위 평균 − 단계 0': fmt(g.loc['random_mean - base']),
                      'SHAP − 무작위 평균': fmt(g.loc['shap - random_mean']) + f", p={g.loc['shap - random_mean'].p_two_sided:.3f}"})
            if SET == 'pattern':
                t[-1]['남은 향상(SHAP 순서 − x)'] = fmt(g.loc['shap - x'])
                t[-1]['남은 향상(무작위 평균 − x)'] = fmt(g.loc['random_mean - x'])
        lines.append(pd.DataFrame(t).to_markdown(index=False, disable_numparse=True))
    (OUT / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
