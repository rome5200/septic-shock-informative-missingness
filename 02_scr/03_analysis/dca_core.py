"""
dca_core: 임계값 기반 지표와 결정곡선분석(DCA) - 경과 시간 맞춤 코호트, 환자 단위 군집 부트스트랩
실행 위치: 저장소 루트. 재학습 없음, 입력은 읽기만 한다.

입력: 맞춤 코호트 주 분석 OOF(시드 5개 평균). LSTM(01_train_lstm)·XGBoost(03_train_xgboost)·GRU-D(02_train_grud)의 x, x_m_dt 조건, 지평 6·12·24시간.
지표
  1. 임계값 기반: 운영점을 세 가지로 고정하고 그 점에서의 값을 본다.
     특이도 90% / 특이도 95% → 민감도, 양성예측도(PPV), 경보 1건당 필요한 평가 수(NNE = 1 / PPV)
     민감도 80% → 특이도, PPV, NNE
     운영점은 통합 OOF에서 정한다: 특이도 s는 위양성률 ≤ 1 − s를 만족하는 가장 낮은 임계값, 민감도 80%는 민감도 ≥ 0.8인 가장 높은 임계값.
     부트스트랩 반복마다 그 재표본에서 운영점을 다시 정한다(임계값 추정의 불확실성 포함).
  2. 결정곡선: 순이득 NB(pt) = TP/n − FP/n × pt / (1 − pt), 예측확률 ≥ pt이면 양성. 임계 확률 pt = 0.005 ~ 0.300(0.005 간격).
     비교 기준: 모두 양성으로 처리(treat all) NB = 양성률 − (1 − 양성률) × pt / (1 − pt), 아무도 처리하지 않음 NB = 0.
     요약 임계 확률: 0.02, 0.05, 0.10, 0.15, 0.20 (결과를 보기 전에 고정).
  3. 모델마다 x → x_m_dt 차이와 95% CI.
CI: 환자 단위 군집 부트스트랩 B = 10,000(시드 42, 백분위수 구간, calibration_core와 같은 재표집). 환자별 뽑힌 횟수를 표본 가중치로 쓴다.
    양측 p = 2 × min(P(차이 ≤ 0), P(차이 ≥ 0)) (+1 보정), 다중 비교 보정 없음(기술용).
주의: 순이득의 크기는 이 코호트의 양성률(체류당 음성 1표본, 6시간 3.5%)에 따라 달라지므로 실제 병동의 값이 아니다.
      DCA는 예측확률을 그대로 쓴다(보정은 calibration_core 참조. XGBoost는 과소 예측).
출력: 03_result/review_admit_matched/dca_B10000/ threshold_metrics.csv, threshold_diff.csv, net_benefit_curve.csv, net_benefit_diff.csv,
      fig_dca_lstm.(png|tif), summary.md
환경변수 B(기본 10000), FIG_ONLY=1(저장된 net_benefit_curve.csv로 그림만 다시 그림)
"""
import io
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

sys.stdout.reconfigure(encoding='utf8')
R = Path('03_result/review_admit_matched')
D = '01_data/14_model_input_v3_admitmatched'
OUT = R / 'dca_B10000'
OUT.mkdir(parents=True, exist_ok=True)
B = int(os.environ.get('B', '10000'))
FIG_ONLY = os.environ.get('FIG_ONLY') == '1'
HORIZONS = [6, 12, 24]
MODELS = {'lstm': R / 'A_tm_lstm_stable', 'xgboost': R / 'A_tm_xgb_seedavg', 'grud': R / 'A_tm_grud_stable'}
CONDS = ['x', 'x_m_dt']
PT = np.round(np.arange(0.005, 0.3001, 0.005), 3)
PT_SUMMARY = [0.02, 0.05, 0.10, 0.15, 0.20]
OPS = [('spec90', 'spec', 0.90), ('spec95', 'spec', 0.95), ('sens80', 'sens', 0.80)]
CM = 1 / 2.54


def prep(p):
    """점수 내림차순 정렬, 동점 묶음의 마지막 위치, 임계 확률 pt마다 p ≥ pt인 표본 수."""
    o = np.argsort(-p, kind='mergesort')
    ps = p[o]
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]
    npos = np.searchsorted(-ps, -PT, side='right')      # p ≥ pt 인 개수
    return o, last, npos


def compute(y, w, cache):
    """가중 임계값 지표와 순이득. 반환: (ops dict, nb 배열[len(PT)], treat-all nb 배열)"""
    o, last, npos = cache
    yp, wp = y[o], w[o]
    ctp_all = np.r_[0.0, np.cumsum(wp * yp)]
    cfp_all = np.r_[0.0, np.cumsum(wp * (1 - yp))]
    P, N = ctp_all[-1], cfp_all[-1]
    n = P + N
    odds = PT / (1 - PT)
    nb = ctp_all[npos] / n - cfp_all[npos] / n * odds
    nb_all = P / n - N / n * odds
    tp, fp = ctp_all[last + 1], cfp_all[last + 1]          # 동점 묶음 끝에서만 운영점을 잡는다
    out = {}
    for name, kind, v in OPS:
        if kind == 'spec':
            ok = np.nonzero(fp <= (1 - v) * N + 1e-12)[0]
            k = ok[-1] if len(ok) else None
        else:
            ok = np.nonzero(tp >= v * P - 1e-12)[0]
            k = ok[0]
        t, f = (tp[k], fp[k]) if k is not None else (0.0, 0.0)
        out[name] = dict(sens=t / P, spec=1 - f / N, ppv=t / (t + f) if t + f > 0 else np.nan,
                         nne=(t + f) / t if t > 0 else np.nan)
    return out, nb, nb_all


def draw_fig(curve):
    """그림: LSTM x_t 대 x_t+m_t+Δt 결정곡선, 지평별 3칸. calibration_core 그림과 같은 색·선 모양."""
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.linewidth': 0.6, 'mathtext.default': 'regular'})
    fig, axes = plt.subplots(1, 3, figsize=(17.15 * CM, 6.2 * CM), sharex=True)
    styles = {'x': ('#E69F00', '--', r'$x_t$'), 'x_m_dt': ('#0072B2', '-', r'$x_t+m_t+\Delta t$')}
    for j, (h, ax) in enumerate(zip(HORIZONS, axes)):
        g = curve[(curve.horizon == h) & (curve.model == 'lstm')]
        ta = g[g.condition == 'x'].sort_values('pt')
        ax.plot(ta.pt, ta.nb_treat_all, ls=':', color='0.45', lw=0.9, label='Treat all')
        ax.axhline(0, color='0.25', lw=0.7, label='Treat none')
        for c, (color, ls, lab) in styles.items():
            s = g[g.condition == c].sort_values('pt')
            ax.plot(s.pt, s.nb, ls=ls, color=color, lw=1.2, label=lab)
        top = g.nb.max()
        ax.set_xlim(0, 0.30); ax.set_ylim(-0.004, top * 1.12)
        ax.set_title(f'{h} h', fontsize=9)
        ax.set_xlabel(f'Threshold probability\n\n({"abc"[j]})')
        ax.grid(lw=0.3, color='0.88')
    axes[0].set_ylabel('Net benefit')
    axes[0].legend(fontsize=6.5, frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_dca_lstm.png', dpi=300, bbox_inches='tight')
    buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=600, bbox_inches='tight'); plt.close(fig); buf.seek(0)
    Image.open(buf).convert('RGB').save(OUT / 'fig_dca_lstm.tif', dpi=(600, 600))


def pval(bd):
    return min(1.0, 2 * min((np.sum(bd <= 0) + 1) / (len(bd) + 1), (np.sum(bd >= 0) + 1) / (len(bd) + 1)))


def main():
    if FIG_ONLY:
        draw_fig(pd.read_csv(OUT / 'net_benefit_curve.csv')); print('그림만 다시 그림'); return
    trow, tdiff, crow, cdiff = [], [], [], []
    isum = [int(np.nonzero(np.isclose(PT, v))[0][0]) for v in PT_SUMMARY]
    for h in HORIZONS:
        f = pd.read_csv(f'{D}/features_4ch_horizon_{h}h_v3f_A_tm.csv', usecols=['stay_id', 'label'])
        f = f.merge(pd.read_csv(f'{D}/cohort_horizon_{h}h_v3f_A_tm.csv', usecols=['stay_id', 'subject_id']), on='stay_id',
                    how='left', validate='one_to_one')
        y = f.label.to_numpy().astype(float)
        _, pat = np.unique(f.subject_id.to_numpy(), return_inverse=True)
        n_pat = pat.max() + 1
        preds = {}
        for mname, folder in MODELS.items():
            o = pd.read_csv(folder / f'oof_probs_h{h}.csv')
            assert (o.label.to_numpy() == y).all() and not o[CONDS].isna().any().any()
            for c in CONDS:
                preds[(mname, c)] = o[c].to_numpy()
        keys = list(preds)
        cache = {k: prep(preds[k]) for k in keys}
        w1 = np.ones(len(y))
        point = {k: compute(y, w1, cache[k]) for k in keys}
        # 원 표본 대조: 순이득과 운영점을 정의대로 직접 계산한 값과 비교
        chk = 0.0
        for k in keys:
            p = preds[k]
            for i in isum:
                pt = PT[i]; pred = p >= pt
                nb = (pred & (y == 1)).sum() / len(y) - (pred & (y == 0)).sum() / len(y) * pt / (1 - pt)
                chk = max(chk, abs(nb - point[k][1][i]))
            thr = np.sort(np.unique(p))
            neg, pos = p[y == 0], p[y == 1]
            for name, kind, v in OPS:
                if kind == 'spec':
                    cand = [t for t in thr if (neg >= t).mean() <= 1 - v + 1e-12]; t = min(cand)
                else:
                    cand = [t for t in thr if (pos >= t).mean() >= v - 1e-12]; t = max(cand)
                chk = max(chk, abs((pos >= t).mean() - point[k][0][name]['sens']), abs(1 - (neg >= t).mean() - point[k][0][name]['spec']))
        print(f'h={h}: 원 표본에서 직접 계산한 값과 최대 차이 {chk:.1e} (표본 {len(y):,}, 양성 {int(y.sum())}, 환자 {n_pat:,})', flush=True)
        assert chk < 1e-9

        rng = np.random.default_rng(42)
        bo = {k: {name: {m: np.empty(B) for m in ('sens', 'spec', 'ppv', 'nne')} for name, _, _ in OPS} for k in keys}
        bnb = {k: np.empty((B, len(PT))) for k in keys}
        ball = np.empty((B, len(PT)))
        for b in range(B):
            w = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)[pat].astype(float)
            for k in keys:
                ops, nb, nb_all = compute(y, w, cache[k])
                bnb[k][b] = nb
                for name in ops:
                    for m, v in ops[name].items():
                        bo[k][name][m][b] = v
            ball[b] = nb_all
            if (b + 1) % 2000 == 0:
                print(f'  h={h} 부트스트랩 {b + 1:,}/{B:,}', flush=True)
        ci = lambda a: np.nanpercentile(a, [2.5, 97.5])
        prev = y.mean()
        for (mname, c) in keys:
            k = (mname, c)
            for name, kind, v in OPS:
                for m in ('sens', 'spec', 'ppv', 'nne'):
                    lo, hi = ci(bo[k][name][m])
                    trow.append(dict(horizon=h, model=mname, condition=c, operating_point=name, metric=m,
                                     value=point[k][0][name][m], ci_low=lo, ci_high=hi))
            for i, pt in enumerate(PT):
                lo, hi = ci(bnb[k][:, i]); la, ha = ci(ball[:, i])
                crow.append(dict(horizon=h, model=mname, condition=c, pt=pt, nb=point[k][1][i], ci_low=lo, ci_high=hi,
                                 nb_treat_all=point[k][2][i], treat_all_ci_low=la, treat_all_ci_high=ha, prevalence=prev))
        for mname in MODELS:
            a, bk = (mname, 'x'), (mname, 'x_m_dt')
            for name, kind, v in OPS:
                for m in ('sens', 'spec', 'ppv'):
                    if (kind == 'spec' and m == 'spec') or (kind == 'sens' and m == 'sens'):
                        continue
                    bd = bo[bk][name][m] - bo[a][name][m]
                    lo, hi = ci(bd)
                    tdiff.append(dict(horizon=h, model=mname, operating_point=name, metric=m, x=point[a][0][name][m],
                                      x_m_dt=point[bk][0][name][m], diff=point[bk][0][name][m] - point[a][0][name][m],
                                      ci_low=lo, ci_high=hi, p_two_sided=pval(bd[~np.isnan(bd)])))
            for i in isum:
                bd = bnb[bk][:, i] - bnb[a][:, i]
                lo, hi = ci(bd)
                best_ref = max(point[a][2][i], 0.0)
                cdiff.append(dict(horizon=h, model=mname, pt=PT[i], prevalence=prev, nb_treat_all=point[a][2][i],
                                  nb_x=point[a][1][i], nb_x_m_dt=point[bk][1][i], diff=point[bk][1][i] - point[a][1][i],
                                  ci_low=lo, ci_high=hi, p_two_sided=pval(bd),
                                  x_m_dt_minus_best_default=point[bk][1][i] - best_ref,
                                  # 순이득 차이를 100명당 추가 진양성 수로 환산(위양성은 그대로일 때)
                                  extra_tp_per_100=100 * (point[bk][1][i] - point[a][1][i])))
    tm, td, cv, cd = map(pd.DataFrame, (trow, tdiff, crow, cdiff))
    tm.to_csv(OUT / 'threshold_metrics.csv', index=False); td.to_csv(OUT / 'threshold_diff.csv', index=False)
    cv.to_csv(OUT / 'net_benefit_curve.csv', index=False); cd.to_csv(OUT / 'net_benefit_diff.csv', index=False)
    draw_fig(cv)

    NAME = {'lstm': 'LSTM', 'xgboost': 'XGBoost', 'grud': 'GRU-D'}
    OPN = {'spec90': '특이도 90%', 'spec95': '특이도 95%', 'sens80': '민감도 80%'}
    MN = {'sens': '민감도', 'spec': '특이도', 'ppv': 'PPV'}
    lines = [f'# dca_core 임계값 기반 지표와 결정곡선분석 (경과 시간 맞춤 코호트, 군집 부트스트랩 B = {B:,})\n',
             'x → x+m+Δt. 괄호는 차이의 95% CI. p는 보정 없음.\n', '\n## 임계값 기반 지표\n']
    t = []
    for r in td.to_dict('records'):
        t.append({'모델': NAME[r['model']], '지평': f"{r['horizon']} h", '운영점': OPN[r['operating_point']], '지표': MN[r['metric']],
                  'x': f"{r['x']:.3f}", 'x+m+Δt': f"{r['x_m_dt']:.3f}",
                  '차이 [95% CI]': f"{r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]", 'p': f"{r['p_two_sided']:.3f}"})
    lines.append(pd.DataFrame(t).to_markdown(index=False, disable_numparse=True))
    lines.append('\n## 순이득 (임계 확률별)\n')
    t = []
    for r in cd.to_dict('records'):
        t.append({'모델': NAME[r['model']], '지평': f"{r['horizon']} h", '임계 확률': f"{r['pt']:.2f}", '양성률': f"{r['prevalence']:.3f}",
                  '모두 처리': f"{r['nb_treat_all']:+.4f}", 'x': f"{r['nb_x']:+.4f}", 'x+m+Δt': f"{r['nb_x_m_dt']:+.4f}",
                  '차이 [95% CI]': f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]", 'p': f"{r['p_two_sided']:.3f}"})
    lines.append(pd.DataFrame(t).to_markdown(index=False, disable_numparse=True))
    (OUT / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
