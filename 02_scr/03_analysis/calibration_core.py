"""
calibration_core: 보정 지표 재계산 - 경과 시간 맞춤 코호트, 환자 단위 군집 부트스트랩
실행 위치: 저장소 루트. 재학습 없음, 입력은 읽기만 한다.

환경변수 FIG_ONLY=1: 부트스트랩 없이 그림만 다시 그림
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
import statsmodels.api as sm
from PIL import Image
from sklearn.calibration import calibration_curve

sys.stdout.reconfigure(encoding='utf8')
R = Path('03_result/review_admit_matched')
D = '01_data/14_model_input_v3_admitmatched'
OUT = Path(os.environ.get('CAL_OUT', str(R / 'calibration_B10000')))
OUT.mkdir(parents=True, exist_ok=True)
B = int(os.environ.get('B', '10000'))
HORIZONS = [6, 12, 24]
MODELS = {'lstm': (R / 'A_tm_lstm_stable', ['x', 'm', 'dt', 'x_m', 'x_dt', 'x_m_dt']),
          'xgboost': (R / 'A_tm_xgb_seedavg', ['x', 'x_m_dt']),
          'grud': (R / 'A_tm_grud_stable', ['x', 'x_m_dt'])}
LABELS = {'x': 'x_t', 'm': 'm_t', 'dt': 'Δt', 'x_m': 'x_t+m_t', 'x_dt': 'x_t+Δt', 'x_m_dt': 'x_t+m_t+Δt'}
EPS, N_BINS, CM = 1e-6, 10, 1 / 2.54
KEYS = ['brier', 'brier_skill', 'slope', 'citl']
FIG_LIM = float(os.environ.get('FIG_LIM', '0.3'))   # 0.5 → 0.3 (점이 0~0.2에 몰림)
FIG_ONLY = os.environ.get('FIG_ONLY') == '1'          # 1이면 부트스트랩 없이 그림만 다시 그림


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def wlogit_fit(y, X, w, offset=None, it=50, tol=1e-10):
    """가중 로지스틱 회귀(뉴턴법). X: n × k"""
    off = np.zeros(len(y)) if offset is None else offset
    beta = np.zeros(X.shape[1])
    for _ in range(it):
        eta = X @ beta + off
        mu = 1 / (1 + np.exp(-eta))
        g = X.T @ (w * (y - mu))
        Hm = (X * (w * mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(Hm, g)
        beta += step
        if np.abs(step).max() < tol:
            break
    return beta


def metrics(y, p, lp, w):
    sw = w.sum()
    bs = (w * (y - p) ** 2).sum() / sw
    ybar = (w * y).sum() / sw
    bs0 = (w * (y - ybar) ** 2).sum() / sw
    one = np.ones(len(y))
    slope = wlogit_fit(y, np.column_stack([one, lp]), w)[1]
    citl = wlogit_fit(y, one[:, None], w, offset=lp)[0]
    return dict(brier=bs, brier_skill=1 - bs / bs0, slope=slope, citl=citl)


def draw_fig(oofs):
    """축 상한 FIG_LIM"""
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.linewidth': 0.6, 'mathtext.default': 'regular'})
    fig, axes = plt.subplots(1, 3, figsize=(17.15 * CM, 6.2 * CM), sharex=True, sharey=True)
    styles = {'x': ('#E69F00', 'o', '--', r'$x_t$'), 'x_m_dt': ('#0072B2', 's', '-', r'$x_t+m_t+\Delta t$')}
    lim = FIG_LIM
    for j, (h, ax) in enumerate(zip(HORIZONS, axes)):
        y, preds = oofs[h]
        ax.plot([0, lim], [0, lim], ls=':', color='0.5', lw=0.8, label='Perfect calibration')
        for c, (color, marker, ls, lab) in styles.items():
            frac, mp = calibration_curve(y, preds[('lstm', c)], n_bins=N_BINS, strategy='quantile')
            ax.plot(mp, frac, marker=marker, ls=ls, color=color, mfc=color, ms=3.5, lw=0.9, label=lab)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect('equal')
        ax.set_title(f'{h} h', fontsize=9)
        ax.set_xlabel(f'Mean predicted probability\n\n({"abc"[j]})')
        ax.grid(lw=0.3, color='0.88')
    axes[0].set_ylabel('Observed proportion')
    axes[0].legend(fontsize=6.5, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_calibration_reliability.png', dpi=300, bbox_inches='tight')
    buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=600, bbox_inches='tight'); plt.close(fig); buf.seek(0)
    Image.open(buf).convert('RGB').save(OUT / 'fig_calibration_reliability.tif', dpi=(600, 600))


def main():
    rows, drows, bins, oofs = [], [], [], {}
    for h in HORIZONS:
        f = pd.read_csv(f'{D}/features_4ch_horizon_{h}h_v3f_A_tm.csv', usecols=['stay_id', 'label'])
        f = f.merge(pd.read_csv(f'{D}/cohort_horizon_{h}h_v3f_A_tm.csv', usecols=['stay_id', 'subject_id']), on='stay_id',
                    how='left', validate='one_to_one')
        y = f.label.to_numpy().astype(float)
        _, pat = np.unique(f.subject_id.to_numpy(), return_inverse=True)
        n_pat = pat.max() + 1
        preds = {}
        for mname, (folder, conds) in MODELS.items():
            o = pd.read_csv(folder / f'oof_probs_h{h}.csv')
            assert (o.label.to_numpy() == y).all() and not o[conds].isna().any().any()
            for c in conds:
                preds[(mname, c)] = o[c].to_numpy()
        oofs[h] = (y, preds)
        if FIG_ONLY:
            continue
        w1 = np.ones(len(y))
        point = {k: metrics(y, p, logit(p), w1) for k, p in preds.items()}
        chk = 0.0
        for k, p in preds.items():
            lp = logit(p)
            s = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
            ci = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
            chk = max(chk, abs(s - point[k]['slope']), abs(ci - point[k]['citl']))
        print(f'h={h}: statsmodels와 기울기·절편 최대 차이 {chk:.1e}', flush=True)
        lps = {k: logit(p) for k, p in preds.items()}
        rng = np.random.default_rng(42)
        boot = {k: np.empty((B, 4)) for k in preds}
        for b in range(B):
            w = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)[pat].astype(float)
            for k, p in preds.items():
                m = metrics(y, p, lps[k], w)
                boot[k][b] = [m[q] for q in KEYS]
            if (b + 1) % 2000 == 0:
                print(f'h={h}: 부트스트랩 {b + 1}/{B}', flush=True)
        for (mname, c), m in point.items():
            row = dict(horizon=h, model=mname, condition=c, label=LABELS[c], n=len(y), n_pos=int(y.sum()), n_patients=n_pat,
                       positive_rate=y.mean(), mean_predicted=preds[(mname, c)].mean())
            for j, q in enumerate(KEYS):
                row[q] = m[q]
                row[f'{q}_ci_low'], row[f'{q}_ci_high'] = np.percentile(boot[(mname, c)][:, j], [2.5, 97.5])
            rows.append(row)
            frac, mp = calibration_curve(y, preds[(mname, c)], n_bins=N_BINS, strategy='quantile')
            bins += [dict(horizon=h, model=mname, condition=c, bin=i + 1, mean_predicted=a, observed_fraction=fr)
                     for i, (fr, a) in enumerate(zip(frac, mp))]
        for mname in MODELS:
            a, z = point[(mname, 'x')], point[(mname, 'x_m_dt')]
            for j, q in enumerate(KEYS):
                d = boot[(mname, 'x_m_dt')][:, j] - boot[(mname, 'x')][:, j]
                lo, hi = np.percentile(d, [2.5, 97.5])
                drows.append(dict(horizon=h, model=mname, metric=q, x=a[q], x_m_dt=z[q], diff=z[q] - a[q], ci_low=lo, ci_high=hi))
    if FIG_ONLY:
        draw_fig(oofs); print('그림만 다시 그림, 축 상한', FIG_LIM); return
    res, dif = pd.DataFrame(rows), pd.DataFrame(drows)
    res.to_csv(OUT / 'calibration_metrics.csv', index=False); dif.to_csv(OUT / 'calibration_diff.csv', index=False)
    pd.DataFrame(bins).to_csv(OUT / 'reliability_bins.csv', index=False)

    def fmt(r, q, d=3):
        return f'{r[q]:.{d}f} ({r[q + "_ci_low"]:.{d}f}, {r[q + "_ci_high"]:.{d}f})'
    tab = pd.DataFrame([dict(horizon=r['horizon'], model=r['model'], input=r['label'], brier=f'{r["brier"]:.4f}',
                             brier_skill=fmt(r, 'brier_skill'), slope=fmt(r, 'slope'), citl=fmt(r, 'citl'),
                             mean_pred=f'{r["mean_predicted"]:.4f}', pos_rate=f'{r["positive_rate"]:.4f}')
                        for r in res.to_dict('records')])
    lines = ['# calibration_core 보정 지표 (경과 시간 맞춤 코호트, 주 분석 OOF, 재학습 없음)\n',
             f'95% CI: 환자 단위 군집 부트스트랩 B = {B:,} (seed 42, 백분위수). 기울기 1, 절편 0이 이상적, 절편 > 0이면 평균적으로 과소예측.\n',
             tab.to_markdown(index=False), '\n## x_t → x_t+m_t+Δt 차이\n', dif.round(4).to_markdown(index=False)]
    (OUT / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')

    draw_fig(oofs)
    pd.set_option('display.width', 250)
    print(tab.to_string(index=False)); print(dif.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
