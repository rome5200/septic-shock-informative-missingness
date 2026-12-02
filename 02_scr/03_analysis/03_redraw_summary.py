"""
03_redraw_summary: 중간안 B 음성 추출 반복 집계 (재학습 없음)
실행 위치: 저장소 루트.  python 02_scr/03_analysis/03_redraw_summary.py

입력
    03_result/review_midB/rep/s{시드}/{lstm,xgb}/oof_probs_h{h}.csv  (01_train_lstm·03_train_xgboost의 출력, 열 label, x, x_m_dt)
    03_result/review_midB/multimodel_bootstrap_B10000/summary.csv     (주 추출 = 투고본 시드 42의 향상과 95% CI)
계산
    반복마다 OOF 전체로 AUROC·AUPRC(02_bootstrap_multimodel의 점추정과 같은 방식)와 x → x_m_dt 향상
    반복 간 평균, 표준편차, 최소, 최대, 향상이 양수인 횟수, 반복 평균이 주 추출의 95% CI 안인지
출력: 03_result/review_midB/rep/rep_runs.csv, rep_summary.csv
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.stdout.reconfigure(encoding='utf8')
R = Path('03_result/review_midB/rep')
main = pd.read_csv('03_result/review_midB/multimodel_bootstrap_B10000/summary.csv')
main = main[main.type == 'gain'].set_index(['horizon', 'model_a', 'metric'])
NAME = {'lstm': 'lstm', 'xgb': 'xgboost'}
MET = {'auroc': roc_auc_score, 'auprc': average_precision_score}

rows = []
for sd in sorted(R.glob('s*')):
    for m in NAME:
        for h in [6, 12, 24]:
            p = sd / m / f'oof_probs_h{h}.csv'
            if not p.exists():
                continue
            d = pd.read_csv(p)
            assert d[['label', 'x', 'x_m_dt']].notna().all().all()
            for k, fn in MET.items():
                a, b = fn(d.label, d.x), fn(d.label, d.x_m_dt)
                rows.append(dict(seed=int(sd.name[1:]), model=NAME[m], horizon=h, metric=k, n=len(d), n_pos=int(d.label.sum()),
                                 x=a, x_m_dt=b, gain=b - a))
runs = pd.DataFrame(rows)
runs.to_csv(R / 'rep_runs.csv', index=False, encoding='utf-8-sig')

out = []
for (m, h, k), g in runs.groupby(['model', 'horizon', 'metric']):
    mn = main.loc[(h, m, k)]
    out.append(dict(model=m, horizon=h, metric=k, n_rep=len(g), gain_mean=g.gain.mean(), gain_sd=g.gain.std(ddof=1),
                    gain_min=g.gain.min(), gain_max=g.gain.max(), n_gain_positive=int((g.gain > 0).sum()),
                    x_mean=g.x.mean(), x_sd=g.x.std(ddof=1), x_m_dt_mean=g.x_m_dt.mean(), x_m_dt_sd=g.x_m_dt.std(ddof=1),
                    main_gain=mn.value, main_ci_low=mn.ci_low, main_ci_high=mn.ci_high,
                    mean_within_main_ci=bool(mn.ci_low <= g.gain.mean() <= mn.ci_high)))
S = pd.DataFrame(out).sort_values(['metric', 'model', 'horizon'])
S.to_csv(R / 'rep_summary.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
print(S.round(4).to_string(index=False))
