"""
07_dt_lookback_compare_matched: 중간안 B 입실 후 경과 시간 맞춤 코호트에서 Δt 현재 정의 대 소급 정의 비교 (재학습 없음)
실행 위치: 저장소 루트.  python 02_scr/03_analysis/07_dt_lookback_compare_matched.py

(1) 06_dt_lookback_compare.py의 코드를 그대로 실행한다. 바꾸는 것은 입력 경로뿐이다.
    현재 정의 : 03_result/review_midB/tm/lstm/oof_probs_h{h}.csv (x, x_m_dt. 03_admit_matched.sh)
                + 03_result/review_midB/tm_dtlb/lstm_cur/oof_probs_h{h}.csv (dt, x_dt. 06_dt_lookback_matched.sh에서 같은 코호트·같은 01_train_lstm으로 추가 학습)
                두 파일을 label이 같은지 확인하고 옆으로 붙여 tm_dtlb/current_merged/oof_probs_h{h}.csv로 저장한 뒤 06_dt_lookback_compare에 넘긴다.
    소급 정의 : 03_result/review_midB/tm_dtlb/lstm/oof_probs_h{h}.csv (dt, x_dt, x_m_dt. 특징 01_data/28_model_input_midB_tm_dtlb)
    코호트    : 01_data/26_model_input_midB_tm/cohort_horizon_{h}h_midB_tm.csv
    출력      : 03_result/review_midB/tm_dtlb/compare_B10000.csv (06_dt_lookback_compare와 같은 구성. 환자 단위 군집 부트스트랩 B = 10,000)
(2) 경과 시간 점검(주 코호트와 맞춤 코호트 모두): 입실 후 경과 시간 단독 AUROC, 예측값과 입실 후 경과 시간의 Spearman 상관.
    주 코호트 수치는 2026-11-17 새벽에 탐색 계산으로만 보고하고 저장하지 않았던 것을 여기서 파일로 남긴다.
    출력      : 03_result/review_midB/tm_dtlb/elapsed_check.csv
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf8')
R = Path('03_result/review_midB')
MERGED = R / 'tm_dtlb/current_merged'
MERGED.mkdir(parents=True, exist_ok=True)
for h in (6, 12, 24):
    a = pd.read_csv(R / f'tm/lstm/oof_probs_h{h}.csv'); b = pd.read_csv(R / f'tm_dtlb/lstm_cur/oof_probs_h{h}.csv')
    assert list(a.columns) == ['label', 'x', 'x_m_dt'] and list(b.columns) == ['label', 'dt', 'x_dt'], (list(a.columns), list(b.columns))
    assert len(a) == len(b) and (a.label.values == b.label.values).all()
    pd.concat([a, b[['dt', 'x_dt']]], axis=1).to_csv(MERGED / f'oof_probs_h{h}.csv', index=False)

src = Path('02_scr/03_analysis/06_dt_lookback_compare.py').read_text(encoding='utf-8')
REPL = [("MAIN = Path('03_result/review_midB/midB_lstm_stable')", "MAIN = Path('03_result/review_midB/tm_dtlb/current_merged')"),
        ("LB = Path('03_result/review_midB/dtlb/lstm')", "LB = Path('03_result/review_midB/tm_dtlb/lstm')"),
        ("f'01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv'", "f'01_data/26_model_input_midB_tm/cohort_horizon_{h}h_midB_tm.csv'")]
for x, y in REPL:
    assert src.count(x) == 1, f'06_dt_lookback_compare의 코드가 바뀜: {x}'
    src = src.replace(x, y)
exec(compile(src, '06_dt_lookback_compare.py(midB_tm)', 'exec'), {'__name__': '__main__'})

# (2) 경과 시간 점검
SETS = {'주 코호트': dict(coh='01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv',
                      cur=R / 'midB_lstm_stable', lb=R / 'dtlb/lstm'),
        '맞춤 코호트': dict(coh='01_data/26_model_input_midB_tm/cohort_horizon_{h}h_midB_tm.csv',
                       cur=MERGED, lb=R / 'tm_dtlb/lstm')}
rows = []
for name, s in SETS.items():
    for h in (6, 12, 24):
        c = pd.read_csv(s['coh'].format(h=h), usecols=['label', 'prediction_time', 'intime_ts'])
        el = (c.prediction_time - c.intime_ts).values / 3600
        cur = pd.read_csv(s['cur'] / f'oof_probs_h{h}.csv'); lb = pd.read_csv(s['lb'] / f'oof_probs_h{h}.csv')
        assert (cur.label.values == c.label.values).all() and (lb.label.values == c.label.values).all()
        r = dict(cohort=name, horizon=h, n=len(c), n_pos=int(c.label.sum()),
                 elapsed_median_pos=float(pd.Series(el[c.label.values == 1]).median()),
                 elapsed_median_neg=float(pd.Series(el[c.label.values == 0]).median()),
                 auroc_elapsed_alone=roc_auc_score(c.label, -el))   # 주 코호트에서 양성의 경과 시간이 더 짧으므로 부호를 뒤집음
        for k in ('dt', 'x_dt', 'x_m_dt'):
            r[f'spearman_cur_{k}'] = spearmanr(cur[k], el)[0]
            r[f'spearman_lb_{k}'] = spearmanr(lb[k], el)[0]
        rows.append(r)
E = pd.DataFrame(rows)
E.to_csv(R / 'tm_dtlb/elapsed_check.csv', index=False, encoding='utf-8-sig')
print('\n경과 시간 점검'); print(E.round(3).to_string(index=False))
