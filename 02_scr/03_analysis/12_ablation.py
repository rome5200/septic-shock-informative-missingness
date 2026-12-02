"""
12_ablation: 입력 단위 누적 제거 - 경과 시간 맞춤 코호트 6시간 LSTM x+m+Δt
실행 위치: 저장소 루트, Python 환경(GPU). 원본 01_train_lstm·train_utils·lstm_inputs는 바꾸지 않고 불러 쓴다.

설정: 평균 |SHAP| 순으로 입력 단위(값·패턴, 42개)를 누적 제거하고 단계마다 재학습, 상위 10단계,
  무작위 순서와 비교(무작위 반복 5회).
단위 정의는 shap_core와 같다: 값 단위 = 그 변수의 x_t 열, 패턴 단위 = 그 변수의 m_t 열 + Δt 열.
단계 k(1~STEPS) = 순서의 앞 k개 단위를 x_m_dt 입력(lstm_inputs.build 결과)에서 열째 뺀 뒤 01_train_lstm과 같은 방식으로 학습
  (같은 fold, 손실 기준 조기 종료, 시드 5개 확률 평균). 단계 0(제거 없음)은 01_train_lstm의 결과(A_tm_lstm_stable)를 그대로 쓴다.
환경변수: ORDER = shap (shap_core의 unit_importance.csv 순위) | random:<시드> (np.random.RandomState(시드).permutation(42)),
           shap_pattern (패턴 단위 21개만, shap_core 순위에서 패턴 단위만 추린 순서. 값 단위는 모두 유지) |
           random_pattern:<시드> (패턴 단위 21개만, np.random.RandomState(시드).permutation(21)),
         STEPS(기본 10), STEP_LIST(쉼표 구분 단계 목록, 주면 STEPS 대신 사용. 예: 1,2,...,10,21),
         SEEDS(기본 42~46), SHAP_DIR(기본 03_result/review_admit_matched/shap_lstm_h6),
         OUT_DIR(기본 03_result/review_admit_matched/ablation_lstm_h6/<ORDER의 : 를 _ 로>)
추가: 패턴 단위만 누적 제거하는 순서 shap_pattern·random_pattern과 STEP_LIST.
  목적은 x → x+m+Δt 향상이 몇몇 변수의 패턴에 몰려 있는지 확인. 패턴 21개를 모두 빼면(단계 21) 입력이 x 조건과 같아진다.
  기존 순서 shap·random의 동작은 바꾸지 않았다.
출력(OUT_DIR): order.csv, steps.csv(단계별 OOF AUROC·AUPRC·제거 단위), oof_probs.csv(열 = step_k), runs_seed.csv. 단계 단위로 이어서 실행.
"""
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

H, COND = 6, 'x_m_dt'
D = '01_data/14_model_input_v3_admitmatched'
ORDER = os.environ['ORDER']
STEPS = int(os.environ.get('STEPS', '10'))
STEP_LIST = [int(k) for k in os.environ['STEP_LIST'].split(',')] if os.environ.get('STEP_LIST') else list(range(1, STEPS + 1))
SHAP_DIR = Path(os.environ.get('SHAP_DIR', '03_result/review_admit_matched/shap_lstm_h6'))
os.environ.setdefault('FEAT_TMPL', D + '/features_4ch_horizon_{h}h_v3f_A_tm.csv')
os.environ.setdefault('COHORT_TMPL', D + '/cohort_horizon_{h}h_v3f_A_tm.csv')
OUT = Path(os.environ.setdefault('OUT_DIR', '03_result/review_admit_matched/ablation_lstm_h6/' + ORDER.replace(':', '_')))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02_training'))
m39 = import_module('01_train_lstm')
exp41, m14c = m39.exp41, m39.m14c
CH = ['val', 'meas', 'tslm']


def main():
    df = pd.read_csv(os.environ['FEAT_TMPL'].format(h=H))
    df = df.merge(pd.read_csv(os.environ['COHORT_TMPL'].format(h=H), usecols=['stay_id', 'subject_id']), on='stay_id',
                  how='left', validate='one_to_one')
    variables = exp41.get_variables(df.columns)
    V = len(variables)
    raw = {c: exp41.build_channel_tensor(df, variables, c) for c in CH}
    y, g = df['label'].to_numpy(), df['subject_id'].to_numpy()
    units = [(v, 'value') for v in variables] + [(v, 'pattern') for v in variables]
    cols = {u: ([variables.index(u[0])] if u[1] == 'value' else [V + variables.index(u[0]), 2 * V + variables.index(u[0])]) for u in units}
    if ORDER == 'shap':
        imp = pd.read_csv(SHAP_DIR / 'unit_importance.csv').sort_values('rank')
        order = list(zip(imp['variable'], imp['unit']))
    elif ORDER.startswith('random:'):
        order = [units[i] for i in np.random.RandomState(int(ORDER.split(':')[1])).permutation(len(units))]
    elif ORDER == 'shap_pattern':
        imp = pd.read_csv(SHAP_DIR / 'unit_importance.csv').sort_values('rank')
        order = [(v, u) for v, u in zip(imp['variable'], imp['unit']) if u == 'pattern']
    elif ORDER.startswith('random_pattern:'):
        pu = [u for u in units if u[1] == 'pattern']
        order = [pu[i] for i in np.random.RandomState(int(ORDER.split(':')[1])).permutation(len(pu))]
    else:
        raise ValueError(ORDER)
    assert sorted(order) == sorted(u for u in units if u[1] == 'pattern' or 'pattern' not in ORDER)
    assert max(STEP_LIST) <= len(order)
    pd.DataFrame({'position': np.arange(1, len(order) + 1), 'variable': [u[0] for u in order], 'unit': [u[1] for u in order]}).to_csv(
        OUT / 'order.csv', index=False)
    folds = m39.gkf(y, g, 5)
    steps_f, oof_f, seed_f = OUT / 'steps.csv', OUT / 'oof_probs.csv', OUT / 'runs_seed.csv'
    steps = pd.read_csv(steps_f).to_dict('records') if steps_f.exists() else []
    oof = pd.read_csv(oof_f) if oof_f.exists() else pd.DataFrame({'label': y})
    srows = pd.read_csv(seed_f).to_dict('records') if seed_f.exists() else []
    done = {r['step'] for r in steps}
    for k in STEP_LIST:
        if k in done:
            continue
        removed = order[:k]
        drop = sorted(c for u in removed for c in cols[u])
        keep = np.array([c for c in range(3 * V) if c not in drop])
        p_oof = np.full(len(y), np.nan)
        for f, (tr, te) in enumerate(folds):
            i_tr, i_va = m39.gkf(y[tr], g[tr], 7)[0]
            tr_in, va = tr[i_tr], tr[i_va]
            X_in = m14c.build(raw, COND, tr_in)[:, :, keep]; X = m14c.build(raw, COND, tr)[:, :, keep]
            ps = []
            for s in m39.SEEDS:
                _, ep = m39.train(X_in[tr_in], y[tr_in], X_in[va], y[va], X_in.shape[2], s)
                model, _ = m39.train(X[tr], y[tr], None, None, X.shape[2], s, max_epochs=max(1, ep))
                ps.append(exp41.predict_probs(model, X[te]))
                srows.append(dict(step=k, fold=f, seed=s, best_epoch=ep))
            p_oof[te] = np.mean(ps, axis=0)
        a, b = exp41.evaluate(y, p_oof)
        oof[f'step_{k}'] = p_oof
        steps.append(dict(order=ORDER, step=k, removed_unit=f'{removed[-1][0]}|{removed[-1][1]}', n_input_cols=len(keep),
                          oof_auroc=a, oof_auprc=b))
        oof.to_csv(oof_f, index=False); pd.DataFrame(steps).to_csv(steps_f, index=False); pd.DataFrame(srows).to_csv(seed_f, index=False)
        print(f'[{ORDER}] step {k}: -{removed[-1][0]}|{removed[-1][1]} 입력 열 {len(keep)}, OOF AUROC={a:.4f} AUPRC={b:.4f}', flush=True)
    print(f'[{ORDER}] 끝', flush=True)


if __name__ == '__main__':
    main()
