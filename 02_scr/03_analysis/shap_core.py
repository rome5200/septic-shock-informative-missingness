"""
shap_core: SHAP 기여도 - 경과 시간 맞춤 코호트 6시간 LSTM x+m+Δt, 시드 5개 앙상블
실행 위치: 저장소 루트, Python 환경(GPU). 원본 01_train_lstm·train_utils·lstm_inputs는 바꾸지 않고 불러 쓴다.

설정: 기준 모델 = 고정 시점(맞춤 코호트) 6시간 LSTM x+m+Δt 시드 5개 앙상블,
  위험군 = 양성률 배수 기준(예측확률 < 양성률 / 양성률 1~3배 / 3배 이상).
학습: 01_train_lstm과 같은 함수(train, gkf)와 같은 fold·시드로 다시 학습한다(01_train_lstm은 모델을 저장하지 않음).
설명 대상: 앙상블 예측확률(시드 5개 모델의 sigmoid 출력 평균 = 보고한 예측값). GradientExplainer.
  fold마다 시험 fold에서 무작위 N_EXPLAIN개(기본 500, RandomState 42), 배경은 학습 fold에서 무작위 200개.
입력 단위(42개 = 변수 21 × 2): 값 단위 = 그 변수의 x_t 열, 패턴 단위 = 그 변수의 m_t 열 + Δt 열.
  단위 기여 = 표본마다 그 단위에 속한 (시간 × 열) SHAP 값의 합, 단위 중요도 = 그 합의 절댓값 평균.
환경변수: SEEDS(기본 42~46), N_EXPLAIN(기본 500), OUT_DIR(기본 03_result/review_admit_matched/shap_lstm_h6)
출력(OUT_DIR): shap_values_h6_x_m_dt.npz, unit_importance.csv(순위), unit_importance_by_risk.csv, channel_share.csv, run.log
"""
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

H, COND = 6, 'x_m_dt'
D = '01_data/14_model_input_v3_admitmatched'
os.environ.setdefault('FEAT_TMPL', D + '/features_4ch_horizon_{h}h_v3f_A_tm.csv')
os.environ.setdefault('COHORT_TMPL', D + '/cohort_horizon_{h}h_v3f_A_tm.csv')
OUT = Path(os.environ.setdefault('OUT_DIR', '03_result/review_admit_matched/shap_lstm_h6'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02_training'))
m39 = import_module('01_train_lstm')        # train, gkf, SEEDS (모듈 수준 코드는 설정만 읽음)
exp41, m14c = m39.exp41, m39.m14c
dev = exp41.device
N_EXPLAIN = int(os.environ.get('N_EXPLAIN', '500'))
REF = '03_result/review_admit_matched/A_tm_lstm_stable/oof_probs_h6.csv'
CH = ['val', 'meas', 'tslm']


class Ensemble(nn.Module):
    """시드별 모델의 sigmoid 출력 평균"""
    def __init__(self, models):
        super().__init__(); self.models = nn.ModuleList(models)

    def forward(self, x):
        return torch.stack([torch.sigmoid(m(x)) for m in self.models]).mean(0)


def main():
    df = pd.read_csv(os.environ['FEAT_TMPL'].format(h=H))
    df = df.merge(pd.read_csv(os.environ['COHORT_TMPL'].format(h=H), usecols=['stay_id', 'subject_id']), on='stay_id',
                  how='left', validate='one_to_one')
    variables = exp41.get_variables(df.columns)
    V = len(variables)
    raw = {c: exp41.build_channel_tensor(df, variables, c) for c in CH}
    y, g = df['label'].to_numpy(), df['subject_id'].to_numpy()
    rng = np.random.RandomState(42)
    oof = np.full(len(y), np.nan)
    parts = []
    for k, (tr, te) in enumerate(m39.gkf(y, g, 5)):
        i_tr, i_va = m39.gkf(y[tr], g[tr], 7)[0]
        tr_in, va = tr[i_tr], tr[i_va]
        X_in = m14c.build(raw, COND, tr_in); X = m14c.build(raw, COND, tr)
        models, ps = [], []
        for s in m39.SEEDS:
            _, ep = m39.train(X_in[tr_in], y[tr_in], X_in[va], y[va], X_in.shape[2], s)
            model, _ = m39.train(X[tr], y[tr], None, None, X.shape[2], s, max_epochs=max(1, ep))
            ps.append(exp41.predict_probs(model, X[te])); models.append(model.eval())
        oof[te] = np.mean(ps, axis=0)
        ens = Ensemble(models).eval()
        s_idx = np.sort(rng.choice(len(te), min(N_EXPLAIN, len(te)), replace=False))
        bg = torch.tensor(X[tr][rng.choice(len(tr), 200, replace=False)], device=dev)
        explainer = shap.GradientExplainer(ens, bg)
        with torch.backends.cudnn.flags(enabled=False):        # cuDNN LSTM은 eval 모드에서 역전파 불가
            sv = np.array(explainer.shap_values(torch.tensor(X[te][s_idx], device=dev)))
        sv = sv.reshape(len(s_idx), X.shape[1], X.shape[2])
        with torch.no_grad():
            p_chk = ens(torch.tensor(X[te][s_idx], device=dev)).cpu().numpy().ravel()
        assert np.allclose(p_chk, oof[te][s_idx], atol=1e-5)
        parts.append(dict(shap_values=sv.astype(np.float32), X_explained=X[te][s_idx], probs=oof[te][s_idx], label=y[te][s_idx],
                          row_idx=te[s_idx], fold=np.full(len(s_idx), k)))
        print(f'fold{k}: test AUROC={roc_auc_score(y[te], oof[te]):.4f}, SHAP {sv.shape}', flush=True)
    ref = pd.read_csv(REF)
    assert (ref['label'].to_numpy() == y).all()
    diff = np.abs(ref[COND].to_numpy() - oof).max()
    print(f'01_train_lstm OOF(x_m_dt)와 최대 차이: {diff:.2e}, 재학습 OOF AUROC={roc_auc_score(y, oof):.4f}, 01_train_lstm OOF AUROC={roc_auc_score(y, ref[COND]):.4f}',
          flush=True)
    cat = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    pi = y.mean()
    risk = np.where(cat['probs'] < pi, 'below_rate', np.where(cat['probs'] < 3 * pi, '1to3x', 'over3x'))
    # 열 = [val(변수 알파벳 순) | meas | tslm]
    sv = cat['shap_values']
    per_col = sv.sum(axis=1)                                   # 표본 × 열 (시간 합)
    unit_val = per_col[:, :V]
    unit_pat = per_col[:, V:2 * V] + per_col[:, 2 * V:]
    units = [(v, 'value') for v in variables] + [(v, 'pattern') for v in variables]
    U = np.concatenate([unit_val, unit_pat], axis=1)           # 표본 × 42
    imp = pd.DataFrame({'variable': [u[0] for u in units], 'unit': [u[1] for u in units],
                        'mean_abs_shap': np.abs(U).mean(0), 'mean_shap': U.mean(0)})
    imp = imp.sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
    imp.insert(0, 'rank', np.arange(1, len(imp) + 1))
    imp.to_csv(OUT / 'unit_importance.csv', index=False)
    rows = []
    for r in ['below_rate', '1to3x', 'over3x', 'all']:
        msk = np.ones(len(risk), bool) if r == 'all' else risk == r
        a = np.abs(U[msk]).mean(0)
        for (v, u), val in zip(units, a):
            rows.append(dict(risk_group=r, n=int(msk.sum()), n_pos=int(cat['label'][msk].sum()), variable=v, unit=u, mean_abs_shap=val))
    pd.DataFrame(rows).to_csv(OUT / 'unit_importance_by_risk.csv', index=False)
    # 채널별 상대 기여: 표본마다 채널(x_t, m_t, Δt)의 |SHAP| 합 / 전체 |SHAP| 합, 위험군별 평균
    a = np.abs(sv).sum(axis=1)
    ch = np.stack([a[:, :V].sum(1), a[:, V:2 * V].sum(1), a[:, 2 * V:].sum(1)], 1)
    share = ch / ch.sum(1, keepdims=True)
    srows = []
    for r in ['below_rate', '1to3x', 'over3x', 'all']:
        msk = np.ones(len(risk), bool) if r == 'all' else risk == r
        m = share[msk].mean(0)
        srows.append(dict(risk_group=r, n=int(msk.sum()), n_pos=int(cat['label'][msk].sum()), x=m[0], m=m[1], dt=m[2], m_plus_dt=m[1] + m[2]))
    sh = pd.DataFrame(srows); sh.to_csv(OUT / 'channel_share.csv', index=False)
    np.savez_compressed(OUT / 'shap_values_h6_x_m_dt.npz', **cat, risk_group=risk, positive_rate=pi, oof_probs=oof,
                        variables=np.array(variables), channels=np.array(CH), oof_max_diff_vs_39=diff,
                        oof_auroc=roc_auc_score(y, oof))
    print(f'양성률={pi:.4f}, 위험군 표본 수=' + str({r: int((risk == r).sum()) for r in ['below_rate', '1to3x', 'over3x']}), flush=True)
    print(sh.round(3).to_string(index=False), flush=True)
    print(imp.head(15).round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
