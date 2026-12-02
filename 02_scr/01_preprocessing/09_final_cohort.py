"""
09_final_cohort: 중간안 B 코호트 (게재본 주 분석 표본)
실행 위치: 저장소 루트.  python 02_scr/01_preprocessing/09_final_cohort.py

취지
    투고본의 판정 정의와 예측 시점(03_windowed_sofa·04_shock_onset·05_prediction_times의 출력)을 그대로 두고, 오류 수정과 최소한의 제외만 적용한 코호트.
    재추출은 하지 않는다. 투고본 표본(01_data/03_model_input/*_v2.csv)에서 행만 고르므로
    남는 표본의 예측 시점과 특징 값은 투고본과 같다.

적용 순서
    E1  SOFA 요량 계산 수정 + GCS 세 항목이 모두 있는 기록만 사용 → 패혈증이 아니게 되는 체류 제외
        (08_exclusion_flags의 C1 + C2: 요량 = 창 합계 ÷ 창 안 ICU 시간, 24 h 미만이면 미판정)
    E2  감염의심 후 72 h를 넘겨 쇼크 기준을 충족한 체류를 음성에서 제외 (투고본은 음성에 포함)
    X1  예측 시점까지 관측된 기록만으로 쇼크 기준 세 가지를 이미 충족한 표본 제외, 양성·음성 모두 (07_prior_shock_flags의 INF)
    X2  예측 시점에 승압제 투여 중인 표본 제외, 양성·음성 모두
        (vaso.csv 행을 1 h 이내 간격이면 한 구간으로 병합, 구간 시작 ≤ p ≤ 구간 끝)
    도파민 용량 단위 오류(03_windowed_sofa)는 투고본 판정에 영향이 없다: 도파민 행은 용량과 무관하게 2점 이상이므로 SOFA ≥ 2가 그대로다.

입력 (읽기 전용)
    01_data/03_model_input/cohort_horizon_{h}h_v2.csv, features_4ch_horizon_{h}h_v2.csv
    03_result/review_v3_verification/r06_sample_flags.csv  (08_exclusion_flags.py의 표본별 플래그:
        c12_lost = E1, late_neg = E2, INF = X1(07_prior_shock_flags.py), vaso_at_p = X2)
    01_data/01_processed_files/vaso.csv  (X2를 이 스크립트에서 다시 계산해 08_exclusion_flags 플래그와 대조)
출력: 01_data/23_model_input_midB/
    cohort_horizon_{h}h_midB.csv, features_4ch_horizon_{h}h_midB.csv, flags_all.csv(투고본 전 표본의 제외 사유), summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf8')
SRC = Path('01_data/03_model_input')
FLAGS = Path('03_result/review_v3_verification/r06_sample_flags.csv')
OUT = Path('01_data/23_model_input_midB')
OUT.mkdir(parents=True, exist_ok=True)
H = 3600
HS = [6, 12, 24]

flags = pd.read_csv(FLAGS, encoding='utf-8-sig')

# X2 재계산용: 1 h 이내 간격 병합 구간
vaso = pd.read_csv('01_data/01_processed_files/vaso.csv', sep='|').sort_values(['stay_id', 'starttime'])
merged = {}
for sid, g in vaso.groupby('stay_id'):
    segs = []
    for st, en in zip(g.starttime.values, g.endtime.values):
        if segs and st <= segs[-1][1] + H:
            segs[-1][1] = max(segs[-1][1], en)
        else:
            segs.append([st, en])
    merged[sid] = np.array(segs, dtype=float)


def vaso_running(sid, t):
    s = merged.get(sid)
    return s is not None and bool(((s[:, 0] <= t) & (s[:, 1] >= t)).any())


rows, allflags = [], []
for h in HS:
    coh = pd.read_csv(SRC / f'cohort_horizon_{h}h_v2.csv')
    f = flags[flags.h == h].set_index('stay_id')
    assert coh.stay_id.is_unique and set(coh.stay_id) == set(f.index), '08_exclusion_flags 플래그와 투고본 코호트의 표본이 다름'
    f = f.loc[coh.stay_id]
    assert (f.label.values == coh.label.values).all()
    assert np.allclose(f.prediction_time.values, coh.prediction_time.values)

    x2 = np.array([vaso_running(s, p) for s, p in zip(coh.stay_id.values, coh.prediction_time.values)])
    assert (x2 == f.vaso_at_p.values).all(), f'h={h}: 승압제 투여 중 플래그가 08_exclusion_flags와 다름 ({(x2 != f.vaso_at_p.values).sum()}건)'

    d = coh[['stay_id', 'subject_id', 'label']].copy()
    d['h'] = h
    d['E1_not_sepsis'] = f.c12_lost.values.astype(bool)
    d['E2_late_shock_neg'] = f.late_neg.values.astype(bool)
    d['X1_already_met'] = f.INF.values.astype(bool)
    d['X2_vaso_at_p'] = x2
    keep = np.ones(len(d), bool)
    steps = [('투고본', None), ('E1 SOFA 수정', 'E1_not_sepsis'), ('E2 늦은 쇼크 음성 제외', 'E2_late_shock_neg'),
             ('X1 이미 기준 충족 제외', 'X1_already_met'), ('X2 승압제 투여 중 제외 (중간안 B)', 'X2_vaso_at_p')]
    for name, col in steps:
        if col:
            keep &= ~d[col].values
        k = d[keep]
        rows.append(dict(h=h, step=name, positives=int((k.label == 1).sum()), negatives=int((k.label == 0).sum()),
                         total=len(k), patients=k.subject_id.nunique(),
                         positive_rate_pct=round(100 * (k.label == 1).mean(), 2)))
    d['keep_midB'] = keep
    allflags.append(d)

    out_c = coh[keep].reset_index(drop=True)
    feat = pd.read_csv(SRC / f'features_4ch_horizon_{h}h_v2.csv')
    assert (feat.stay_id.values == coh.stay_id.values).all() or set(feat.stay_id) == set(coh.stay_id)
    out_f = feat[feat.stay_id.isin(set(out_c.stay_id))].reset_index(drop=True)
    assert len(out_f) == len(out_c) and out_f.stay_id.is_unique
    out_c.to_csv(OUT / f'cohort_horizon_{h}h_midB.csv', index=False)
    out_f.to_csv(OUT / f'features_4ch_horizon_{h}h_midB.csv', index=False)
    print(f'h={h}: 양성 {int((out_c.label == 1).sum()):,} / 음성 {int((out_c.label == 0).sum()):,} / 전체 {len(out_c):,}', flush=True)

S = pd.DataFrame(rows)
S.to_csv(OUT / 'summary.csv', index=False, encoding='utf-8-sig')
pd.concat(allflags).to_csv(OUT / 'flags_all.csv', index=False, encoding='utf-8-sig')
print(S.to_string(index=False))
