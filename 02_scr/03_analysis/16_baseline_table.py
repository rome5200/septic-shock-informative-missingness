"""
16_baseline_table: 기저 특성 표 - 중간안 B 주 분석 표본, 시계별 양성 대 음성
실행 위치: 저장소 루트. 재학습 없음, 입력은 읽기만 한다.  python 02_scr/03_analysis/16_baseline_table.py

baseline_core.py의 코드를 그대로 실행한다. 바꾸는 것은 입력·출력 경로와 파일 이름, 제목, 그리고 SOFA 한 가지다.
  SOFA: 중간안 B 코호트 파일의 sofa_score는 투고본 값(요량·GCS 오류가 들어 있음)이므로 쓰지 않는다.
        11_hourly_cohort.py의 앞부분(판정 코드, "표본 표" 앞까지)을 그대로 실행해 요량·GCS를 고친 구성요소 합(창 τinf −48 ~ +24 h의 구성요소별 최댓값 합,
        기저 0 가정)을 얻어 넣는다. 11_hourly_cohort는 그 값이 09_final_cohort의 플래그(E1)와 맞는지 대조한다. baseline_core의 "SOFA 증가"(재설계의 기저 차감 값)가 아니라 "SOFA 점수"다.
  그 밖의 변수와 요약 방법(중앙값 [IQR], Mann-Whitney U, 카이제곱/Fisher, SMD)은 baseline_core와 같다.
덧붙여 그림 1에 쓸 코호트 단계별 수(패혈증 재실, 쇼크 재실)를 cohort_counts.csv로 저장한다.

입력: 01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv, 01_data/01_processed_files/{demog,icustays,mechvent}.csv, 11_hourly_cohort가 읽는 원자료
출력: 03_result/review_midB/baseline_table/ baseline_long.csv, baseline_table.md, cohort_counts.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding='utf8')
src34 = Path('02_scr/01_preprocessing/11_hourly_cohort.py').read_text(encoding='utf-8')
MARK = '# ================================================================ 표본 표'
assert src34.count(MARK) == 1
g34 = {'__name__': 'r41_judgement'}
exec(compile(src34.split(MARK)[0], '11_hourly_cohort.py(판정)', 'exec'), g34)
X, c12, st = g34['X'], g34['c12'], g34['st']
SOFA_FIX = X.sum(axis=1, min_count=1)
assert set(SOFA_FIX.index[SOFA_FIX >= 2]) == c12
OUT = Path('03_result/review_midB/baseline_table'); OUT.mkdir(parents=True, exist_ok=True)


def all_stay_counts():
    """원고 표 1·그림 1용: 패혈증 재실 전체(예측 시각이 없는 재실 포함)에서 SOFA 수정 뒤의 패혈증·쇼크 재실 수.
    11_hourly_cohort의 E1 코드와 같은 계산을, 11_hourly_cohort가 예측 시각이 있는 재실로 좁혀 읽은 자료 대신 전체 재실 자료로 다시 한다."""
    import numpy as np
    PF, sofa, shock, win = g34['PF'], g34['sofa'], g34['shock'], g34['win']
    in_win, crea_s, uo_s, gcs_s, unix, CREA_ID = (g34[k] for k in ('in_win', 'crea_s', 'uo_s', 'gcs_s', 'unix', 'CREA_ID'))
    sep = set(sofa.loc[sofa.sofa_criteria == 1, 'stay_id'])
    lab = []
    for f, tc in [('labs_ce.csv', 'charttime'), ('labs_le.csv', 'timestp')]:
        for ch in pd.read_csv(f'{PF}/{f}', sep='|', usecols=['stay_id', tc, 'itemid', 'valuenum'], chunksize=5_000_000):
            ch = ch[(ch.itemid == CREA_ID) & ch.stay_id.isin(sep)].dropna(subset=['valuenum']).rename(columns={tc: 'charttime'})
            lab.append(ch[['stay_id', 'charttime', 'valuenum']])
    crea = in_win(pd.concat(lab))
    crea = crea.assign(s=crea.valuenum.map(crea_s)).groupby('stay_id').s.max().rename('crea')
    uo_raw = pd.read_csv(f'{PF}/uo.csv', sep='|'); uo_raw = uo_raw[uo_raw.stay_id.isin(sep)]
    uo = in_win(uo_raw).groupby('stay_id').value.sum().rename('uo_ml').to_frame().join(win.set_index('stay_id').icu_h)
    uo['s_c1'] = (uo.uo_ml / (uo.icu_h / 24)).where(uo.icu_h >= 24).map(uo_s)
    ren = pd.concat([crea, uo[['s_c1']]], axis=1); ren['renal_c1'] = ren[['crea', 's_c1']].max(axis=1)
    g = pd.read_csv(f'{PF}/gcs_raw_extract.csv', usecols=['stay_id', 'charttime', 'itemid', 'valuenum']); g = g[g.stay_id.isin(sep)]
    g['charttime'] = unix(g.charttime)
    g = g.pivot_table(index=['stay_id', 'charttime'], columns='itemid', values='valuenum', aggfunc='first').reset_index()
    g['n_comp'] = g[[220739, 223900, 223901]].notna().sum(axis=1); g['tot'] = g[[220739, 223900, 223901]].sum(axis=1, min_count=1)
    g = in_win(g); gc = g[g.n_comp == 3]
    neuro_full = gc.assign(s=gc.tot.map(gcs_s)).groupby('stay_id').s.max().rename('neuro_full')
    S = sofa[sofa.sofa_criteria == 1].set_index('stay_id').join([ren[['renal_c1']], neuro_full])
    XA = S[['sofa_resp', 'sofa_neuro', 'sofa_cardio', 'sofa_liver', 'sofa_renal', 'sofa_hema']].copy()
    XA['sofa_renal'], XA['sofa_neuro'] = S.renal_c1, S.neuro_full
    c12_all = set(XA.index[XA.sum(axis=1, min_count=1) >= 2])
    assert c12_all & set(st.stay_id) == c12, '전체 재실로 다시 계산한 판정이 11_hourly_cohort의 판정과 다름'
    sh = set(shock.stay_id)
    return pd.DataFrame([dict(step='투고본 패혈증 재실 (SOFA ≥ 2)', n=len(sep)),
                         dict(step='SOFA 수정 뒤 패혈증 재실', n=len(c12_all)),
                         dict(step='투고본 쇼크 재실 (τinf 이후 승압제, 72 h 이내)', n=len(sh)),
                         dict(step='SOFA 수정 뒤 쇼크 재실', n=len(sh & c12_all)),
                         dict(step='(참고) 예측 시각이 있는 패혈증 재실, 투고본', n=len(st)),
                         dict(step='(참고) 예측 시각이 있는 패혈증 재실, SOFA 수정 뒤', n=int(st.stay_id.isin(c12).sum())),
                         dict(step='(참고) 그중 쇼크 재실, SOFA 수정 뒤', n=int((st.stay_id.isin(c12) & st.shock_time.notna()).sum()))])


cnt = all_stay_counts()
cnt.to_csv(OUT / 'cohort_counts.csv', index=False, encoding='utf-8-sig'); print(cnt.to_string(index=False), flush=True)

src = Path('02_scr/03_analysis/baseline_core.py').read_text(encoding='utf-8')
REPL = [("D = '01_data/14_model_input_v3_admitmatched'", "D = '01_data/23_model_input_midB'", 1),
        ("OUT = Path('03_result/review_admit_matched/baseline_table')", "OUT = Path('03_result/review_midB/baseline_table')", 1),
        ("        c = pd.read_csv(f'{D}/cohort_horizon_{h}h_v3f_A_tm.csv')\n",
         "        c = pd.read_csv(f'{D}/cohort_horizon_{h}h_midB.csv')\n"
         "        c['sofa_score'] = c.stay_id.map(SOFA_FIX)\n"
         "        assert c.sofa_score.notna().all() and (c.sofa_score >= 2).all(), 'SOFA 수정값이 없거나 2 미만인 재실이 있음'\n", 1),
        ("('sofa_score', 'SOFA increase at sepsis onset')", "('sofa_score', 'SOFA score at sepsis onset')", 1),
        ("'# baseline_core 기저 특성 (경과 시간 맞춤 코호트 A, 체류 단위)\\n'", "'# 16_baseline_table 기저 특성 (중간안 B 주 분석 표본, 체류 단위)\\n'", 1),
        ("패혈증 판정 SOFA 증가 = 창 SOFA[τinf −48 ~ +24 h] − 기저 SOFA[τinf −72 ~ −48 h].",
         "패혈증 판정 SOFA 점수 = 창 SOFA[τinf −48 ~ +24 h](요량·GCS 계산 수정 후, 기저 0 가정).", 1)]
for a, b, k in REPL:
    assert src.count(a) == k, f'baseline_core의 코드가 바뀜: {a[:60]}'
    src = src.replace(a, b)
exec(compile(src, 'baseline_core.py(midB)', 'exec'), {'__name__': '__main__', 'SOFA_FIX': SOFA_FIX})
