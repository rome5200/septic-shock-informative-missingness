"""
15_no_lactate: 중간안 B 주 표본에서 젖산의 세 채널을 모두 뺀 특징
실행 위치: 저장소 루트. 입력은 읽기만 한다.  python 02_scr/01_preprocessing/15_no_lactate.py

학습 스크립트(01_train_lstm)는 열 이름에서 변수를 읽으므로 x_t 조건과 x_t+m_t+Δt 조건 모두에서 젖산이 빠진다(변수 21개 → 20개).
행 순서와 나머지 열은 그대로이므로 코호트 파일은 01_data/23_model_input_midB의 것을 그대로 쓴다.

입력: 01_data/23_model_input_midB/features_4ch_horizon_{h}h_midB.csv
출력: 01_data/29_model_input_midB_nolac/features_4ch_horizon_{h}h_midB_nolac.csv
"""
import os
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding='utf8')
IN, OUT = '01_data/23_model_input_midB', '01_data/29_model_input_midB_nolac'
os.makedirs(OUT, exist_ok=True)
for h in (6, 12, 24):
    f = pd.read_csv(f'{IN}/features_4ch_horizon_{h}h_midB.csv')
    lac = [k for k in f.columns if re.match(r'Lactate_t\d+_', k)]
    kinds = sorted({k.split('_')[-1] for k in lac})
    assert len(lac) % 12 == 0 and {'val', 'meas', 'tslm'} <= set(kinds), (len(lac), kinds)
    g = f.drop(columns=lac)
    assert not any('Lactate' in k for k in g.columns) and len(g) == len(f)
    g.to_csv(f'{OUT}/features_4ch_horizon_{h}h_midB_nolac.csv', index=False)
    nvar = len({k.split('_t')[0] for k in g.columns if re.search(r'_t\d+_val$', k)})
    print(f'h={h}: 표본 {len(g):,}, 젖산 열 {len(lac)}개 제거({", ".join(kinds)}), 남은 변수 {nvar}개, 열 {f.shape[1]} → {g.shape[1]}')
