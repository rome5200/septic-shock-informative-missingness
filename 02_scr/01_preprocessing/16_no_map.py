"""
16_no_map: 중간안 B 주 표본에서 MAP의 세 채널, 또는 젖산과 MAP의 세 채널을 모두 뺀 특징
실행 위치: 저장소 루트. 입력은 읽기만 한다.  python 02_scr/01_preprocessing/16_no_map.py

쇼크 정의(승압제 + MAP < 65 + 젖산 > 2)의 구성요소 가운데
입력 변수인 것(MAP, 젖산)을 빼도 측정 패턴의 향상이 남는지 본다. 젖산만 뺀 판은 15_no_lactate(01_data/29_model_input_midB_nolac)에 있다.
규칙은 15_no_lactate와 같다: 해당 변수의 val·meas·tslm(있으면 freq) 열을 모두 뺀다. 학습 스크립트(01_train_lstm)는 열 이름에서 변수를 읽으므로
x_t 조건과 x_t+m_t+Δt 조건 모두에서 빠진다. 행 순서와 나머지 열은 그대로이므로 코호트 파일은 01_data/23_model_input_midB의 것을 쓴다.

입력: 01_data/23_model_input_midB/features_4ch_horizon_{h}h_midB.csv
출력: 01_data/30_model_input_midB_nomap/features_4ch_horizon_{h}h_midB_nomap.csv           (MAP 제거, 변수 20개)
      01_data/31_model_input_midB_nolacmap/features_4ch_horizon_{h}h_midB_nolacmap.csv     (젖산 + MAP 제거, 변수 19개)
"""
import os
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding='utf8')
IN = '01_data/23_model_input_midB'
VARIANTS = {'nomap': ('01_data/30_model_input_midB_nomap', ['MAP']), 'nolacmap': ('01_data/31_model_input_midB_nolacmap', ['Lactate', 'MAP'])}
for h in (6, 12, 24):
    f = pd.read_csv(f'{IN}/features_4ch_horizon_{h}h_midB.csv')
    for name, (out, drop_vars) in VARIANTS.items():
        os.makedirs(out, exist_ok=True)
        cols = [k for k in f.columns if any(re.match(rf'{v}_t\d+_', k) for v in drop_vars)]
        kinds = sorted({k.split('_')[-1] for k in cols})
        assert len(cols) % 12 == 0 and len(cols) // 12 == len(drop_vars) * len(kinds) and {'val', 'meas', 'tslm'} <= set(kinds), (len(cols), kinds)
        g = f.drop(columns=cols)
        assert len(g) == len(f) and not any(re.match(rf'{v}_t\d+_', k) for v in drop_vars for k in g.columns)
        assert (g.stay_id.to_numpy() == f.stay_id.to_numpy()).all()
        g.to_csv(f'{out}/features_4ch_horizon_{h}h_midB_{name}.csv', index=False)
        nvar = len({k.split('_t')[0] for k in g.columns if re.search(r'_t\d+_val$', k)})
        print(f'h={h} {name}: 표본 {len(g):,}, {"+".join(drop_vars)} 열 {len(cols)}개 제거({", ".join(kinds)}), 남은 변수 {nvar}개, 열 {f.shape[1]} → {g.shape[1]}', flush=True)
