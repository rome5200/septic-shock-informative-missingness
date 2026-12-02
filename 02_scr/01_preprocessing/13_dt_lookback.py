"""
13_dt_lookback: 중간안 B의 Δt 소급판 특징
실행 위치: 저장소 루트.  python 02_scr/01_preprocessing/13_dt_lookback.py

dt_lookback_core.py의 코드를 그대로 실행한다. 바꾸는 것은 입력·출력 경로와 파일 이름뿐이다
(dt_lookback_core는 파일 이름에 v3f_A가 박혀 있어 중간안 B 파일을 읽지 못한다).
소급 정의는 dt_lookback_core와 같다(ICU 입실 이후 전체): 창 안 첫 측정 전 구간의 Δt를 입실 이후 마지막 측정부터의
실제 경과 구간 수로 바꾸고, 입실 후 측정이 한 번도 없으면 입실 후 경과 시간. 입실 전 기록은 쓰지 않는다. x_t, m_t는 그대로.

입력: 01_data/23_model_input_midB/{cohort,features_4ch}_horizon_{h}h_midB.csv
출력: 01_data/27_model_input_midB_dtlb/features_4ch_horizon_{h}h_midB_dtlb.csv, dt_lookback_summary.csv
"""
import os
from pathlib import Path

os.environ['IN_DIR'] = '01_data/23_model_input_midB'
os.environ['OUT_DIR'] = '01_data/27_model_input_midB_dtlb'
os.environ['SUFFIX'] = ''
src = Path('02_scr/01_preprocessing/dt_lookback_core.py').read_text(encoding='utf-8')
assert src.count('_v3f_A{SUF}') == 3, 'dt_lookback_core의 파일 이름 틀이 바뀜'
exec(compile(src.replace('_v3f_A{SUF}', '_midB'), 'dt_lookback_core.py(midB)', 'exec'), {'__name__': '__main__'})
