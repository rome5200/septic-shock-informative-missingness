"""
14_dt_lookback_matched: 중간안 B 입실 후 경과 시간 맞춤 코호트의 Δt 소급판 특징
실행 위치: 저장소 루트.  python 02_scr/01_preprocessing/14_dt_lookback_matched.py

왜 필요한가: 주 코호트(23)에서는 양성과 음성의 입실 후 경과 시간 분포가 달라(경과 시간 단독 AUROC 0.61/0.67/0.78),
소급 Δt가 담는 "입실 후 얼마나 지났는가"만으로 성능이 오른다. 경과 시간을 맞춘 코호트(26, KS 0.02)에서 같은 비교를 해야
소급 자체의 효과를 볼 수 있다.

dt_lookback_core.py의 코드를 그대로 실행한다(13_dt_lookback과 같은 방식). 바꾸는 것은 입력·출력 경로와 파일 이름뿐이다.
소급 정의는 dt_lookback_core와 같다(ICU 입실 이후 전체). x_t, m_t는 그대로.

입력: 01_data/26_model_input_midB_tm/{cohort,features_4ch}_horizon_{h}h_midB_tm.csv
출력: 01_data/28_model_input_midB_tm_dtlb/features_4ch_horizon_{h}h_midB_tm_dtlb.csv, dt_lookback_summary.csv
"""
import os
from pathlib import Path

os.environ['IN_DIR'] = '01_data/26_model_input_midB_tm'
os.environ['OUT_DIR'] = '01_data/28_model_input_midB_tm_dtlb'
os.environ['SUFFIX'] = ''
src = Path('02_scr/01_preprocessing/dt_lookback_core.py').read_text(encoding='utf-8')
assert src.count('_v3f_A{SUF}') == 3, 'dt_lookback_core의 파일 이름 틀이 바뀜'
exec(compile(src.replace('_v3f_A{SUF}', '_midB_tm'), 'dt_lookback_core.py(midB_tm)', 'exec'), {'__name__': '__main__'})
