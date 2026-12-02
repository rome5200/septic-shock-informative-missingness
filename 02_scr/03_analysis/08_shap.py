"""
08_shap: SHAP 기여도 - 중간안 B 주 코호트 6시간 LSTM x+m+Δt, 시드 5개 앙상블
실행 위치: 저장소 루트, Python 환경(GPU).  python 02_scr/03_analysis/08_shap.py

shap_core.py를 그대로 불러 입력과 대조 기준만 중간안 B로 바꿔 실행한다(계산 코드는 shap_core의 main 그대로).
    코호트·특징 : 01_data/23_model_input_midB (09_final_cohort.py)
    대조 기준   : 03_result/review_midB/midB_lstm_stable/oof_probs_h6.csv 의 x_m_dt (01_train_lstm의 OOF와 같아야 함)
    출력        : 03_result/review_midB/shap_lstm_h6/ (shap_core와 같은 파일 구성)
설정은 shap_core와 같다: 기준 모델 = 고정 시점 6시간 LSTM x+m+Δt 시드 5개 앙상블,
위험군 = 양성률 배수 기준(예측확률 < 양성률 / 양성률 1~3배 / 3배 이상), fold당 설명 표본 500개, 배경 200개.
"""
import os
import sys
from importlib import import_module
from pathlib import Path

D = '01_data/23_model_input_midB'
os.environ.setdefault('FEAT_TMPL', D + '/features_4ch_horizon_{h}h_midB.csv')
os.environ.setdefault('COHORT_TMPL', D + '/cohort_horizon_{h}h_midB.csv')
os.environ.setdefault('OUT_DIR', '03_result/review_midB/shap_lstm_h6')
Path(os.environ['OUT_DIR']).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf8')
shap_core = import_module('shap_core')
shap_core.REF = '03_result/review_midB/midB_lstm_stable/oof_probs_h6.csv'
assert str(shap_core.OUT).replace('\\', '/') == os.environ['OUT_DIR']
shap_core.main()
