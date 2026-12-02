"""
14_calibration: 보정 지표 - 중간안 B 주 코호트, 환자 단위 군집 부트스트랩
실행 위치: 저장소 루트. 재학습 없음.  python 02_scr/03_analysis/14_calibration.py

calibration_core.py의 코드를 그대로 실행한다. 바꾸는 것은 입력·출력 경로와 파일 이름, 요약 제목뿐이다.
    예측값 : 03_result/review_midB/midB_lstm_stable(6개 조건), midB_xgb_seedavg·midB_grud_stable(x, x_m_dt)의 oof_probs_h{h}.csv
    코호트 : 01_data/23_model_input_midB
    출력   : 03_result/review_midB/calibration_B10000/ (calibration_core와 같은 파일 구성)
지표 정의(Brier score, Brier skill score, 보정 기울기, 보정 절편), 신뢰도 도표의 10분위 구간, 그림 축 상한 0.3,
환자 단위 군집 부트스트랩 B = 10,000은 calibration_core와 같다.
"""
from pathlib import Path

src = Path('02_scr/03_analysis/calibration_core.py').read_text(encoding='utf-8')
REPL = [("R = Path('03_result/review_admit_matched')", "R = Path('03_result/review_midB')", 1),
        ("D = '01_data/14_model_input_v3_admitmatched'", "D = '01_data/23_model_input_midB'", 1),
        ("R / 'A_tm_lstm_stable'", "R / 'midB_lstm_stable'", 1),
        ("R / 'A_tm_xgb_seedavg'", "R / 'midB_xgb_seedavg'", 1),
        ("R / 'A_tm_grud_stable'", "R / 'midB_grud_stable'", 1),
        ('_v3f_A_tm.csv', '_midB.csv', 2),
        ("'# calibration_core 보정 지표 (경과 시간 맞춤 코호트,", "'# calibration_core 보정 지표 (중간안 B 주 코호트,", 1)]
for a, b, n in REPL:
    assert src.count(a) == n, f'calibration_core의 코드가 바뀜: {a}'
    src = src.replace(a, b)
exec(compile(src, 'calibration_core.py(midB)', 'exec'), {'__name__': '__main__'})
