"""
15_dca: 임계값 기반 지표와 결정곡선분석(DCA) - 중간안 B 주 코호트
실행 위치: 저장소 루트. 재학습 없음.  python 02_scr/03_analysis/15_dca.py

dca_core.py의 코드를 그대로 실행한다. 바꾸는 것은 입력·출력 경로와 파일 이름, 요약 제목뿐이다.
    예측값 : 03_result/review_midB/{midB_lstm_stable, midB_xgb_seedavg, midB_grud_stable}/oof_probs_h{h}.csv (x, x_m_dt)
    코호트 : 01_data/23_model_input_midB
    출력   : 03_result/review_midB/dca_B10000/ (dca_core와 같은 파일 구성)
운영점(특이도 90%·95%, 민감도 80%), 임계 확률 범위(0.005~0.300), 요약 임계 확률(0.02, 0.05, 0.10, 0.15, 0.20),
환자 단위 군집 부트스트랩 B = 10,000은 dca_core와 같다(재설계 때 결과를 보기 전에 고정한 값).
"""
from pathlib import Path

src = Path('02_scr/03_analysis/dca_core.py').read_text(encoding='utf-8')
REPL = [("R = Path('03_result/review_admit_matched')", "R = Path('03_result/review_midB')", 1),
        ("D = '01_data/14_model_input_v3_admitmatched'", "D = '01_data/23_model_input_midB'", 1),
        ("MODELS = {'lstm': R / 'A_tm_lstm_stable', 'xgboost': R / 'A_tm_xgb_seedavg', 'grud': R / 'A_tm_grud_stable'}",
         "MODELS = {'lstm': R / 'midB_lstm_stable', 'xgboost': R / 'midB_xgb_seedavg', 'grud': R / 'midB_grud_stable'}", 1),
        ('_v3f_A_tm.csv', '_midB.csv', 2),
        ('(경과 시간 맞춤 코호트, 군집 부트스트랩', '(중간안 B 주 코호트, 군집 부트스트랩', 1)]
for a, b, n in REPL:
    assert src.count(a) == n, f'dca_core의 코드가 바뀜: {a}'
    src = src.replace(a, b)
exec(compile(src, 'dca_core.py(midB)', 'exec'), {'__name__': '__main__'})
