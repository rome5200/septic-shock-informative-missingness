"""
13_ablation_summary: 입력 단위 누적 제거 결과 집계 - 중간안 B 주 코호트
실행 위치: 저장소 루트. 재학습 없음.  python 02_scr/03_analysis/13_ablation_summary.py   (SET=pattern이면 패턴 단위만 제거한 순서를 집계)

ablation_summary_core.py의 코드를 그대로 실행한다. 바꾸는 것은 입력·출력 경로와 파일 이름, 요약 제목뿐이다.
    제거 분석 출력 : 03_result/review_midB/ablation_lstm_h6/<shap|random_101..105>/ (12_ablation.py를 환경변수로 중간안 B에 실행)
    단계 0         : 03_result/review_midB/midB_lstm_stable/oof_probs_h6.csv 의 x_m_dt
    코호트         : 01_data/23_model_input_midB
    출력           : 03_result/review_midB/ablation_lstm_h6/summary/ (ablation_summary_core와 같은 파일 구성)
대비(SHAP 순서 − 단계 0, 무작위 5개 평균 − 단계 0, SHAP 순서 − 무작위 평균)와 환자 단위 군집 부트스트랩 B = 10,000은 ablation_summary_core와 같다.
"""
from pathlib import Path

src = Path('02_scr/03_analysis/ablation_summary_core.py').read_text(encoding='utf-8')
REPL = [("D = '01_data/14_model_input_v3_admitmatched'", "D = '01_data/23_model_input_midB'", 1),
        ("R = Path('03_result/review_admit_matched')", "R = Path('03_result/review_midB')", 1),
        ('_v3f_A_tm.csv', '_midB.csv', 2),
        ("R / f'A_tm_lstm_stable/oof_probs_h{H}.csv'", "R / f'midB_lstm_stable/oof_probs_h{H}.csv'", 1),
        ('경과 시간 맞춤 코호트, 군집 부트스트랩', '중간안 B 주 코호트, 군집 부트스트랩', 1)]
for a, b, n in REPL:
    assert src.count(a) == n, f'ablation_summary_core의 코드가 바뀜: {a}'
    src = src.replace(a, b)
exec(compile(src, 'ablation_summary_core.py(midB)', 'exec'), {'__name__': '__main__'})
