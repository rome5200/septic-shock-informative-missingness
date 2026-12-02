#!/bin/bash
# 중간안 B MAP 세 채널 제거, 젖산 + MAP 세 채널 제거.
# 07_no_lactate.sh(젖산 제거)와 같은 구성: 해당 변수의 값·측정 지시자·경과 시간을 x 조건과 x_m_dt 조건 양쪽에서 빼고 다시 학습.
# LSTM만, 시계 6·12·24 h, 01_train_lstm.py 그대로. 판정 규칙도 07_no_lactate.sh와 같다(결과 전에 정함):
#   일치 = 향상의 부호가 주 분석과 같고 점추정치가 주 분석 향상의 95% CI 안. 약화 = 부호는 같으나 주 분석 CI 하한보다 작음. 소실 = 0 이하.
#   주 분석 향상(AUROC, 6/12/24 h): 0.044 [0.033, 0.055] / 0.034 [0.021, 0.047] / 0.016 [0.003, 0.030]
# 02_bootstrap_multimodel에는 주 분석, 젖산 제거(nolac), MAP 제거, 젖산 + MAP 제거를 함께 넣어 같은 환자 재표본으로 비교한다.
# 사용: bash 02_scr/runners/08_no_map.sh
cd "$(dirname "$0")/../.." || exit 1   # repository root
PY="${PY:-python}"
mkdir -p 03_result/review_midB
export PYTHONIOENCODING=utf8
P=02_scr/01_preprocessing; T=02_scr/02_training; A=02_scr/03_analysis
R=03_result/review_midB/nomap
F='01_data/23_model_input_midB/features_4ch_horizon_{h}h_midB.csv'
C='01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv'
mkdir -p $R/lstm_nomap $R/lstm_nolacmap
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $R/nomap.log; }

log "블록 실험 종료 대기"
log "특징 생성 시작"
"$PY" $P/16_no_map.py > $R/build_40.log 2>&1 || { log "특징 생성 실패"; exit 1; }
log "학습 시작"
for v in nomap nolacmap; do
  FN="01_data/$([ $v = nomap ] && echo 30 || echo 31)_model_input_midB_$v/features_4ch_horizon_{h}h_midB_$v.csv"
  for h in 6 12 24; do
    env FEAT_TMPL="$FN" COHORT_TMPL="$C" CONDITIONS=x,x_m_dt HORIZONS=$h OUT_DIR=$R/lstm_$v "$PY" $T/01_train_lstm.py >> $R/lstm_$v/run_h$h.log 2>&1 &
  done
done
wait
log "학습 끝: oof $(ls $R/lstm_nomap/oof_probs_h*.csv $R/lstm_nolacmap/oof_probs_h*.csv 2>/dev/null | wc -l)/6"
"$PY" $A/02_bootstrap_multimodel.py $R/bootstrap_B10000 "$F" "$C" 6,12,24 lstm=03_result/review_midB/midB_lstm_stable \
  lstm_nolac=03_result/review_midB/nolac/lstm lstm_nomap=$R/lstm_nomap lstm_nolacmap=$R/lstm_nolacmap > $R/bootstrap.log 2>&1
log "끝: 02_bootstrap_multimodel $(ls $R/bootstrap_B10000/summary.csv 2>/dev/null | wc -l)/1"
