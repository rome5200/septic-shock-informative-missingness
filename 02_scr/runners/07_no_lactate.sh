#!/bin/bash
# 중간안 B 젖산 세 채널 제거.
# 젖산의 값·측정 지시자·경과 시간을 x 조건과 x_m_dt 조건 양쪽에서 빼고 다시 학습.
# LSTM만. 시계 6·12·24 h, 01_train_lstm.py 그대로.
# 판정(결과 전에 정함):
#   일치 = 향상의 부호가 주 분석과 같고 점추정치가 주 분석 향상의 95% CI 안. 약화 = 부호는 같으나 주 분석 CI 하한보다 작음. 소실 = 0 이하.
#   주 분석 향상(AUROC, 6/12/24 h): 0.044 [0.033, 0.055] / 0.034 [0.021, 0.047] / 0.016 [0.003, 0.030]
# 사용: bash 02_scr/runners/07_no_lactate.sh
cd "$(dirname "$0")/../.." || exit 1   # repository root
PY="${PY:-python}"
mkdir -p 03_result/review_midB
export PYTHONIOENCODING=utf8
T=02_scr/02_training; A=02_scr/03_analysis
R=03_result/review_midB/nolac
F='01_data/23_model_input_midB/features_4ch_horizon_{h}h_midB.csv'
FN='01_data/29_model_input_midB_nolac/features_4ch_horizon_{h}h_midB_nolac.csv'
C='01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv'
mkdir -p $R/lstm
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $R/nolac.log; }

log "학습 시작"
for h in 6 12 24; do
  env FEAT_TMPL="$FN" COHORT_TMPL="$C" CONDITIONS=x,x_m_dt HORIZONS=$h OUT_DIR=$R/lstm "$PY" $T/01_train_lstm.py >> $R/lstm/run_h$h.log 2>&1 &
done
wait
log "학습 끝: oof $(ls $R/lstm/oof_probs_h*.csv 2>/dev/null | wc -l)/3"
"$PY" $A/02_bootstrap_multimodel.py $R/bootstrap_B10000 "$F" "$C" 6,12,24 lstm=03_result/review_midB/midB_lstm_stable lstm_nolac=$R/lstm > $R/bootstrap.log 2>&1
log "끝: 02_bootstrap_multimodel $(ls $R/bootstrap_B10000/summary.csv 2>/dev/null | wc -l)/1"
