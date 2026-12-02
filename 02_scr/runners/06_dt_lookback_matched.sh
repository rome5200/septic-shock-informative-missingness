#!/bin/bash
# 중간안 B 입실 후 경과 시간 맞춤 코호트에서 Δt 소급 비교.
# LSTM만, 시계 6·12·24 h, 01_train_lstm.py 그대로(05_dt_lookback.sh와 같은 구성).
#   1) 소급 정의 : 특징 01_data/28_model_input_midB_tm_dtlb (14_dt_lookback_matched), 조건 dt·x_dt·x_m_dt → tm_dtlb/lstm
#   2) 현재 정의 : 특징 01_data/26_model_input_midB_tm, 조건 dt·x_dt → tm_dtlb/lstm_cur
#      (x와 x_m_dt는 03_admit_matched.sh의 tm/lstm 결과를 그대로 씀. tm/lstm은 건드리지 않음)
#   3) 비교 : 07_dt_lookback_compare_matched (06_dt_lookback_compare와 같은 계산 + 경과 시간 점검)
# 사용: bash 02_scr/runners/06_dt_lookback_matched.sh
cd "$(dirname "$0")/../.." || exit 1   # repository root
PY="${PY:-python}"
mkdir -p 03_result/review_midB
export PYTHONIOENCODING=utf8
T=02_scr/02_training; A=02_scr/03_analysis
R=03_result/review_midB/tm_dtlb
FLB='01_data/28_model_input_midB_tm_dtlb/features_4ch_horizon_{h}h_midB_tm_dtlb.csv'
FCUR='01_data/26_model_input_midB_tm/features_4ch_horizon_{h}h_midB_tm.csv'
C='01_data/26_model_input_midB_tm/cohort_horizon_{h}h_midB_tm.csv'
mkdir -p $R/lstm $R/lstm_cur
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $R/tm_dtlb.log; }

log "학습 시작(소급)"
for h in 6 12 24; do
  env FEAT_TMPL="$FLB" COHORT_TMPL="$C" CONDITIONS=dt,x_dt,x_m_dt HORIZONS=$h OUT_DIR=$R/lstm "$PY" $T/01_train_lstm.py >> $R/lstm/run_h$h.log 2>&1 &
done
wait
log "소급 학습 끝: oof $(ls $R/lstm/oof_probs_h*.csv 2>/dev/null | wc -l)/3, 학습 시작(현재 dt·x_dt)"
for h in 6 12 24; do
  env FEAT_TMPL="$FCUR" COHORT_TMPL="$C" CONDITIONS=dt,x_dt HORIZONS=$h OUT_DIR=$R/lstm_cur "$PY" $T/01_train_lstm.py >> $R/lstm_cur/run_h$h.log 2>&1 &
done
wait
log "학습 끝: oof 소급 $(ls $R/lstm/oof_probs_h*.csv 2>/dev/null | wc -l)/3, 현재 $(ls $R/lstm_cur/oof_probs_h*.csv 2>/dev/null | wc -l)/3"
"$PY" $A/07_dt_lookback_compare_matched.py > $R/compare.log 2>&1
log "끝: 비교 $(ls $R/compare_B10000.csv 2>/dev/null | wc -l)/1, 경과 시간 점검 $(ls $R/elapsed_check.csv 2>/dev/null | wc -l)/1"
