#!/bin/bash
# 중간안 B Δt 소급 비교. LSTM만, 조건 dt·x_dt·x_m_dt, 시계 6·12·24 h.
# 특징: 01_data/27_model_input_midB_dtlb (02_scr/01_preprocessing/13_dt_lookback.py)
# 사용: bash 02_scr/runners/05_dt_lookback.sh
cd "$(dirname "$0")/../.." || exit 1   # repository root
PY="${PY:-python}"
mkdir -p 03_result/review_midB
export PYTHONIOENCODING=utf8
T=02_scr/02_training; A=02_scr/03_analysis
R=03_result/review_midB/dtlb
F='01_data/27_model_input_midB_dtlb/features_4ch_horizon_{h}h_midB_dtlb.csv'
C='01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv'
mkdir -p $R/lstm
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $R/dtlb.log; }

log "대기"
log "학습 시작"
for h in 6 12 24; do
  env FEAT_TMPL="$F" COHORT_TMPL="$C" CONDITIONS=dt,x_dt,x_m_dt HORIZONS=$h OUT_DIR=$R/lstm "$PY" $T/01_train_lstm.py >> $R/lstm/run_h$h.log 2>&1 &
done
wait
log "학습 끝: oof $(ls $R/lstm/oof_probs_h*.csv 2>/dev/null | wc -l)/3"
"$PY" $A/06_dt_lookback_compare.py > $R/compare.log 2>&1
log "끝: 비교 $(ls $R/compare_B10000.csv 2>/dev/null | wc -l)/1"
