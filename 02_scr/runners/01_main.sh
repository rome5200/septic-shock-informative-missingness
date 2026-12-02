#!/bin/bash
# 2026-11-16 중간안 B 주 학습 (GPU). 코호트: 01_data/23_model_input_midB (02_scr/01_preprocessing/09_final_cohort.py)
# 사용: bash 02_scr/runners/01_main.sh
cd "$(dirname "$0")/../.." || exit 1   # repository root
PY="${PY:-python}"
mkdir -p 03_result/review_midB
export PYTHONIOENCODING=utf8
T=02_scr/02_training; A=02_scr/03_analysis
O=03_result/review_midB
F='01_data/23_model_input_midB/features_4ch_horizon_{h}h_midB.csv'
C='01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv'
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $O/training.log; }

run3() {   # run3 <학습 스크립트> <출력 폴더> <조건> : 시계 3개를 함께 실행
  local s=$1 o=$2 cond=$3; mkdir -p $o
  for h in 6 12 24; do
    env FEAT_TMPL="$F" COHORT_TMPL="$C" CONDITIONS=$cond HORIZONS=$h OUT_DIR=$o "$PY" $T/$s >> $o/run_h$h.log 2>&1 &
  done
  wait
}

log "시작"
run3 03_train_xgboost.py $O/midB_xgb_seedavg x,x_m_dt;            log "XGBoost 끝"
run3 01_train_lstm.py $O/midB_lstm_stable x,m,dt,x_m,x_dt,x_m_dt; log "LSTM 끝"
run3 02_train_grud.py $O/midB_grud_stable x,x_m_dt;            log "GRU-D 끝"
"$PY" $A/02_bootstrap_multimodel.py $O/multimodel_bootstrap_B10000 "$F" "$C" 6,12,24 \
    lstm=$O/midB_lstm_stable xgboost=$O/midB_xgb_seedavg grud=$O/midB_grud_stable > $O/multimodel_bootstrap.log 2>&1
log "끝: oof $(ls $O/midB_*/oof_probs_h*.csv 2>/dev/null | wc -l)/9, 02_bootstrap_multimodel $(ls $O/multimodel_bootstrap_B10000/summary.csv 2>/dev/null | wc -l)/1"
