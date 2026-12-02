#!/bin/bash
# 중간안 B 음성 추출 반복. 구성:
# 시드 101~110, LSTM(01_train_lstm)·XGBoost(03_train_xgboost), 조건 x와 x_m_dt, 시계 6·12·24 h 모두.
# 사용: bash 02_scr/runners/02_negative_redraws.sh
cd "$(dirname "$0")/../.." || exit 1   # repository root
PY="${PY:-python}"
mkdir -p 03_result/review_midB
export PYTHONIOENCODING=utf8
T=02_scr/02_training; A=02_scr/03_analysis
R=03_result/review_midB/rep; D=01_data/24_model_input_midB_rep
mkdir -p $R
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $R/rep.log; }

log "시작"
"$PY" 02_scr/01_preprocessing/10_negative_redraws.py > $R/build_33.log 2>&1 || { log "10_negative_redraws 실패"; exit 1; }
log "코호트·특징 생성 끝: $(ls $D/s*/features_4ch_horizon_*h_midB.csv 2>/dev/null | wc -l)/30"

for s in 101 102 103 104 105 106 107 108 109 110; do
  F="$D/s$s/features_4ch_horizon_{h}h_midB.csv"; C="$D/s$s/cohort_horizon_{h}h_midB.csv"
  mkdir -p $R/s$s/lstm $R/s$s/xgb
  for h in 6 12 24; do
    env FEAT_TMPL="$F" COHORT_TMPL="$C" CONDITIONS=x,x_m_dt HORIZONS=$h OUT_DIR=$R/s$s/lstm "$PY" $T/01_train_lstm.py >> $R/s$s/lstm/run_h$h.log 2>&1 &
  done
  env FEAT_TMPL="$F" COHORT_TMPL="$C" CONDITIONS=x,x_m_dt HORIZONS=6,12,24 OUT_DIR=$R/s$s/xgb "$PY" $T/03_train_xgboost.py >> $R/s$s/xgb/run.log 2>&1 &
  wait
  log "시드 $s 끝: oof $(ls $R/s$s/*/oof_probs_h*.csv 2>/dev/null | wc -l)/6"
done
"$PY" $A/03_redraw_summary.py > $R/rep_summary.log 2>&1
log "끝: oof $(ls $R/s*/*/oof_probs_h*.csv 2>/dev/null | wc -l)/60, 집계 $(ls $R/rep_summary.csv 2>/dev/null | wc -l)/1"
