#!/bin/bash
# 중간안 B 입실 후 경과 시간 맞춤 코호트 학습 (보조 분석). LSTM만, 조건 x와 x_m_dt, 시계 6·12·24 h.
# 코호트: 01_data/26_model_input_midB_tm (02_scr/01_preprocessing/12_admit_matched_cohort.py)
# 음성 추출 반복(02_negative_redraws.sh)이 끝난 뒤 시작한다. 매시간 설계(04_hourly.sh)는 이 학습이 끝난 뒤 시작한다.
# 사용: bash 02_scr/runners/03_admit_matched.sh
cd "$(dirname "$0")/../.." || exit 1   # repository root
PY="${PY:-python}"
mkdir -p 03_result/review_midB
export PYTHONIOENCODING=utf8
T=02_scr/02_training; A=02_scr/03_analysis
R=03_result/review_midB/tm
F='01_data/26_model_input_midB_tm/features_4ch_horizon_{h}h_midB_tm.csv'
C='01_data/26_model_input_midB_tm/cohort_horizon_{h}h_midB_tm.csv'
mkdir -p $R/lstm
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $R/tm.log; }

log "대기"
log "학습 시작"
for h in 6 12 24; do
  env FEAT_TMPL="$F" COHORT_TMPL="$C" CONDITIONS=x,x_m_dt HORIZONS=$h OUT_DIR=$R/lstm "$PY" $T/01_train_lstm.py >> $R/lstm/run_h$h.log 2>&1 &
done
wait
log "학습 끝: oof $(ls $R/lstm/oof_probs_h*.csv 2>/dev/null | wc -l)/3"
"$PY" $A/02_bootstrap_multimodel.py $R/bootstrap_B10000 "$F" "$C" 6,12,24 lstm=$R/lstm > $R/bootstrap.log 2>&1
log "끝: 02_bootstrap_multimodel $(ls $R/bootstrap_B10000/summary.csv 2>/dev/null | wc -l)/1"
