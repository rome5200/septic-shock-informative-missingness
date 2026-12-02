#!/bin/bash
# 중간안 B 입력 단위 누적 제거:
# 6시간 LSTM x+m+Δt, 평균 |SHAP| 순서(08_shap의 unit_importance.csv) 1개 + 무작위 순서 5개(시드 101~105), 상위 10단계, 단계마다 재학습.
# 메모리 때문에 6개를 3개씩 두 번에 나눠 실행. Δt 소급 학습(05_dt_lookback.sh)이 끝난 뒤 시작.
# 사용: bash 02_scr/runners/09_ablation.sh
cd "$(dirname "$0")/../.." || exit 1   # repository root
PY="${PY:-python}"
mkdir -p 03_result/review_midB
export PYTHONIOENCODING=utf8
A=02_scr/03_analysis
R=03_result/review_midB; AB=$R/ablation_lstm_h6
export FEAT_TMPL='01_data/23_model_input_midB/features_4ch_horizon_{h}h_midB.csv'
export COHORT_TMPL='01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv'
export SHAP_DIR=$R/shap_lstm_h6
mkdir -p $AB
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $AB/ablation.log; }

log "대기"
log "시작"
for batch in "shap random:101 random:102" "random:103 random:104 random:105"; do
  for o in $batch; do
    d=$AB/${o/:/_}; mkdir -p $d
    env ORDER=$o OUT_DIR=$d "$PY" $A/12_ablation.py >> $d/run.log 2>&1 &
  done
  wait
  log "묶음 끝 ($batch): steps $(ls $AB/*/steps.csv 2>/dev/null | wc -l)/6"
done
"$PY" $A/13_ablation_summary.py > $AB/summary.log 2>&1
log "끝: 집계 $(ls $AB/summary/contrasts.csv 2>/dev/null | wc -l)/1"
