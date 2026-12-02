#!/bin/bash
# 중간안 B 패턴 단위만 누적 제거:
# 값 단위 21개는 모두 두고 패턴 단위(m_t + Δt) 21개만 제거. shap_pattern(08_shap 순위에서 패턴만) 1개 + random_pattern 5개(시드 101~105),
# 단계 1~10. shap_pattern만 단계 21(패턴 전부 제거 = x 조건 입력)을 더 돌려 주 분석의 x 결과가 재현되는지 확인한다.
# 3개씩 두 번에 나눠 실행. 입력 단위 제거(09_ablation.sh)가 끝난 뒤 시작.
# 사용: bash 02_scr/runners/10_ablation_pattern.sh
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
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $AB/ablation_pattern.log; }

log "대기"
log "시작"
for batch in "shap_pattern random_pattern:101 random_pattern:102" "random_pattern:103 random_pattern:104 random_pattern:105"; do
  for o in $batch; do
    d=$AB/${o/:/_}; mkdir -p $d
    if [ "$o" = shap_pattern ]; then sl=1,2,3,4,5,6,7,8,9,10,21; else sl=1,2,3,4,5,6,7,8,9,10; fi
    env ORDER=$o STEP_LIST=$sl OUT_DIR=$d "$PY" $A/12_ablation.py >> $d/run.log 2>&1 &
  done
  wait
  log "묶음 끝 ($batch): steps $(ls $AB/*pattern*/steps.csv 2>/dev/null | wc -l)/6"
done
env SET=pattern "$PY" $A/13_ablation_summary.py > $AB/summary_pattern.log 2>&1
log "끝: 집계 $(ls $AB/summary_pattern/contrasts.csv 2>/dev/null | wc -l)/1"
