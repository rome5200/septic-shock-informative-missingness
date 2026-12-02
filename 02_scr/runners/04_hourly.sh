#!/bin/bash
# 중간안 B 정의의 매시간 예측 설계 (보조 분석). LSTM만, 조건 x와 x_m_dt, 시계 6·12·24 h.
# 순서: 11_hourly_cohort(코호트·텐서) → 음성 추출 반복(02_negative_redraws.sh)이 끝날 때까지 대기 → userange(범위 제한판, 주 표본) → use(체류 전체, 비교용)
# 사용: bash 02_scr/runners/04_hourly.sh
cd "$(dirname "$0")/../.." || exit 1   # repository root
PY="${PY:-python}"
mkdir -p 03_result/review_midB
export PYTHONIOENCODING=utf8
T=02_scr/02_training; A=02_scr/03_analysis
R=03_result/review_midB/hourly; D=01_data/25_hourly_midB
mkdir -p $R
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $R/hourly.log; }

log "시작"
if [ ! -f $D/variables.txt ]; then
  "$PY" 02_scr/01_preprocessing/11_hourly_cohort.py > $R/build_34.log 2>&1 || { log "11_hourly_cohort 실패"; exit 1; }
fi
log "코호트·텐서 생성 끝"
log "음성 추출 반복과 경과 시간 맞춤 학습 끝남, 학습 시작"

# 1) 범위 제한판
mkdir -p $R/userange
for hs in "6 12" "24"; do   # 프로세스 하나가 메모리 6~7 GB를 써서 두 개까지만 함께 실행
  for h in $hs; do
    env DATA_DIR=$D USE_COL=userange ARCHS=lstm CONDITIONS=x,x_m_dt HORIZONS=$h OUT_DIR=$R/userange "$PY" $T/04_train_hourly.py >> $R/userange/run_h$h.log 2>&1 &
  done
  wait
done
log "userange 학습 끝: oof $(ls $R/userange/oof_h*.csv 2>/dev/null | wc -l)/3"
"$PY" $A/04_bootstrap_hourly.py $R/userange 6,12,24 --B 2000 > $R/userange/cluster_boot.log 2>&1 &

# 2) 체류 전체판: 표본이 커서(시계마다 약 200만 시각) 시계를 하나씩 실행
mkdir -p $R/use
env DATA_DIR=$D USE_COL=use ARCHS=lstm CONDITIONS=x,x_m_dt HORIZONS=6,12,24 OUT_DIR=$R/use "$PY" $T/04_train_hourly.py >> $R/use/run.log 2>&1
log "use 학습 끝: oof $(ls $R/use/oof_h*.csv 2>/dev/null | wc -l)/3"
wait
"$PY" $A/04_bootstrap_hourly.py $R/use 6,12,24 --B 2000 > $R/use/cluster_boot.log 2>&1
log "끝: 부트스트랩 userange $(ls $R/userange/cluster_bootstrap_B2000/summary.csv 2>/dev/null | wc -l)/1, use $(ls $R/use/cluster_bootstrap_B2000/summary.csv 2>/dev/null | wc -l)/1"
