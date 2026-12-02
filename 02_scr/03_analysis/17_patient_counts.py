"""
17_patient_counts: 패혈증 재실 전체(35,156건)와 쇼크 재실(6,425건)의 고유 환자 수
실행 위치: 저장소 루트. 재학습 없음, 입력은 읽기만 한다.  python 02_scr/03_analysis/17_patient_counts.py

16_baseline_table.py의 all_stay_counts()를 그대로 실행한다(코드를 읽어 와 실행, 16_baseline_table은 고치지 않음).
바꾸는 것은 한 가지: 함수가 계산한 재실 집합(SOFA 수정 뒤 패혈증 재실, 쇼크 재실)을 밖으로 꺼낸다.
그 재실을 01_data/01_processed_files/icustays.csv의 subject_id에 연결해 고유 환자 수를 센다.
16_baseline_table이 저장한 cohort_counts.csv의 재실 수(35,156 / 6,425)와 같은지 대조한다.

출력: 03_result/review_midB/baseline_table/cohort_patient_counts.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding='utf8')
src = Path('02_scr/03_analysis/16_baseline_table.py').read_text(encoding='utf-8')
END = 'cnt = all_stay_counts()'
assert src.count(END) == 1
src = src.split(END)[0]
HOOK = "    sh = set(shock.stay_id)\n"
assert src.count(HOOK) == 1
src = src.replace(HOOK, HOOK + "    globals()['C12_ALL'] = c12_all; globals()['SH'] = sh; globals()['SEP_OLD'] = sep\n")
g = {'__name__': '17_patient_counts'}
exec(compile(src, '16_baseline_table.py(앞부분)', 'exec'), g)
cnt = g['all_stay_counts']()
c12_all, sh, sep_old = g['C12_ALL'], g['SH'], g['SEP_OLD']

OUT = Path('03_result/review_midB/baseline_table')
ref = pd.read_csv(OUT / 'cohort_counts.csv', encoding='utf-8-sig').set_index('step').n
assert len(c12_all) == ref['SOFA 수정 뒤 패혈증 재실'] == 35156
assert len(sh & c12_all) == ref['SOFA 수정 뒤 쇼크 재실'] == 6425

head = pd.read_csv('01_data/01_processed_files/icustays.csv', sep='|', nrows=0).columns.tolist()
print('icustays 열:', head)
icu = pd.read_csv('01_data/01_processed_files/icustays.csv', sep='|', usecols=['subject_id', 'stay_id'])
assert icu.stay_id.is_unique
sid = icu.set_index('stay_id').subject_id


def n_pat(stays):
    s = sid.reindex(list(stays))
    assert s.notna().all(), 'subject_id가 없는 재실이 있음'
    return int(s.nunique())


rows = [dict(group='ICU 재실 전체', n_stays=len(icu), n_patients=int(icu.subject_id.nunique())),
        dict(group='투고본 패혈증 재실 (SOFA ≥ 2)', n_stays=len(sep_old), n_patients=n_pat(sep_old)),
        dict(group='SOFA 수정 뒤 패혈증 재실', n_stays=len(c12_all), n_patients=n_pat(c12_all)),
        dict(group='SOFA 수정 뒤 쇼크 재실', n_stays=len(sh & c12_all), n_patients=n_pat(sh & c12_all))]
res = pd.DataFrame(rows)
res.to_csv(OUT / 'cohort_patient_counts.csv', index=False, encoding='utf-8-sig')
print(res.to_string(index=False))
