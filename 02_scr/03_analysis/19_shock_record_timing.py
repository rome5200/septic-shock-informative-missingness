"""
19_shock_record_timing: 중간안 B 양성에서 쇼크 판정에 실제로 쓰인 MAP < 65·젖산 > 2 기록이 예측 시점(p) 이전·입력 창 안에 있는지
실행 위치: 저장소 루트. 재학습 없음, 입력은 읽기만 한다.  python 02_scr/03_analysis/19_shock_record_timing.py
판정 규칙은 01_preprocessing/04_shock_onset.py 그대로: τinf 이후 시작한 승압제 행 [st, en]마다 MAP < 65 ∈ [st − 6 h, en], 젖산 > 2 ∈ [st ± 24 h]가
모두 있으면 쇼크, 쇼크 시각 = max(st, 그 MAP의 최솟값). 각 양성 재실의 첫 충족 행을 다시 찾아 쇼크 시각을 재현(코호트 shock_time과 대조)하고,
그 행의 판정용 MAP·젖산 기록이 p 이전인지, 입력 창 [p − 12 h, p)(06_features.py와 같은 반열린 구간) 안인지 센다.
"""
import sys
import pandas as pd
sys.stdout.reconfigure(encoding='utf8')
H = 3600
pos = {h: pd.read_csv(f'01_data/23_model_input_midB/cohort_horizon_{h}h_midB.csv').query('label == 1') for h in [6, 12, 24]}
stays = set().union(*[set(d.stay_id) for d in pos.values()])
onset = pd.read_csv('01_data/02_sepsis_shock/onset.csv', sep='|').set_index('stay_id').onset_time
vaso = pd.read_csv('01_data/01_processed_files/vaso.csv', sep='|')
vaso = vaso[vaso.stay_id.isin(stays)].sort_values(['stay_id', 'starttime'])
vaso = vaso[vaso.starttime >= vaso.stay_id.map(onset)]
mp = []
for ch in pd.read_csv('01_data/01_processed_files/chartevents.csv', sep='|', usecols=['stay_id', 'charttime', 'itemid', 'valuenum'], chunksize=5_000_000):
    ch = ch[ch.itemid.isin([220052, 220181, 225312]) & ch.stay_id.isin(stays) & (ch.valuenum >= 20) & (ch.valuenum < 65)]
    mp.append(ch[['stay_id', 'charttime']])
mp = pd.concat(mp)
la = []
for f, tc in [('labs_ce.csv', 'charttime'), ('labs_le.csv', 'timestp')]:
    for ch in pd.read_csv(f'01_data/01_processed_files/{f}', sep='|', usecols=['stay_id', tc, 'itemid', 'valuenum'], chunksize=5_000_000):
        ch = ch[ch.itemid.isin([50813, 52442]) & ch.stay_id.isin(stays) & (ch.valuenum > 2) & (ch.valuenum <= 30)].rename(columns={tc: 'charttime'})
        la.append(ch[['stay_id', 'charttime']])
la = pd.concat(la)
mg, lg = {k: g.charttime.values for k, g in mp.groupby('stay_id')}, {k: g.charttime.values for k, g in la.groupby('stay_id')}
judge = {}
for sid, ep in vaso.groupby('stay_id'):
    m, l = mg.get(sid), lg.get(sid)
    if m is None or l is None:
        continue
    for _, r in ep.iterrows():
        mh = m[(m >= r.starttime - 6 * H) & (m <= r.endtime)]
        if len(mh) == 0:
            continue
        lh = l[(l >= r.starttime - 24 * H) & (l <= r.starttime + 24 * H)]
        if len(lh) == 0:
            continue
        judge[sid] = (max(r.starttime, mh.min()), mh, lh); break
for h, d in pos.items():
    n = len(d); rep = mapb = mapw = lacb = lacw = 0
    for sid, p, st in zip(d.stay_id, d.prediction_time, d.shock_time):
        t, mh, lh = judge[sid]
        rep += abs(t - st) < 1
        mapb += (mh <= p).any(); mapw += (mh < p).any()
        lacb += (lh < p).any(); lacw += ((lh >= p - 12 * H) & (lh < p)).any()
    print(f'{h} h 양성 {n}: 쇼크 시각 재현 {rep}/{n} | 판정용 MAP<65가 p 이전 {mapb} (p와 같은 시각 제외 {mapw}) | 판정용 젖산>2가 p 이전 {lacb} ({100*lacb/n:.1f}%; 입력 창 안 {lacw}, {100*lacw/n:.1f}%)')
