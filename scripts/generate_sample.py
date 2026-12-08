from pathlib import Path
import numpy as np, pandas as pd
rng=np.random.default_rng(42); rows=[]
for s in range(15):
    bias=rng.normal(0,1)
    for label,shift in [('baseline',0),('stress',1),('amusement',.45)]:
        for _ in range(25):
            rows.append([f'DEMO{s+1:02}',max(.01,1.3+bias*.15+shift*1.3+rng.normal(0,.45)),abs(.18+shift*.3+rng.normal(0,.12)),rng.normal(0,3)+shift,33+bias*.35-shift*.4+rng.normal(0,.35),abs(1+shift*.1+rng.normal(0,.1)),70+5*bias+shift*15+rng.normal(0,7),label])
path=Path(__file__).resolve().parents[1]/'data'/'SYNTHETIC_DEMO.csv'; pd.DataFrame(rows,columns=['subject_id','eda_mean','eda_std','bvp_mean','temp_mean','acc_mean','hr_mean','label']).to_csv(path,index=False); print(path)
