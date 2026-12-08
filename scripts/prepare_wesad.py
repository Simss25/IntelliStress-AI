"""Convert official WESAD synchronized subject files into non-overlapping pure-label windows.
Only load pickle files downloaded from the trusted original dataset provider."""
import argparse,pickle
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import butter,sosfiltfilt,find_peaks
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'data'/'WESAD_features.csv');p.add_argument('--window',type=int,default=60);p.add_argument('--trust-official-pickles',action='store_true');a=p.parse_args()
if not a.trust_official_pickles: p.error('Review source and terms first; pass --trust-official-pickles only for official files.')
if a.window<30: p.error('Window must be at least 30 seconds.')
rows=[]
for f in sorted(a.root.rglob('S*.pkl')):
    if f.stem!=f.parent.name:continue
    with f.open('rb') as h:d=pickle.load(h,encoding='latin1')
    w=d['signal']['wrist']; labels=np.asarray(d['label']).ravel(); rates={'EDA':4,'BVP':64,'TEMP':4,'ACC':32}; duration=min(len(labels)//700,*[len(w[k])//v for k,v in rates.items()]);count=0
    for start in range(0,duration-a.window+1,a.window):
        end=start+a.window; lab=labels[start*700:end*700]; code=int(lab[0]);
        if code not in (1,2,3) or not np.all(lab==code):continue
        s={k:np.asarray(w[k][start*v:end*v],dtype=float) for k,v in rates.items()}; eda=s['EDA'].ravel(); bvp=s['BVP'].ravel(); temp=s['TEMP'].ravel(); acc=np.linalg.norm(s['ACC'],axis=1); hr=np.nan
        if np.isfinite(bvp).all() and np.std(bvp)>0:
            filtered=sosfiltfilt(butter(3,[.7,3.5],btype='bandpass',fs=64,output='sos'),bvp); peaks,_=find_peaks(filtered,distance=19,prominence=max(np.std(filtered)*.5,1e-9)); ibi=np.diff(peaks)/64; valid=ibi[(ibi>=.3)&(ibi<=1.5)];
            if len(valid)>=10:hr=60/np.median(valid)
        rows.append({'subject_id':f.stem,'window_start':start,'eda_mean':np.mean(eda),'eda_std':np.std(eda),'bvp_mean':np.mean(bvp),'bvp_std':np.std(bvp),'temp_mean':np.mean(temp),'acc_mean':np.mean(acc),'acc_std':np.std(acc),'hr_mean':hr,'label':{1:'baseline',2:'stress',3:'amusement'}[code]});count+=1
    print(f.stem,count,'windows')
if not rows:raise SystemExit('No official synchronized subject files or valid windows found.')
a.output.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.output,index=False);print('Saved',len(rows),'windows to',a.output)
