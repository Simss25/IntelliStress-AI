import io, re, hashlib
import numpy as np
import pandas as pd

MAX_BYTES=25*1024*1024
RESERVED={'subject_id','subject','participant','participant_id','user_id','id','window_id','timestamp','time','start_time','end_time','window_start','window_end','label_name','condition','condition_id','condition_name','class','target','label','stress','stress_level','session','session_id'}
def parse(raw, target='label', group=None, features=None):
    if not raw or len(raw)>MAX_BYTES: raise ValueError('CSV must be nonempty and at most 25 MB.')
    try: df=pd.read_csv(io.BytesIO(raw), dtype=str)
    except Exception as e: raise ValueError(f'Cannot read CSV: {e}') from e
    df.columns=df.columns.str.strip()
    if df.columns.duplicated().any(): raise ValueError('Duplicate column names.')
    if len(df)<10: raise ValueError('At least 10 observations required.')
    if target not in df: raise ValueError(f'Target column {target!r} not found. Select the correct column.')
    if df[target].isna().any() or df[target].str.strip().eq('').any(): raise ValueError('Target labels cannot be missing.')
    if df[target].nunique()<2 or df[target].nunique()>30: raise ValueError('Require 2–30 original target categories.')
    if group is None: group=next((x for x in df if x.lower() in {'subject_id','subject','participant_id','participant','user_id'}),None)
    if group and (group not in df or group==target or df[group].isna().any()): raise ValueError('Invalid or missing participant ID.')
    numeric={}; invalid={}; excluded=[]
    for c in df:
        if c in (target,group) or c.lower() in RESERVED or re.search(r'(^|_)(id|label|timestamp|subject|participant|target)(_|$)',c.lower()): excluded.append(c); continue
        n=pd.to_numeric(df[c],errors='coerce'); bad=int((df[c].notna() & (n.isna() | ~np.isfinite(n))).sum())
        if bad: invalid[c]=bad
        if not bad and n.notna().sum() and n.nunique()>1: numeric[c]=n.astype(float)
    selected=list(numeric) if features is None else features
    if len(selected)!=len(set(selected)) or not selected or any(c not in numeric for c in selected): raise ValueError('Select valid, nonconstant numerical feature columns. Invalid columns: '+str(invalid))
    if len(selected)>100: raise ValueError('Select at most 100 features.')
    for c in selected: df[c]=numeric[c]
    # Keep original labels as strings; never collapse classes.
    df[target]=df[target].astype(str)
    missing={c:int(df[c].isna().sum()) for c in df}; duplicates=int(df.duplicated().sum())
    meta={'rows':len(df),'columns':list(df),'features':selected,'numeric':list(numeric),'invalid':invalid,'excluded':excluded,'target':target,'group':group,'participants':int(df[group].nunique()) if group else None,'classes':{str(k):int(v) for k,v in df[target].value_counts().items()},'missing':missing,'duplicates':duplicates,'fingerprint':hashlib.sha256(raw).hexdigest(),'preview':df.head(10).replace({np.nan:None}).to_dict('records')}
    return df,meta

def analysis(df,m):
    X=df[m['features']].astype(float); y=df[m['target']]; stats={}; hist={}; comparisons={}
    for c in X:
        a=X[c].dropna(); h,b=np.histogram(a,bins=12); stats[c]={k:float(v) if np.isfinite(v) else None for k,v in {'mean':a.mean(),'std':a.std(),'median':a.median(),'min':a.min(),'max':a.max(),'variance':a.var(),'q1':a.quantile(.25),'q3':a.quantile(.75),'skew':a.skew()}.items()}; hist[c]={'labels':[f'{b[i]:.3g}–{b[i+1]:.3g}' for i in range(len(h))],'counts':h.tolist()}; comparisons[c]={str(k):float(v) if np.isfinite(v) else None for k,v in X[c].groupby(y).mean().items()}
    cor=X.corr().replace({np.nan:None}).values.tolist()
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    z=StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(X)); p=PCA(n_components=min(2,z.shape[1])); z=p.fit_transform(z); idx=np.linspace(0,len(z)-1,min(1000,len(z)),dtype=int)
    return {'stats':stats,'histograms':hist,'comparison':comparisons,'correlation':cor,'pca':[{'x':float(z[i,0]),'y':float(z[i,1]) if z.shape[1]>1 else 0,'label':str(y.iloc[i])} for i in idx], 'pca_variance':p.explained_variance_ratio_.tolist()}
