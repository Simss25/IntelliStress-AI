import numpy as np
import pandas as pd

def predict(model,meta,values):
    features=meta['features']; missing=set(features)-set(values); extra=set(values)-set(features)
    if missing or extra: raise ValueError(f'Feature schema mismatch: missing {sorted(missing)}, extra {sorted(extra)}')
    vals={c:float(values[c]) for c in features}
    if not all(np.isfinite(list(vals.values()))): raise ValueError('All inputs must be finite numbers.')
    X=pd.DataFrame([vals]); label=str(model.predict(X)[0]); classes=list(map(str,model.classes_)); i=classes.index(label)
    def scores(z):
        if hasattr(model,'predict_proba'): return np.asarray(model.predict_proba(z)[0]),'uncalibrated model probabilities'
        a=np.asarray(model.decision_function(z)); return (np.array([-a[0],a[0]]) if len(classes)==2 else a[0]),'SVM decision scores (not probabilities)'
    s,kind=scores(X); local={}; flags=[]
    for c in features:
        ref=meta['reference'][c]; alt=X.copy(); alt[c]=ref['median']; local[c]=float(s[i]-scores(alt)[0][i]);
        if vals[c]<ref['min'] or vals[c]>ref['max']: flags.append(c)
    return {'label':label,'scores':dict(zip(classes,s.tolist())),'score_kind':kind,'local':local,'explanation':'One-feature-at-a-time replacement with development median; associations, not SHAP or causal effects.','out_of_range':flags,'model':meta['best'],'version':meta['id'],'source':meta['source']}
