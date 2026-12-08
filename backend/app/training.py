import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectPercentile, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix, make_scorer
from sklearn.inspection import permutation_importance

def train(df,m,seed=42,folds=3,test_size=.2,tune=False,percentile=100,progress=lambda x:None):
    # Drop exact duplicate observations, report count; do not mix subjects.
    df=df.drop_duplicates().reset_index(drop=True); X=df[m['features']].astype(float); y=df[m['target']].astype(str); labels=sorted(y.unique()); g=df[m['group']].astype(str) if m['group'] else None
    idx=np.arange(len(y)); all_labels=set(labels)
    def covered(ids): return set(y.iloc[ids])==all_labels
    if g is not None:
        if g.nunique()<folds+1: raise ValueError('Insufficient participants for requested group-aware folds and independent test.')
        chosen=None
        for a,b in GroupShuffleSplit(n_splits=60,test_size=test_size,random_state=seed).split(X,y,g):
            if not covered(a) or not covered(b) or g.iloc[a].nunique()<folds: continue
            cv= list(StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed).split(X.iloc[a],y.iloc[a],g.iloc[a]))
            if all(covered(a[t]) and covered(a[v]) and not set(g.iloc[a[t]])&set(g.iloc[a[v]]) for t,v in cv): chosen=(a,b,cv);break
        if chosen is None: raise ValueError('Cannot find participant-disjoint splits with all classes; reduce folds or use more participants.')
        a,b,cv=chosen; assert not set(g.iloc[a])&set(g.iloc[b]); method='Participant-disjoint holdout + stratified group cross-validation'; groups={'development':sorted(g.iloc[a].unique()),'test':sorted(g.iloc[b].unique())}
    else:
        a,b=train_test_split(idx,test_size=test_size,random_state=seed,stratify=y)
        if y.iloc[a].value_counts().min()<folds or not covered(b): raise ValueError('Insufficient class coverage for stratified evaluation.')
        cv=list(StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed).split(X.iloc[a],y.iloc[a])); method='Stratified row evaluation; participant independence unknown';groups=None
    def scorer(estimator, x, truth): return f1_score(truth,estimator.predict(x),average='macro',labels=labels,zero_division=0)
    candidates=[('Random Forest',RandomForestClassifier(n_estimators=100,random_state=seed,class_weight='balanced',n_jobs=1),{'model__max_depth':[None,8]}),('Logistic Regression',LogisticRegression(max_iter=2000,class_weight='balanced',random_state=seed),{'model__C':[.1,1,10]}),('SVM',SVC(class_weight='balanced',probability=False,decision_function_shape='ovr',random_state=seed),{'model__C':[.5,1,5]})]
    results=[]; fitted={}
    for name,est,grid in candidates:
        progress('Evaluating '+name); t=time.perf_counter(); pipe=Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('variance',VarianceThreshold()),('scale',StandardScaler()),('select',SelectPercentile(f_classif,percentile=percentile)),('model',est)])
        gs=GridSearchCV(pipe,grid if tune else {},scoring=scorer,cv=cv,n_jobs=1,error_score='raise',refit=True); gs.fit(X.iloc[a],y.iloc[a]); fitted[name]=gs.best_estimator_; results.append({'name':name,'macro_f1':float(gs.best_score_),'cv_std':float(gs.cv_results_['std_test_score'][gs.best_index_]),'fold_scores':[float(gs.cv_results_[f'split{i}_test_score'][gs.best_index_]) for i in range(folds)],'params':gs.best_params_,'seconds':round(time.perf_counter()-t,3)})
    best=max(results,key=lambda z:z['macro_f1']); model=fitted[best['name']]; progress('Independent test evaluation'); start=time.perf_counter(); pred=model.predict(X.iloc[b]); seconds=time.perf_counter()-start
    importance=permutation_importance(model,X.iloc[b],y.iloc[b],scoring=scorer,n_repeats=4,random_state=seed,n_jobs=1)
    metrics={'accuracy':float(accuracy_score(y.iloc[b],pred)),'balanced_accuracy':float(balanced_accuracy_score(y.iloc[b],pred)),'macro_f1':float(f1_score(y.iloc[b],pred,average='macro',zero_division=0)),'weighted_f1':float(f1_score(y.iloc[b],pred,average='weighted',zero_division=0)),'training_accuracy':float(model.score(X.iloc[a],y.iloc[a])),'report':classification_report(y.iloc[b],pred,labels=labels,output_dict=True,zero_division=0),'confusion':confusion_matrix(y.iloc[b],pred,labels=labels).tolist(),'prediction_seconds':seconds}
    reference={c:{'median':float(X.iloc[a][c].median()) if X.iloc[a][c].notna().any() else 0.,'mean':float(X.iloc[a][c].mean()) if X.iloc[a][c].notna().any() else 0.,'std':float(X.iloc[a][c].std(ddof=0)) if X.iloc[a][c].notna().any() else 0.,'min':float(X.iloc[a][c].min()) if X.iloc[a][c].notna().any() else 0.,'max':float(X.iloc[a][c].max()) if X.iloc[a][c].notna().any() else 0.} for c in X}
    return model,{'best':best['name'],'models':results,'metrics':metrics,'labels':labels,'features':m['features'],'method':method,'groups':groups,'development_rows':len(a),'test_rows':len(b),'duplicates_removed':m['rows']-len(df),'importance':dict(zip(X.columns,importance.importances_mean.tolist())),'reference':reference,'seed':seed,'folds':folds,'test_size':test_size,'tune':tune,'percentile':percentile,'fingerprint':m['fingerprint'],'source':m['source'],'dataset':m['filename']}
