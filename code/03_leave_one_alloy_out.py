#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error,r2_score
from ml_utils import ensure_dirs,load_all_targets,make_xy,TABLE_OUT,rmse

def prep(num,cat):
    tr=[]
    if num: tr.append(('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),num))
    if cat: tr.append(('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat))
    return ColumnTransformer(tr)
def mdict(q=False): return {'Ridge':Ridge(alpha=1.0),'RandomForest':RandomForestRegressor(n_estimators=100 if q else 300,random_state=2026,min_samples_leaf=2),'SVR_RBF':SVR(kernel='rbf',C=10,gamma='scale',epsilon=0.03)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--quick',action='store_true'); args=ap.parse_args(); ensure_dirs(); rows=[]; preds=[]
    for target,df in load_all_targets().items():
        X,y,num,cat,groups,_=make_xy(df)
        for mname,model in mdict(args.quick).items():
            for alloy in sorted(pd.Series(groups).unique()):
                te=groups==alloy; tr=~te
                if tr.sum()<5 or te.sum()<1: continue
                pipe=Pipeline([('prep',prep(num,cat)),('model',model)]); pipe.fit(X.loc[tr],y[tr]); p=pipe.predict(X.loc[te]); yt=y[te]
                rows.append({'target':target,'model':mname,'left_out_alloy':alloy,'n_train':int(tr.sum()),'n_test':int(te.sum()),'MAE':mean_absolute_error(yt,p),'RMSE':rmse(yt,p),'R2':r2_score(yt,p) if len(yt)>1 else np.nan})
                tmp=df.loc[te,['ml_sample_id','structure_id','alloy','M_element','motif','adsorption_type']].copy(); tmp['target']=target; tmp['model']=mname; tmp['cv']='LeaveOneAlloyOut'; tmp['left_out_alloy']=alloy; tmp['y_true']=yt; tmp['y_pred']=p; tmp['residual']=tmp['y_pred']-tmp['y_true']; preds.append(tmp)
    res=pd.DataFrame(rows); res.to_csv(TABLE_OUT/'leave_one_alloy_out_results.csv',index=False); pd.concat(preds,ignore_index=True).to_csv(TABLE_OUT/'leave_one_alloy_out_predictions.csv',index=False)
    print('Leave-one-alloy-out finished.'); print(res.head(30).to_string(index=False))
if __name__=='__main__': main()
