#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from ml_utils import ensure_dirs,load_all_targets,TABLE_OUT,FIG_OUT

def main():
    ensure_dirs()
    for target,df in load_all_targets().items():
        y=df['target_adsorption_energy_eV'].astype(float); plt.figure(figsize=(6,4)); plt.hist(y,bins=18); plt.xlabel('Adsorption energy / eV'); plt.ylabel('Count'); plt.title(target); plt.tight_layout(); plt.savefig(FIG_OUT/f'distribution_{target}.png',dpi=300); plt.close()
    res_path=TABLE_OUT/'descriptor_baseline_results.csv'
    if res_path.exists():
        res=pd.read_csv(res_path); cv='KFold5' if 'KFold5' in set(res['cv']) else res['cv'].iloc[0]
        for target,g in res[res['cv']==cv].groupby('target'):
            g=g.sort_values('MAE'); plt.figure(figsize=(7,4)); plt.bar(g['model'],g['MAE']); plt.ylabel('MAE / eV'); plt.title(f'{target}: {cv}'); plt.xticks(rotation=30,ha='right'); plt.tight_layout(); plt.savefig(FIG_OUT/f'benchmark_MAE_{target}_{cv}.png',dpi=300); plt.close()
    pred_path=TABLE_OUT/'descriptor_baseline_cv_predictions.csv'
    if pred_path.exists():
        pred=pd.read_csv(pred_path); rows=[]
        for (target,model,cv),g in pred.groupby(['target','model','cv']): rows.append({'target':target,'model':model,'cv':cv,'MAE':float(np.mean(np.abs(g.y_true-g.y_pred)))})
        score=pd.DataFrame(rows)
        for target in score.target.unique():
            ss=score[(score.target==target)&(score.cv=='KFold5')]
            if ss.empty: ss=score[score.target==target]
            best=ss.sort_values('MAE').iloc[0]; g=pred[(pred.target==target)&(pred.model==best.model)&(pred.cv==best.cv)]
            plt.figure(figsize=(4.5,4.5)); plt.scatter(g.y_true,g.y_pred,s=25); lo=min(g.y_true.min(),g.y_pred.min()); hi=max(g.y_true.max(),g.y_pred.max()); plt.plot([lo,hi],[lo,hi],linestyle='--'); plt.xlabel('DFT / eV'); plt.ylabel('Predicted / eV'); plt.title(f'{target}: {best.model}'); plt.tight_layout(); plt.savefig(FIG_OUT/f'parity_{target}_{best.model}_{best.cv}.png',dpi=300); plt.close()
    print('Figures saved to',FIG_OUT)
if __name__=='__main__': main()
