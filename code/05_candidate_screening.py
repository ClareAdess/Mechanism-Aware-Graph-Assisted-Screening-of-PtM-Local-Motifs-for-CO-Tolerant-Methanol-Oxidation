#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import pandas as pd, matplotlib.pyplot as plt
from ml_utils import ensure_dirs,load_multitask_table,TABLE_OUT,FIG_OUT

def pr(s,higher=True):
    r=s.astype(float).rank(pct=True); return r if higher else 1-r
def main():
    ensure_dirs(); df=load_multitask_table()
    sub=df[(df.CO_at_Pt_available=='yes')&(df.OH_at_M_available=='yes')].copy(); sub.deltaE_CO_at_Pt_eV=sub.deltaE_CO_at_Pt_eV.astype(float); sub.deltaE_OH_at_M_eV=sub.deltaE_OH_at_M_eV.astype(float); sub['CO_weakening_score']=pr(sub.deltaE_CO_at_Pt_eV,True); sub['OH_M_activation_score']=pr(sub.deltaE_OH_at_M_eV,False); sub['balanced_CO_OH_M_score']=0.5*sub.CO_weakening_score+0.5*sub.OH_M_activation_score; sub.sort_values('balanced_CO_OH_M_score',ascending=False).head(30).to_csv(TABLE_OUT/'first_pass_CO_OH_M_screening_candidates.csv',index=False)
    sub2=df[(df.CO_at_Pt_available=='yes')&(df.OH_at_Pt_available=='yes')].copy(); sub2.deltaE_CO_at_Pt_eV=sub2.deltaE_CO_at_Pt_eV.astype(float); sub2.deltaE_OH_at_Pt_eV=sub2.deltaE_OH_at_Pt_eV.astype(float); sub2['CO_weakening_score']=pr(sub2.deltaE_CO_at_Pt_eV,True); sub2['OH_Pt_activation_score']=pr(sub2.deltaE_OH_at_Pt_eV,False); sub2['balanced_CO_OH_Pt_score']=0.5*sub2.CO_weakening_score+0.5*sub2.OH_Pt_activation_score; sub2.sort_values('balanced_CO_OH_Pt_score',ascending=False).head(30).to_csv(TABLE_OUT/'first_pass_CO_OH_Pt_screening_candidates.csv',index=False)
    plt.figure(figsize=(6,5)); plt.scatter(sub.deltaE_CO_at_Pt_eV,sub.deltaE_OH_at_M_eV,s=30); plt.xlabel('ΔE_CO@Pt / eV'); plt.ylabel('ΔE_OH@M / eV'); plt.title('First-pass screening map'); plt.tight_layout(); plt.savefig(FIG_OUT/'screening_map_CO_vs_OH_M.png',dpi=300); plt.close(); print('Candidate screening finished.')
if __name__=='__main__': main()
