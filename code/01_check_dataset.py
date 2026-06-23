#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from ml_utils import ensure_dirs,TABLE_OUT,DATA_ROOT,load_all_targets,load_multitask_table,check_structure_paths,save_json

def main():
    ensure_dirs(); report=['# Dataset Check Report\n',f'Data root: `{DATA_ROOT}`\n']; summary={}
    for target,df in load_all_targets().items():
        miss=check_structure_paths(df); y=df['target_adsorption_energy_eV'].astype(float)
        summary[target]={'rows':int(len(df)),'missing_structure_paths':int(len(miss)),'target_min':float(y.min()),'target_median':float(y.median()),'target_mean':float(y.mean()),'target_max':float(y.max()),'n_alloys':int(df['M_element'].nunique())}
        report += [f'## {target}\n',f'- rows: {len(df)}',f'- missing structure paths: {len(miss)}',f'- target range: {y.min():.4f} to {y.max():.4f} eV',f'- target mean/median: {y.mean():.4f} / {y.median():.4f} eV','']
    wide=load_multitask_table(); summary['wide_table']={'rows':int(len(wide)),'CO_available':int((wide['CO_at_Pt_available']=='yes').sum()),'OH_Pt_available':int((wide['OH_at_Pt_available']=='yes').sum()),'OH_M_available':int((wide['OH_at_M_available']=='yes').sum()),'all_three_available':int((wide['has_all_three_targets']=='yes').sum())}
    report += ['## Wide multitask table\n',f'- rows: {len(wide)}',f'- all three available: {summary["wide_table"]["all_three_available"]}','']
    (TABLE_OUT/'dataset_check_report.md').write_text('\n'.join(report),encoding='utf-8'); save_json(summary,TABLE_OUT/'dataset_check_summary.json')
    print('Dataset check finished.'); print(TABLE_OUT/'dataset_check_report.md')
if __name__=='__main__': main()
