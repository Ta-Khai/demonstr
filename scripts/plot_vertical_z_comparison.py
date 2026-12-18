"""Standalone waveform illustration from existing offline comparison artifacts."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]/'outputs/rig_dataset/QC_SIGNAL_POLICY_ASSESSMENT/PAIRED_COMPARISON_v1'
summary=json.loads((ROOT/'SUMMARY.json').read_text())
examples=[next(r for r in summary['runs'] if r['installation']=='NORMAL_N01_S03' and r['run']=='R02'),
          next(r for r in summary['runs'] if r['label']=='IR' and not r['source_is_diagnostic_only']),
          next(r for r in summary['runs'] if r['source_is_diagnostic_only'])]
fig,axes=plt.subplots(3,2,figsize=(12,9),layout='constrained')
selection=[]
for row,report in enumerate(examples):
    folder=ROOT/report['output_folder']
    with (folder/'window_comparison.csv').open() as f:windows=list(csv.DictReader(f))
    med=report['paired_metrics']['per_window_minmax_normalized_rmse']['median']
    chosen=min(windows,key=lambda w:abs(float(w['per_window_minmax_normalized_rmse'])-med))
    lo=int(chosen['source_start_row0']);hi=int(chosen['source_stop_row0_exclusive'])
    d=np.load(folder/'signal_comparison.npz');v=d['vertical_g'][lo:hi];z=d['z_signed_residual_g'][lo:hi]
    time=np.arange(len(v))/3200*1000
    name=('Normal / S03 R02' if row==0 else 'IR / S01 retry' if row==1 else 'IR / mounted on tile / diagnostic only')
    warning='XY range warning' if int(chosen['xy_range_warning']) else 'No XY range warning'
    for col,signals in enumerate([(v,z),(2*(v-v.min())/np.ptp(v)-1,2*(z-z.min())/np.ptp(z)-1)]):
        ax=axes[row,col];ax.plot(time,signals[0],lw=.9,color='#17618f',label='Vertical')
        ax.plot(time,signals[1],lw=.85,color='#b75d16',alpha=.85,label='Signed Z')
        ax.grid(alpha=.2);ax.set_xlabel('Sample time at nominal 3200 Hz (ms)')
        ax.set_ylabel('g' if col==0 else 'Normalized value')
        ax.set_title(name+'\n'+('Calibrated residuals' if col==0 else 'Per-window min-max [-1, 1]'),fontsize=10)
        ax.text(.01,.98,warning,transform=ax.transAxes,va='top',fontsize=8,
            bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
    axes[row,1].legend(loc='lower right',fontsize=8)
    selection.append({'source':report['source'],'source_start_row0':lo,'source_stop_row0_exclusive':hi,
        'selection_rule':'closest to run median normalized RMSE','xy_warning':bool(int(chosen['xy_range_warning']))})
fig.suptitle('Vertical vs signed calibrated Z — paired, untrained comparison',fontsize=14)
fig.savefig(ROOT/'SIGNAL_COMPARISON.png',dpi=160)
(ROOT/'PLOT_SELECTION.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
print(ROOT/'SIGNAL_COMPARISON.png')
