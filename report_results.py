"""Create numerical tables and publication figures from completed evidence only."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'deliverables';OUT.mkdir(exist_ok=True)
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'svg.fonttype':'none','savefig.bbox':'tight'})

def save(fig,name):
    for ext in ['pdf','png','svg']:fig.savefig(FIG/f'{name}.{ext}',dpi=240)
    plt.close(fig)

def main():
    metrics=pd.read_csv(ROOT/'results/metrics.csv');test=metrics.query("split=='test'")
    primary=test.query("topology=='sparse' and mode=='spikes' and readout=='retrained'")
    order=['float_matched','16','12','8','6'];rows=[]
    for p in order:
        q=primary[primary.precision==p];seed=q.groupby('seed')[['window_accuracy','sweep_accuracy']].mean()
        assert len(q)==15 and len(seed)==5
        rows.append({'precision':p,'window_accuracy_percent':100*q.window_accuracy.mean(),
                     'sweep_accuracy_percent':100*q.sweep_accuracy.mean(),
                     'window_seed_sd_pp':100*seed.window_accuracy.std(ddof=1),
                     'sweep_seed_sd_pp':100*seed.sweep_accuracy.std(ddof=1)})
    accuracy=pd.DataFrame(rows);accuracy.to_csv(OUT/'precision_results.csv',index=False)
    readout=test.query("topology=='sparse' and mode=='spikes'").groupby(['precision','readout'])[['window_accuracy','sweep_accuracy']].mean()*100
    readout.to_csv(OUT/'readout_sensitivity.csv')
    topology=test.query("readout=='retrained'").groupby(['topology','precision','mode'])[['window_accuracy','sweep_accuracy']].mean()*100
    topology.to_csv(OUT/'topology_results.csv')
    hrows=[]
    for d in sorted((ROOT/'results/synthesis').glob('b*')):
        if not (d/'results.json').exists():continue
        r=json.loads((d/'results.json').read_text());assert len(r)==3
        u=r[0]['report']['utilization'];fmax=[next(iter(x['report']['fmax'].values()))['achieved'] for x in r]
        hrows.append({'run':d.name,'bits':r[0]['bits'],'device':r[0]['device'],'storage':r[0].get('storage','csr'),
         'logic_cells':u['TRELLIS_COMB']['used'],'flip_flops':u['TRELLIS_FF']['used'],'block_ram_18k':u['DP16KD']['used'],
         'multipliers':u['MULT18X18D']['used'],'minimum_fmax_mhz':min(fmax),'maximum_fmax_mhz':max(fmax),
         'routing_seeds':3,'target_mhz':50,'all_seeds_meet_target':min(fmax)>=50})
    hw=pd.DataFrame(hrows);hw.to_csv(OUT/'hardware_results.csv',index=False)
    verification=[json.loads(p.read_text()) for p in sorted((ROOT/'results/verification').glob('summary_b*.json'))]
    assert len(verification)==4
    total={'arithmetic_cases':sum(x['math']['cases'] for x in verification),'neuron_transactions':sum(x['neuron']['transactions'] for x in verification),
     'reservoir_windows':sum(x['reservoir']['windows'] for x in verification),'reservoir_state_spike_pairs':sum(x['reservoir']['state_and_spike_pairs'] for x in verification),
     'mismatches':sum(x['reservoir']['mismatches'] for x in verification),'unique_physical_sweeps':15}
    storage=json.loads((ROOT/'results/verification/storage_comparison.json').read_text());assert len(storage)==2
    cycles={x['storage']:x['cycles_per_spectral_step'] for x in storage};ratio=cycles['dense']/cycles['csr']
    summary={'precision':rows,'hardware':hrows,'verification':total,'cycles_per_step':cycles,'cycle_reduction_factor':ratio,
             'csr_window_ms_at_50mhz':cycles['csr']*128/50000,'dense_window_ms_at_50mhz':cycles['dense']*128/50000,
             'source_commit':json.loads((ROOT/'inputs/source_manifest.json').read_text())['source_commit'],
             'claim_boundary':'RTL simulation and routed estimates; no programmed board, measured power or new experimental acquisitions'}
    (OUT/'results_summary.json').write_text(json.dumps(summary,indent=2))
    # Accuracy and readout sensitivity: error bars describe initialization only.
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.85),layout='constrained')
    labels=['Float','16','12','8','6'];xx=np.arange(5)
    axs[0].errorbar(xx,accuracy.window_accuracy_percent,yerr=accuracy.window_seed_sd_pp,fmt='o-',color='#245784',capsize=3,label='Window')
    axs[0].errorbar(xx,accuracy.sweep_accuracy_percent,yerr=accuracy.sweep_seed_sd_pp,fmt='s-',color='#b75b31',capsize=3,label='Sweep vote')
    axs[0].set(xticks=xx,xticklabels=labels,xlabel='Total bits (Q3.F)',ylabel='Accuracy (%)',ylim=(50,101),title='(a) Retrained readout')
    axs[0].legend(frameon=False,fontsize=8);axs[0].grid(axis='y',alpha=.15)
    for label,col,marker in [('retrained','#245784','o'),('frozen_float_readout','#b75b31','s')]:
        vals=[readout.loc[(str(b),label),'window_accuracy'] for b in [6,8,12,16]]
        axs[1].plot([6,8,12,16],vals,marker+'-',color=col,label='Retrained' if label=='retrained' else 'Frozen float')
    axs[1].set(xticks=[6,8,12,16],xlabel='Total bits (Q3.F)',ylabel='Window accuracy (%)',ylim=(50,90),title='(b) Readout adaptation')
    axs[1].legend(frameon=False,fontsize=8);axs[1].grid(axis='y',alpha=.15)
    save(fig,'precision_and_readout')
    # Exact architectural comparison: same weights, same arithmetic and same FPGA.
    dense=hw[hw.run=='b12_dense_45k'].iloc[0];csr=hw[hw.run=='b12_45k'].iloc[0]
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.7),layout='constrained')
    for ax,vals,title,ylabel in [(axs[0],[dense.block_ram_18k,csr.block_ram_18k],'(a) Memory on ECP5-45F','18-kbit RAM blocks'),
                                (axs[1],[cycles['dense']/1000,cycles['csr']/1000],'(b) Verified schedule','Cycles / spectral step (thousands)')]:
        bars=ax.bar(['Dense storage','CSR storage'],vals,color=['#8797a5','#245784'],width=.58)
        ax.bar_label(bars,labels=[f'{v:g}' if ax==axs[0] else f'{v:.2f}' for v in vals],padding=3)
        ax.set(title=title,ylabel=ylabel,ylim=(0,max(vals)*1.22));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    save(fig,'storage_comparison')
    # Short exact block diagram. The hardware boundary is explicit.
    fig,ax=plt.subplots(figsize=(7.2,3.25));ax.set_xlim(0,10);ax.set_ylim(0,5);ax.axis('off')
    boxes=[(.1,3.0,2.15,1.05,'Recorded PMUT spectra\nTraining-only scaling\nHost'),
           (2.75,3.0,2.15,1.05,'300-neuron reservoir\nQ3.F arithmetic\nRTL'),
           (5.4,3.0,2.15,1.05,'State averaging\nRidge readout\nHost'),
           (8.05,3.0,1.85,1.05,'Window labels\nSweep vote\nHost'),
           (2.75,.9,2.15,1.1,'CSR weight ROM\nRow pointers\nPrevious-spike bank'),
           (5.4,.9,2.15,1.1,'Shared multiplier\nWide accumulator\nLIF update')]
    for x,y,w,h,t in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04',facecolor='#e5eef5' if 'RTL' in t or y<2 else '#f2f3f4',edgecolor='#44505a',linewidth=.8))
        ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8.4)
    for a,b in [(2.25,2.75),(4.9,5.4),(7.55,8.05)]:ax.annotate('',xy=(b,3.52),xytext=(a,3.52),arrowprops=dict(arrowstyle='->',lw=1))
    ax.annotate('',xy=(3.82,3),xytext=(3.82,2.02),arrowprops=dict(arrowstyle='->',lw=1))
    ax.annotate('',xy=(4.75,3),xytext=(6.4,2.02),arrowprops=dict(arrowstyle='->',lw=1))
    ax.text(5,4.6,'Measured data workload with an explicitly bounded hardware implementation',ha='center',fontsize=10)
    ax.text(5,.32,'Frequency sample index drives the recurrence. Acquisition and host I/O time are excluded from core latency.',ha='center',fontsize=8)
    save(fig,'architecture')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
