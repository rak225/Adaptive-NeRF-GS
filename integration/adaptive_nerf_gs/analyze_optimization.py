"""Bicycle optimization ablations. Run beside results/; CPU only."""
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

P = argparse.ArgumentParser(description=__doc__)
P.add_argument('--results', type=Path, default=Path(__file__).resolve().parent/'results')
P.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'optimization_output')
a = P.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
ROOT = a.results
BASE = 'v2_bicycle_adaptive_noreset_cap5000000_'
SPECS = {
    'base': (BASE+'30k_4gpu', 30000, 4, 'Adaptive, 30k'),
    'g1': (BASE+'grad0.0001_30k_4gpu', 30000, 4, '1e-4'),
    'g2': (BASE+'grad0.00005_30k_4gpu', 30000, 4, '5e-5'),
    'g3': (BASE+'grad0.000025_30k_4gpu', 30000, 4, '2.5e-5'),
    'uniform': ('v2_bicycle_uniform_noreset_cap5000000_grad0.0002_30k_4gpu',30000,4,'Uniform'),
    'gs': ('v2_bicycle_gs_noreset_cap5000000_grad0.0002_30k_1gpu',30000,1,'GS only'),
    'long': (BASE+'grad0.0002_50k_4gpu',50000,4,'Adaptive, 50k'),
}
COLORS = dict(zip(SPECS,['#305B83','#BD482E','#34865B','#8064A2','#BD482E','#34865B','#8064A2']))
MARKERS = dict(zip(SPECS,['o','s','^','D','s','^','D']))
plt.rcParams.update({'font.family':'serif','font.size':11,'axes.titlesize':13,'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.dpi':300})
metrics = ['psnr','ssim','lpips']
ylabels = ['PSNR (dB) ↑','SSIM ↑','LPIPS ↓']
D, T, C = {}, {}, {}
for key,(name,end,gpus,label) in SPECS.items():
    folder = ROOT/name
    if not folder.is_dir():
        print('MISSING RUN:',folder); continue
    try:
        C[key]=json.loads((folder/'config.json').read_text())
        t=pd.read_csv(folder/'train.csv').sort_values('step').drop_duplicates('step',keep='last')
        T[key]=t
        if end not in t.step.values: print('INCOMPLETE TRAINING:',name)
    except (OSError,ValueError,KeyError) as e: print(name,e)
    for step in range(5000,end+1,5000):
        for model in (['gs'] if key=='gs' else ['gs','nerf']):
            path=folder/f'eval_{step}'/model/'metrics.json'
            try:
                rows=json.loads(path.read_text())['views']
                D[key,model,step]={r['view']:r for r in rows}
            except (OSError,ValueError,KeyError) as e: print('MISSING/INVALID:',path,e)

# Fixed common held-out views across all available checkpoints in each panel.
# GS-only has no NeRF, intentionally.
def common(keys,model):
    sets=[set(v) for (k,m,s),v in D.items() if k in keys and m==model and v]
    return set.intersection(*sets) if sets else set()
def score(k,m,s,metric,views):
    rows=D.get((k,m,s),{})
    vals=[rows.get(v,{}).get(metric) for v in views]
    if not vals or any(x is None for x in vals): return np.nan
    return np.mean(vals) if np.all(np.isfinite(vals)) else np.nan

def line(ax,k,x,y,label=None):
    ax.plot(x,y,color=COLORS[k],marker=MARKERS[k],linewidth=1.9,markersize=4.5,label=label or SPECS[k][3])
def format_ax(ax,y,x='Iteration (×1,000)'):
    ax.set(xlabel=x,ylabel=y); ax.grid(alpha=.18)
def save(fig,name):
    fig.savefig(a.out/name,bbox_inches='tight'); plt.close(fig); print('Saved',name)

def quality(keys,title,name,models=('gs','nerf'),gradient=False):
    fig,axes=plt.subplots(len(models),3,figsize=(13,3.65*len(models)+.75),squeeze=False)
    for i,m in enumerate(models):
        active=[k for k in keys if not (k=='gs' and m=='nerf')]
        views=common(active,m); print(title,m,'common views:',sorted(views))
        for j,metric in enumerate(metrics):
            ax=axes[i,j]
            for k in active:
                end=SPECS[k][1]; steps=np.arange(5000,end+1,5000)
                line(ax,k,steps/1000,[score(k,m,int(s),metric,views) for s in steps], '2e-4 (baseline)' if gradient and k=='base' else ('Adaptive' if k=='base' and 'uniform' in keys else None))
            ax.set_title(f'{m.upper()} · {metric.upper()}'); format_ax(ax,ylabels[j]); ax.set_xticks(np.arange(5,max(SPECS[k][1] for k in active)/1000+1,5))
            if 'long' in keys: ax.axvline(30,color='.5',ls=':',lw=1)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.935),ncol=len(keys))
    fig.suptitle(title,y=.99,fontsize=16); fig.tight_layout(rect=[0,0,1,.87]); save(fig,name)

quality(['base','g1','g2','g3'],'Bicycle | Densification gradient threshold','01_gradient_sweep.png',gradient=True)
quality(['base','uniform'],'Bicycle | Adaptive vs. uniform ray sampling','02_adaptive_vs_uniform.png')
quality(['gs','uniform','base'],'Bicycle | Effect of NeRF assistance on GS','03_nerf_assistance.png',models=('gs',))
quality(['base','long'],'Bicycle | 30k vs. 50k optimization','04_extended_training.png')

# Same metric definitions and completion criteria for all timing comparisons.
# elapsed_s is cumulative training-only duration, never shell wall time.
summary=[]
for k,(name,end,gpus,label) in SPECS.items():
    t=T.get(k,pd.DataFrame()); final=t[t.step==end] if 'step' in t else pd.DataFrame()
    if final.empty: continue
    row=final.iloc[-1]; sec=float(row.elapsed_s)
    item={'run':k,'folder':name,'steps':end,'gpus':gpus,'active_gaussians':int(row.gaussians),'training_minutes':sec/60,'training_gpu_hours':sec*gpus/3600}
    for m in ('gs','nerf'):
        rows=D.get((k,m,end),{})
        item[m+'_final_views']=len(rows)
        for metric in metrics: item[m+'_'+metric]=score(k,m,end,metric,set(rows))
    summary.append(item)
pd.DataFrame(summary).to_csv(a.out/'optimization_summary.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(13,4.1))
labels={'base':'Adaptive\n2e-4','g1':'Adaptive\n1e-4','g2':'Adaptive\n5e-5','g3':'Adaptive\n2.5e-5','uniform':'Uniform\n30k','gs':'GS only\n30k','long':'Adaptive\n50k'}
for ax,field,y in zip(axes,['active_gaussians','training_minutes','training_gpu_hours'],['Final active Gaussians (millions)','Training time (min)','Training GPU-hours']):
    keys=[r['run'] for r in summary]; vals=[r[field]/(1e6 if field=='active_gaussians' else 1) for r in summary]
    ax.bar(range(len(keys)),vals,color=[COLORS[k] for k in keys],width=.7)
    ax.set_xticks(range(len(keys)),[labels[k] for k in keys],rotation=35,ha='right',fontsize=8)
    ax.set_ylabel(y); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
fig.suptitle('Bicycle | Representation size and training cost',fontsize=16); fig.tight_layout(); save(fig,'05_compute_cost.png')
# Check for non-design configuration changes.
for k,c in C.items():
    if k=='base' or 'base' not in C: continue
    ignored={'out','mode','steps','grow_grad'}
    diffs={x:(C['base'].get(x),c.get(x)) for x in C['base'].keys()|c.keys() if x not in ignored and C['base'].get(x)!=c.get(x)}
    if diffs: print('CHECK CONFIG DIFFERENCES',k,diffs)
print('Done. Final CSV uses each run’s available final views; curves use common views per comparison. Compare final CSV means only if view sets match.')
