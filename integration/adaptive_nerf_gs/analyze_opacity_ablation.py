"""Compare original V2 adaptive and opacity-reset-disabled 30k runs.
Run beside results/: python analyze_opacity_ablation.py
Dependencies: numpy pandas matplotlib. No GPU required.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = ['psnr', 'ssim', 'lpips']
LABEL = {'psnr':'PSNR (dB) ↑', 'ssim':'SSIM ↑', 'lpips':'LPIPS ↓'}
MODES = {'adaptive':'Original (reset every 3k)', 'adaptive_noreset':'No opacity reset'}
COLORS = {'adaptive':'#315B83', 'adaptive_noreset':'#B94D35'}
MARKERS = {'adaptive':'o', 'adaptive_noreset':'s'}
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'], 'font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.18,'figure.dpi':120,
                     'pdf.fonttype':42,'savefig.bbox':'tight'})


def save(fig, out, name, pdf):
    fig.savefig(out/f'{name}.png', dpi=300)
    if pdf: fig.savefig(out/f'{name}.pdf')
    plt.close(fig)


def wall_time(path):
    if not path.exists(): return np.nan
    hits = re.findall(r'^\s*real\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s\s*$', path.read_text(errors='replace'), re.M)
    if len(hits)!=1: return np.nan
    h,m,s=hits[0]; return 3600*int(h or 0)+60*int(m or 0)+float(s)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'opacity_ablation_output')
    p.add_argument('--scenes',nargs='+',default=['bicycle','garden'])
    p.add_argument('--gpus',type=int,default=4)
    p.add_argument('--smooth',type=int,default=10)
    p.add_argument('--pdf',action='store_true',help='Also export vector PDFs')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    notes=[]; train={}; configs={}; paths={}; evaluation=[]; views=[]; runs=[]
    for scene in a.scenes:
        for mode in MODES:
            key=(scene,mode); path=a.results/f'v2_{scene}_{mode}_30k_{a.gpus}gpu'; paths[key]=path
            try:
                config=json.loads((path/'config.json').read_text()); configs[key]=config
                expected=3000 if mode=='adaptive' else 0
                if config.get('opacity_reset')!=expected: notes.append(f'{path.name}: expected opacity_reset={expected}, found {config.get("opacity_reset")}')
                t=pd.read_csv(path/'train.csv').sort_values('step').drop_duplicates('step',keep='last')
                for c in ['step','elapsed_s','gs_l1','nerf_mse','gaussians','approx_step_s']:
                    t[c]=pd.to_numeric(t[c],errors='raise')
                if t.empty or t.elapsed_s.diff().dropna().lt(0).any(): raise ValueError('empty or nonmonotonic training history')
                train[key]=t
            except (OSError,ValueError,KeyError) as e:
                notes.append(f'{path.name}: {e}'); continue
            row={'scene':scene,'variant':mode,'gpus':a.gpus,'last_step':int(t.step.iloc[-1]),'training_s':float(t.elapsed_s.iloc[-1]),'gaussians':int(t.gaussians.iloc[-1]),'wall_s':wall_time(path/'training.log')}
            row['training_gpu_hours']=row['training_s']*a.gpus/3600
            row['wall_gpu_hours']=row['wall_s']*a.gpus/3600
            for ev in sorted(path.glob('eval_*')):
                if not re.fullmatch(r'eval_\d+',ev.name): continue
                step=int(ev.name.split('_')[1])
                for model in ['gs','nerf']:
                    f=ev/model/'metrics.json'
                    if not f.is_file(): continue
                    try:
                        d=json.loads(f.read_text()); mean=d['mean']; vv=d['views']
                        evaluation.append(dict(scene=scene,variant=mode,model=model,step=step,n_views=len(vv),**{m:mean.get(m) for m in METRICS}))
                        for v in vv: views.append(dict(scene=scene,variant=mode,model=model,step=step,view=v['view'],**{m:v.get(m) for m in METRICS}))
                    except (OSError,ValueError,KeyError,TypeError) as e: notes.append(f'{f}: {e}')
            row['complete']=row['last_step']==30000 and all(any(e['scene']==scene and e['variant']==mode and e['model']==model and e['step']==30000 and e['psnr'] is not None and e['ssim'] is not None for e in evaluation) for model in ['gs','nerf'])
            if not row['complete']: notes.append(f'{path.name}: incomplete final training/evaluation')
            if not np.isfinite(row['wall_s']): notes.append(f'{path.name}: wall time unavailable')
            runs.append(row)
    if not runs or not evaluation or not views: raise SystemExit('No usable results. Check --results and folder names. '+ '\n'.join(notes))
    r=pd.DataFrame(runs); e=pd.DataFrame(evaluation); v=pd.DataFrame(views)
    for m in METRICS:
        e[m]=pd.to_numeric(e[m],errors='coerce'); v[m]=pd.to_numeric(v[m],errors='coerce')
    r.to_csv(a.out/'run_summary.csv',index=False); e.to_csv(a.out/'evaluation_curves.csv',index=False); v.to_csv(a.out/'per_view_metrics.csv',index=False)
    pd.concat([t.assign(scene=s,variant=m) for (s,m),t in train.items()],ignore_index=True).to_csv(a.out/'training_curves.csv',index=False)
    paired=[]; common=[]
    for scene in a.scenes:
        k0=(scene,'adaptive'); k1=(scene,'adaptive_noreset')
        if k0 not in train or k1 not in train: continue
        c0,c1=configs[k0],configs[k1]
        diff={k:(c0.get(k),c1.get(k)) for k in set(c0)|set(c1) if k not in ['out','opacity_reset'] and c0.get(k)!=c1.get(k)}
        config_ok=not diff and c0.get('opacity_reset')==3000 and c1.get('opacity_reset')==0
        if diff: notes.append(f'{scene}: additional config differences: {diff}')
        # Fixed-view curves: intersect view IDs across BOTH variants AND all shared checkpoints.
        for model in ['gs','nerf']:
            subset=v[(v.scene==scene)&(v.model==model)]
            b=subset[subset.variant=='adaptive']; n=subset[subset.variant=='adaptive_noreset']
            steps=sorted(set(b.step)&set(n.step))
            sets=[set(subset[(subset.variant==mode)&(subset.step==s)].view) for s in steps for mode in MODES]
            ids=set.intersection(*sets) if sets else set()
            if ids:
                for (mode,s),group in subset[subset.step.isin(steps)&subset.view.isin(ids)].groupby(['variant','step']):
                    common.append(dict(scene=scene,variant=mode,model=model,step=s,n_views=len(ids),**{m:group[m].mean() if group[m].notna().all() else np.nan for m in METRICS}))
            else: notes.append(f'{scene}/{model}: no common fixed-view set')
            for s in steps:
                bb=b[b.step==s]; nn=n[n.step==s]; j=bb.merge(nn,on='view',suffixes=('_original','_noreset'),validate='one_to_one')
                same_views=set(bb.view)==set(nn.view)
                if not same_views: notes.append(f'{scene}/{model}/{s}: view sets differ; paired intersection only')
                for m in METRICS:
                    q=j.dropna(subset=[m+'_original',m+'_noreset']); old=q[m+'_original'].mean(); new=q[m+'_noreset'].mean(); delta=(new-old)*(-1 if m=='lpips' else 1)
                    paired.append(dict(scene=scene,model=model,step=s,metric=m,original=old,noreset=new,improvement=delta,n_paired_views=len(q),same_view_set=same_views,config_match=config_ok))
        # Training plots, retaining raw points behind rolling averages.
        fig,axs=plt.subplots(2,2,figsize=(10,6.2),layout='constrained')
        for ax,col,lab in zip(axs.flat,['gs_l1','nerf_mse','gaussians','approx_step_s'],['GS L1 loss','NeRF sampled MSE','Active Gaussians (thousands)','Mean iteration latency (ms)']):
            for mode in MODES:
                t=train[(scene,mode)]; y=t[col]*(.001 if col=='gaussians' else 1000 if col=='approx_step_s' else 1)
                if col!='gaussians': ax.plot(t.step/1000,y,color=COLORS[mode],alpha=.14,lw=.7); y=y.rolling(max(1,a.smooth),min_periods=1).mean()
                ax.plot(t.step/1000,y,color=COLORS[mode],lw=1.6,label=MODES[mode])
            ax.set(xlabel='Training iteration (×1,000)',ylabel=lab); ax.axvline(15,color='.5',ls=':',lw=1)
        axs[0,0].legend(frameon=False,fontsize=8); fig.suptitle(f'{scene.title()} | Optimization and Gaussian growth'); save(fig,a.out,f'{scene}_training',a.pdf)
        # Same camera index at 15k and 30k, explicitly paired visually.
        for step in [15000,30000]:
            old=paths[k0]/f'eval_{step}/gs'; new=paths[k1]/f'eval_{step}/gs'
            candidates=sorted(p for p in old.glob('*.png') if not p.stem.endswith('_gt') and (new/p.name).exists() and (old/f'{p.stem}_gt.png').exists())
            if not candidates: continue
            im=candidates[0]; fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
            for ax,f,title in zip(axs,[old/f'{im.stem}_gt.png',im,new/im.name],['Ground truth','Original adaptive','No opacity reset']):
                ax.imshow(plt.imread(f)); ax.set_title(title); ax.axis('off')
            fig.suptitle(f'{scene.title()} | {step:,} iterations | Test view {im.stem}'); save(fig,a.out,f'{scene}_visual_{step}',a.pdf)
    q=pd.DataFrame(paired); fixed=pd.DataFrame(common)
    q.to_csv(a.out/'paired_quality.csv',index=False); fixed.to_csv(a.out/'fixed_view_curves.csv',index=False)
    if not q.empty:
        q[q.step.isin([10000,15000,20000,30000])].to_csv(a.out/'key_checkpoint_comparison.csv',index=False)
        for scene in a.scenes:
            if fixed.empty: break
            f=fixed[fixed.scene==scene]
            if f.empty: continue
            fig,axs=plt.subplots(2,3,figsize=(12,6),layout='constrained')
            for i,model in enumerate(['gs','nerf']):
                for j,m in enumerate(METRICS):
                    ax=axs[i,j]
                    for mode in MODES:
                        z=f[(f.model==model)&(f.variant==mode)].sort_values('step'); ax.plot(z.step/1000,z[m],color=COLORS[mode],marker=MARKERS[mode],lw=1.8,ms=5,label=MODES[mode])
                    ax.axvline(15,color='.4',ls=':',lw=1); ax.set(xlabel='Iteration (×1,000)',ylabel=LABEL[m],title=f'{model.upper()} · {m.upper()}')
            axs[0,0].legend(frameon=False,fontsize=8); fig.suptitle(f'{scene.title()} | Held-out quality on fixed common views'); save(fig,a.out,f'{scene}_quality_fixed_views',a.pdf)
        final=q[q.step==30000]; final.to_csv(a.out/'final_quality_comparison.csv',index=False)
        if not final.empty:
            fig,axs=plt.subplots(2,3,figsize=(11,5.8),layout='constrained')
            for i,model in enumerate(['gs','nerf']):
                for j,m in enumerate(METRICS):
                    ax=axs[i,j]; z=final[(final.model==model)&(final.metric==m)]; x=np.arange(len(z)); ax.bar(x-.18,z.original,.36,color=COLORS['adaptive'],label='Original'); ax.bar(x+.18,z.noreset,.36,color=COLORS['adaptive_noreset'],label='No reset'); ax.set_xticks(x,z.scene.str.title()); ax.set(ylabel=LABEL[m],title=f'{model.upper()} · {m.upper()}')
            axs[0,0].legend(frameon=False); fig.suptitle('Final reconstruction quality | Paired held-out views'); save(fig,a.out,'final_quality',a.pdf)
    # Runtime ratios only for completed matched runs; no timing substitution.
    rr=r[r.complete].pivot(index='scene',columns='variant',values=['training_s','wall_s','training_gpu_hours','gaussians'])
    if all((m,mode) in rr.columns for m in ['training_s','wall_s'] for mode in MODES):
        rr=rr.dropna(subset=[('training_s','adaptive'),('training_s','adaptive_noreset')]); rt=pd.DataFrame(index=rr.index)
        for m in ['training_s','wall_s','training_gpu_hours','gaussians']:
            for mode in MODES: rt[f'{m}_{mode}']=rr[m,mode]
        rt['training_speedup_noreset']=rr['training_s','adaptive']/rr['training_s','adaptive_noreset']; rt['wall_speedup_noreset']=rr['wall_s','adaptive']/rr['wall_s','adaptive_noreset']; rt.to_csv(a.out/'runtime_comparison.csv')
        if len(rt):
            fig,axs=plt.subplots(1,3,figsize=(11,3.7),layout='constrained'); x=np.arange(len(rt))
            for ax,m,lab,factor in zip(axs,['training_s','wall_s','training_gpu_hours'],['Training time (min)','End-to-end time (min)','Training GPU-hours'],[1/60,1/60,1]):
                for offset,mode in zip([-.18,.18],MODES): ax.bar(x+offset,rt[f'{m}_{mode}']*factor,.36,color=COLORS[mode],label=MODES[mode])
                ax.set_xticks(x,rt.index.str.title()); ax.set_ylabel(lab)
                if rt[[f'{m}_{mode}' for mode in MODES]].isna().all().all(): ax.text(.5,.5,'Unavailable',transform=ax.transAxes,ha='center')
            axs[0].legend(frameon=False,fontsize=8); fig.suptitle('Compute cost | Completed paired experiments'); save(fig,a.out,'runtime_comparison',a.pdf)
    notes += ['Fixed-view curves use intersection of camera IDs across all shared checkpoints and both variants, avoiding the final full-set change.', 'Final paired metrics use common views at 30k; check same_view_set and n_paired_views before interpreting.', 'Positive improvement favors no reset (LPIPS sign reversed). One run per configuration; no significance claims.', 'Training time is elapsed_s; wall time is shell real, not Slurm allocation time. Missing timing stays blank.', 'Config comparison cannot verify identical code revisions or hardware. A 15k dip disappearing supports the reset hypothesis but does not prove final quality improves.']
    (a.out/'diagnostics.txt').write_text('\n'.join(notes)+'\n',encoding='utf-8')
    print(f'Analysis saved to {a.out}')
    if not q.empty: print(q[(q.model=='gs')&q.step.isin([15000,30000])].to_string(index=False))

if __name__=='__main__': main()
