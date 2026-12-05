#!/usr/bin/env python3
"""Publication-style analysis of Adaptive-NeRF-GS V2 experiment results.
Run locally (CPU only): python analyze_ngs_results.py --results results
Dependencies: numpy, pandas, matplotlib. No PyTorch or CUDA required.
"""
import argparse
import json
import re
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

MODES = ('uniform', 'adaptive')
GPUS = (1, 2, 4)
MODELS = ('gs', 'nerf')
METRICS = ('psnr', 'ssim', 'lpips')
LABEL = {'psnr':'PSNR (dB) ↑', 'ssim':'SSIM ↑', 'lpips':'LPIPS ↓',
         'gs':'3D Gaussian Splatting', 'nerf':'NeRF', 'uniform':'Uniform', 'adaptive':'Adaptive'}
COLORS = {'uniform':'#0072B2', 'adaptive':'#D55E00'}
MARKERS = {1:'o', 2:'s', 4:'^'}
STYLES = {1:':', 2:'--', 4:'-'}
PAT = re.compile(r'^v2_(.+)_(adaptive|uniform)_(\d+)k_(1|2|4)gpu$')
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'], 'font.size':10,
    'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':9,'axes.spines.top':False,
    'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'grid.linewidth':.6,
    'axes.axisbelow':True,'figure.dpi':130,'savefig.dpi':300,'pdf.fonttype':42,
    'ps.fonttype':42,'lines.linewidth':1.6,'lines.markersize':5})


def read_json(path):
    return json.loads(path.read_text())


def real_seconds(path):
    # Bash time output: real 31m14.306s; supports optional hours.
    if not path.is_file(): return np.nan
    s=path.read_text(errors='replace')
    hits=re.findall(r'^\s*real\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s\s*$',s,re.M)
    if hits:
        h,m,sec=hits[-1]; return 3600*int(h or 0)+60*int(m or 0)+float(sec)
    return np.nan


def wall_time(run, root, scene, mode, gpu, target):
    t=real_seconds(run/'training.log')
    if np.isfinite(t): return t, 'training.log (real)'
    # Fallback only to successful Slurm logs matching this exact experiment.
    names=[f'{scene}_{mode}_{target//1000}k_{gpu}gpu', f'{scene}_{mode}_{gpu}gpu']
    if mode=='adaptive': names += [f'{scene}_{gpu}gpu',f'{gpu}gpu' if scene=='bicycle' else '']
    candidates=[]
    for name in filter(None,names):
        candidates.extend((root/'logs').glob(name+'_*.log'))
    valid=[]
    for p in set(candidates):
        s=p.read_text(errors='replace')
        if 'EXPERIMENT COMPLETE' not in s: continue
        # Generic old Bicycle logs must explicitly identify this output.
        if run.name not in s: continue
        t=real_seconds(p)
        if np.isfinite(t): valid.append((p,t))
    if len(valid)==1: return valid[0][1], str(valid[0][0].relative_to(root))
    return np.nan, 'unavailable or ambiguous'


def load(root, target):
    summaries=[]; curves=[]; evaluations=[]; views=[]; issues=[]; configs={}
    for run in sorted(root.iterdir()):
        m=PAT.fullmatch(run.name)
        if not run.is_dir() or not m: continue
        scene,mode,k,g=m.groups(); gpu=int(g)
        if int(k)*1000!=target: continue
        key=(scene,mode,gpu); ident=dict(scene=scene,mode=mode,gpus=gpu)
        def issue(msg): issues.append(f'{run.name}: {msg}')
        try: cfg=read_json(run/'config.json'); configs[key]=cfg
        except (OSError,ValueError) as e: cfg={}; issue(f'config unavailable: {e}')
        if cfg.get('steps',target)!=target or cfg.get('mode',mode)!=mode:
            issue('config contradicts folder name; excluded'); continue
        try:
            df=pd.read_csv(run/'train.csv')
            for col in ['step','elapsed_s','approx_step_s','gs_l1','nerf_mse','gaussians']:
                if col not in df: raise ValueError(f'missing {col}')
                df[col]=pd.to_numeric(df[col],errors='coerce')
            df=df.dropna(subset=['step','elapsed_s']).sort_values('step').drop_duplicates('step',keep='last')
            df=df[df.step<=target]
            if df.empty: raise ValueError('empty training CSV')
            if (df.elapsed_s.diff().dropna()<0).any(): raise ValueError('nonmonotonic elapsed_s')
            curves.append(df.assign(**ident))
        except (OSError,ValueError,pd.errors.ParserError) as e:
            issue(f'training CSV unavailable: {e}'); df=pd.DataFrame()
        row={**ident,'run':run.name,'last_step':int(df.step.iloc[-1]) if not df.empty else 0,
             'training_s':np.nan,'wall_s':np.nan,'wall_source':'unavailable','gaussians':np.nan,
             'full_final_eval_requested':cfg.get('full_final_eval',None)}
        if row['last_step']==target:
            row['training_s']=float(df.elapsed_s.iloc[-1]); row['gaussians']=float(df.gaussians.iloc[-1])
        else: issue(f'training incomplete or unavailable (last step {row["last_step"]})')
        for ev in sorted(run.glob('eval_*')):
            em=re.fullmatch(r'eval_(\d+)',ev.name)
            if not em: continue
            step=int(em.group(1))
            if step>target: continue
            for model in MODELS:
                p=ev/model/'metrics.json'
                if not p.is_file(): continue
                try:
                    obj=read_json(p); means=obj['mean']; vr=obj.get('views',[])
                    vals={k:float(means[k]) if means.get(k) is not None else np.nan for k in METRICS}
                    evaluations.append({**ident,'step':step,'model':model,'n_views':len(vr),**vals})
                    for v in vr: views.append({**ident,'step':step,'model':model,**v})
                    if step==target:
                        row.update({f'{model}_{k}':v for k,v in vals.items()})
                        row[f'{model}_n_views']=len(vr)
                except (OSError,ValueError,KeyError,TypeError) as e: issue(f'{p.relative_to(run)}: {e}')
        row['complete']=row['last_step']==target and all(np.isfinite(row.get(f'{m}_{k}',np.nan)) for m in MODELS for k in ('psnr','ssim'))
        if row['complete']:
            row['wall_s'],row['wall_source']=wall_time(run,root,scene,mode,gpu,target)
            if not np.isfinite(row['wall_s']): issue('end-to-end timing unavailable; no substitution from training time')
            if row['wall_s']<row['training_s']: issue('wall time below training time; discarded'); row['wall_s']=np.nan
        else: issue('not eligible for final comparisons')
        for model in MODELS:
            if not np.isfinite(row.get(f'{model}_lpips',np.nan)): issue(f'{model} final LPIPS unavailable')
        summaries.append(row)
    if not summaries: raise SystemExit(f'No matching V2 {target}-step directories in {root}')
    s=pd.DataFrame(summaries)
    for model in MODELS:
        for metric in (*METRICS,'n_views'):
            if f'{model}_{metric}' not in s: s[f'{model}_{metric}']=np.nan
    # Compare all training/evaluation settings, excluding paths and intended mode differences.
    ignored={'data','out','mode','resume'}
    for scene in s.scene.unique():
        items=[(k,c) for k,c in configs.items() if k[0]==scene]
        if items:
            ref,c0=items[0]
            for key,c in items[1:]:
                diff=[k for k in set(c0)|set(c) if k not in ignored and c0.get(k)!=c.get(k)]
                if diff: issues.append(f'CONFIG MISMATCH {ref} vs {key}: {", ".join(sorted(diff))}')
    return s,pd.concat(curves,ignore_index=True) if curves else pd.DataFrame(),pd.DataFrame(evaluations),pd.DataFrame(views),issues


def add_scaling(s,target):
    s=s.copy()
    for kind in ('training','wall'):
        col=kind+'_s'; s[kind+'_speedup']=np.nan
        s[kind+'_efficiency_pct']=np.nan
        s[kind+'_gpu_hours']=s[col]*s.gpus/3600
        s[kind+'_steps_per_s']=target/s[col].where(s[col]>0)
        for _,g in s[s.complete].groupby(['scene','mode']):
            base=g.loc[g.gpus==1,col]
            if len(base)==1 and np.isfinite(base.iloc[0]) and base.iloc[0]>0:
                speed=base.iloc[0]/g[col].where(g[col]>0)
                s.loc[g.index,kind+'_speedup']=speed
                s.loc[g.index,kind+'_efficiency_pct']=100*speed/g.gpus
    return s


def paired(s):
    a=s[s.complete & (s['mode']=='adaptive')].set_index(['scene','gpus'])
    u=s[s.complete & (s['mode']=='uniform')].set_index(['scene','gpus'])
    common=a.index.intersection(u.index); a=a.loc[common]; u=u.loc[common]
    out=pd.DataFrame(index=common)
    for model in MODELS:
        for metric in METRICS:
            k=f'{model}_{metric}'; out[k+'_adaptive']=a[k]; out[k+'_uniform']=u[k]
            out[k+'_delta_A_minus_U']=a[k]-u[k]
            out[k+'_improvement']= (u[k]-a[k]) if metric=='lpips' else (a[k]-u[k])
    for kind in ('training','wall'):
        k=kind+'_s'; out[k+'_adaptive']=a[k]; out[k+'_uniform']=u[k]
        out[kind+'_adaptive_vs_uniform_speedup']=u[k]/a[k].where(a[k]>0)
        out[kind+'_adaptive_time_saving_pct']=100*(1-a[k]/u[k].where(u[k]>0))
    return out.reset_index()


def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight'); fig.savefig(out/(name+'.png'),bbox_inches='tight'); plt.close(fig)


def draw_lines(ax,d,x,y,*,smooth=0,raw=False):
    for (mode,gpu),g in d.groupby(['mode','gpus']):
        g=g.sort_values(x); v=g[y]; xx=g[x]
        if not v.notna().any(): continue
        kw=dict(color=COLORS[mode],linestyle=STYLES[gpu],label=f'{LABEL[mode]} · {gpu} GPU')
        if smooth>1:
            if raw: ax.plot(xx,v,color=COLORS[mode],alpha=.10,lw=.7)
            v=v.rolling(smooth,min_periods=1).mean()
        ax.plot(xx,v,**kw)


def legend(fig,axes):
    handles={}
    for ax in np.asarray(axes).flat:
        h,l=ax.get_legend_handles_labels(); handles.update(zip(l,h))
    if handles: fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.5,.965),ncol=min(6,len(handles)),frameon=False)


def training_plots(c,out,smooth):
    if c.empty: return
    specs=[('gs_l1','GS L1 loss'),('nerf_mse','NeRF MSE (leader rank)'),('approx_step_s','Step time (ms)'),('gaussians','Active Gaussians (thousands)')]
    c=c.copy(); c['step_k']=c.step/1000; c['training_min']=c.elapsed_s/60; c['approx_step_s']*=1000; c['gaussians']/=1000
    for scene,d in c.groupby('scene'):
        for x,xlabel in [('step_k','Training iteration (thousands)'),('training_min','Cumulative training time (min)')]:
            fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
            fig.suptitle(f'{scene.title()} — Training dynamics',y=1.035,fontsize=14)
            for ax,(y,label) in zip(axs.flat,specs):
                draw_lines(ax,d,x,y,smooth=smooth if y!='gaussians' else 0,raw=True)
                ax.set(xlabel=xlabel,ylabel=label); ax.set_title(label)
                if y in ('gs_l1','nerf_mse') and (d[y].dropna()>0).all(): ax.set_yscale('log')
            legend(fig,axs); fig.subplots_adjust if False else None
            # Reserve space for legend above axes via external anchor.
            fig.legends[0].set_bbox_to_anchor((.5,1.005)) if fig.legends else None
            save(fig,out,f'{scene}_training_{x}')


def quality_curves(e,c,out,target):
    if e.empty: return
    e=e.copy(); e['step_k']=e.step/1000
    if not c.empty:
        timing=c[['scene','mode','gpus','step','elapsed_s']].drop_duplicates(['scene','mode','gpus','step'])
        e=e.merge(timing,on=['scene','mode','gpus','step'],how='left'); e['training_min']=e.elapsed_s/60
    for scene,d in e.groupby('scene'):
        for x,label in [('step_k','Training iteration (thousands)'),('training_min','Cumulative training time (min)')]:
            if x not in d or not d[x].notna().any(): continue
            fig,axs=plt.subplots(2,3,figsize=(13,6.7),layout='constrained')
            fig.suptitle(f'{scene.title()} — Held-out reconstruction quality',y=1.065,fontsize=14)
            for i,model in enumerate(MODELS):
                for j,k in enumerate(METRICS):
                    ax=axs[i,j]; sub=d[d.model==model]
                    for (mode,gpu),g in sub.groupby(['mode','gpus']):
                        g=g.sort_values('step'); kw=dict(color=COLORS[mode],linestyle=STYLES[gpu],marker=MARKERS[gpu],label=f'{LABEL[mode]} · {gpu} GPU')
                        # Separate final evaluation if view count differs from intermediate subset.
                        final=g[g.step==target]; early=g[g.step<target]
                        if not early.empty and not final.empty and final.n_views.iloc[0]!=early.n_views.iloc[-1]:
                            ax.plot(early[x],early[k],**kw)
                            ax.scatter(final[x],final[k],marker=MARKERS[gpu],edgecolors=COLORS[mode],facecolors='none',s=65,zorder=5)
                        else: ax.plot(g[x],g[k],**kw)
                    ax.set(xlabel=label,ylabel=LABEL[k],title=f'{LABEL[model]} — {k.upper()}')
            legend(fig,axs)
            if fig.legends: fig.legends[0].set_bbox_to_anchor((.5,1.02))
            fig.text(.5,-.025,'Open final markers indicate a changed evaluation-view count; do not interpret the gap as a training discontinuity.',ha='center',fontsize=9)
            save(fig,out,f'{scene}_quality_{x}')


def scaling_plots(s,out):
    d=s[s.complete]; scenes=sorted(d.scene.unique())
    if not scenes: return
    for kind in ('training','wall'):
        if not d[kind+'_s'].notna().any(): continue
        fig,axs=plt.subplots(len(scenes),3,figsize=(11,3.0*len(scenes)),squeeze=False,layout='constrained')
        fig.suptitle(f'{"Training-only" if kind=="training" else "End-to-end command"} strong scaling',y=1.035,fontsize=15)
        for i,scene in enumerate(scenes):
            sub=d[d.scene==scene]
            for j,(col,label,factor) in enumerate([(kind+'_s','Runtime (min)',1/60),(kind+'_speedup','Speedup (×)',1),(kind+'_efficiency_pct','Parallel efficiency (%)',1)]):
                ax=axs[i,j]
                if j==1: ax.plot(GPUS,GPUS,'--',color='.55',lw=1,label='Ideal scaling')
                if j==2: ax.axhline(100,ls='--',color='.55',lw=1)
                for mode,g in sub.groupby('mode'):
                    g=g.sort_values('gpus'); ax.plot(g.gpus,g[col]*factor,marker='o' if mode=='uniform' else 's',color=COLORS[mode],label=LABEL[mode])
                ax.set(xticks=GPUS,xlabel='GPUs',ylabel=label,title=f'{scene.title()} — {label}')
        legend(fig,axs)
        if fig.legends: fig.legends[0].set_bbox_to_anchor((.5,1.01))
        save(fig,out,f'scaling_{kind}')
    fig,axs=plt.subplots(1,len(scenes),figsize=(3.6*len(scenes),3.5),squeeze=False,layout='constrained')
    fig.suptitle('Training GPU-hour cost',y=1.10,fontsize=14)
    for ax,scene in zip(axs.flat,scenes):
        for mode,g in d[d.scene==scene].groupby('mode'):
            ax.plot(g.gpus,g.training_gpu_hours,marker='o' if mode=='uniform' else 's',color=COLORS[mode],label=LABEL[mode])
        ax.set(xticks=GPUS,xlabel='GPUs',ylabel='GPU-hours',title=scene.title())
    legend(fig,axs)
    if fig.legends: fig.legends[0].set_bbox_to_anchor((.5,1.04))
    save(fig,out,'training_gpu_cost')


def final_quality(s,out):
    d=s[s.complete]
    for scene,sub in d.groupby('scene'):
        fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
        fig.suptitle(f'{scene.title()} — Final held-out quality',y=1.075,fontsize=14)
        for i,model in enumerate(MODELS):
            for j,k in enumerate(METRICS):
                ax=axs[i,j]
                for mode,g in sub.groupby('mode'):
                    g=g.sort_values('gpus'); ax.plot(g.gpus,g[f'{model}_{k}'],color=COLORS[mode],marker='o' if mode=='uniform' else 's',label=LABEL[mode])
                ax.set(xticks=GPUS,xlabel='GPUs',ylabel=LABEL[k],title=f'{LABEL[model]} — {k.upper()}')
        legend(fig,axs)
        if fig.legends: fig.legends[0].set_bbox_to_anchor((.5,1.02))
        save(fig,out,f'{scene}_final_quality')


def delta_plots(p,out):
    if p.empty: return
    scenes=sorted(p.scene.unique()); x=np.arange(len(scenes)); width=.23
    fig,axs=plt.subplots(2,3,figsize=(12,6.3),layout='constrained')
    fig.suptitle('Adaptive versus uniform — Final quality improvement',y=1.07,fontsize=14)
    for i,model in enumerate(MODELS):
        for j,k in enumerate(METRICS):
            ax=axs[i,j]; col=f'{model}_{k}_improvement'
            for n,gpu in enumerate(GPUS):
                vals=p[p.gpus==gpu].set_index('scene')[col].reindex(scenes)
                ax.bar(x+(n-1)*width,vals,width,label=f'{gpu} GPU',color=['#B4C7DA','#507BA4','#24496D'][n],edgecolor='.2',linewidth=.4)
            ax.axhline(0,color='.3',lw=.8); ax.set(xticks=x,xticklabels=[s.title() for s in scenes],ylabel=f'Δ {k.upper()}' + (' (dB)' if k=='psnr' else ''),title=LABEL[model]+' — '+k.upper())
    legend(fig,axs)
    if fig.legends: fig.legends[0].set_bbox_to_anchor((.5,1.02))
    fig.text(.5,-.02,'Positive values favor adaptive; LPIPS is uniform minus adaptive. No uncertainty estimates from single runs.',ha='center',fontsize=9)
    save(fig,out,'adaptive_quality_improvement')
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    fig.suptitle('Adaptive versus uniform — Runtime ratio',y=1.10,fontsize=14)
    for ax,kind in zip(axs,('training','wall')):
        for n,gpu in enumerate(GPUS):
            vals=p[p.gpus==gpu].set_index('scene')[kind+'_adaptive_vs_uniform_speedup'].reindex(scenes)
            ax.bar(x+(n-1)*width,vals,width,label=f'{gpu} GPU',color=['#B4C7DA','#507BA4','#24496D'][n],edgecolor='.2',linewidth=.4)
        ax.axhline(1,color='.3',ls='--',lw=1); ax.set(xticks=x,xticklabels=[s.title() for s in scenes],ylabel='Uniform time / adaptive time (×)',title='Training-only' if kind=='training' else 'End-to-end')
    legend(fig,axs)
    if fig.legends: fig.legends[0].set_bbox_to_anchor((.5,1.04))
    save(fig,out,'adaptive_runtime_ratio')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    ap.add_argument('--out',type=Path,default=None)
    ap.add_argument('--steps',type=int,default=30000)
    ap.add_argument('--smooth',type=int,default=10,help='Trailing moving average in logged observations, not iterations (1 disables)')
    args=ap.parse_args(); root=args.results.resolve()
    if not root.is_dir(): ap.error(f'results directory not found: {root}')
    if args.smooth<1 or args.steps<1: ap.error('steps and smooth must be positive')
    out=(args.out or root.parent/'analysis_output').resolve(); plots=out/'figures'; tables=out/'tables'; plots.mkdir(parents=True,exist_ok=True); tables.mkdir(parents=True,exist_ok=True)
    s,c,e,v,issues=load(root,args.steps); s=add_scaling(s,args.steps); p=paired(s)
    # Check final held-out view IDs, not just counts, for fair comparisons.
    if not v.empty and 'view' in v:
        for (scene,model),g in v[v.step==args.steps].groupby(['scene','model']):
            sets=[(key,tuple(sorted(set(q.view)))) for key,q in g.groupby(['mode','gpus'])]
            if sets and any(ids!=sets[0][1] for _,ids in sets): issues.append(f'FINAL VIEW MISMATCH: {scene}/{model}; quality comparisons may not be matched')
    for scene in sorted(s.scene.unique()):
        for mode in MODES:
            for gpu in GPUS:
                if not ((s.scene==scene)&(s['mode']==mode)&(s.gpus==gpu)&s.complete).any(): issues.append(f'MISSING/INCOMPLETE: {scene}/{mode}/{gpu} GPU')
    for name,df in [('run_summary',s),('adaptive_vs_uniform',p),('training_curves',c),('evaluation_curves',e),('per_view_metrics',v)]:
        df.to_csv(tables/(name+'.csv'),index=False,float_format='%.8g')
    (out/'diagnostics.txt').write_text('\n'.join(issues)+'\n' if issues else 'No detected issues.\n')
    training_plots(c,plots,args.smooth); quality_curves(e,c,plots,args.steps); scaling_plots(s,plots); final_quality(s,plots); delta_plots(p,plots)
    notes=f'''Analysis of V2 experiments at {args.steps:,} iterations\n\nDiscovered {len(s)} runs; {int(s.complete.sum())} have final training rows and PSNR/SSIM for both models.\nTraining time = final elapsed_s (synchronized critical-path steps, excluding evaluation/checkpoints and some bookkeeping).\nEnd-to-end time = Bash real time of training command, including initialization/evaluation/checkpoints; excludes queue wait and shell setup. Missing times remain blank.\nScaling speedup = T(1 GPU)/T(p GPUs), separately for scene, mode and timing basis. Efficiency = speedup/p × 100.\nAdaptive versus uniform speedup = T_uniform/T_adaptive at matching scene/GPU count. Above 1 favors adaptive.\nQuality improvement = adaptive minus uniform for PSNR/SSIM; uniform minus adaptive for LPIPS.\nGPU-hours = time in hours × GPUs; not actual NERSC billing.\nLoss curves show raw traces and a trailing {args.smooth}-observation moving average. GS logged value is L1, not total DSSIM objective; NeRF MSE is leader rank's sampled loss, not global or held-out MSE.\nFinal metrics use JSON means. Intermediate evaluations may use fewer views than final; open markers denote differing counts.\nSingle run per configuration: no fabricated confidence intervals, no significance claims.\nInspect diagnostics.txt for missing runs, config differences and view mismatches before making claims.\n'''
    (out/'methodology.txt').write_text(notes)
    cols=['scene','mode','gpus','complete','training_s','wall_s','training_speedup','wall_speedup','gs_psnr','nerf_psnr']
    print(s[cols].to_string(index=False,float_format=lambda x:f'{x:.3f}')); print(f'\nSaved figures and tables to {out}\nDiagnostics: {len(issues)} notices')

if __name__=='__main__': main()
