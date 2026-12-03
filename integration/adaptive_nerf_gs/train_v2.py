        if gs is not None: gs.load_state_dict(ck['gs']); go.load_state_dict(ck['go'])
        torch.set_rng_state(ck['cpu_rng'].cpu()); torch.cuda.set_rng_state(ck['gpu_rng'].cpu(),device)
    else: torch.manual_seed(a.seed+rank)
    if world>1: dist.barrier()
    rng=np.random.default_rng(a.seed); views=rng.integers(len(train),size=a.steps); t0=time.perf_counter(); elapsed0=t0; last_log=start; train_seconds=0.; interval_seconds=0.; priority_cache={}; pending=[]
    if a.resume:
        priority_cache=ck.get('priority_cache',{}); pending=ck.get('pending',[]); train_seconds=ck.get('train_seconds',0.)
        priority_cache={k:v.cpu() for k,v in priority_cache.items()}; pending=[v.cpu() for v in pending]
    def sync():
        torch.cuda.synchronize();
        if world>1: dist.barrier()
    for step in range(start+1,a.steps+1):
        step_start=time.perf_counter()
        i=int(views[step-1]); im,mask,K,pose=train.get(i,device); h,w=mask.shape; coupled=a.mode in ('uniform','adaptive') and step>a.warmup
        # Only on exchange steps communicate full-resolution maps; normal iterations run branches concurrently.
        exchange=coupled and step%a.exchange==0; feedback=torch.zeros((3,h,w),device=device); candidates=torch.zeros((a.grow_count,7),device=device)
        gl=nl=float('nan'); growth=(0,0,0)
        if nerf_role:
            for pg in fo.param_groups: pg['lr']=a.nerf_lr*(.1**(step/a.steps))
        if gs_role:
            gs.current_degree=min(a.sh_degree,step//a.sh_interval)
            for pg in go.param_groups:
                if pg['name']=='means': pg['lr']=pg['initial_lr']*(.01**(step/a.steps))
            go.zero_grad(set_to_none=True); rgb,depth,alpha=gs.render(K,pose,h,w); residual=(rgb-im).abs().mean(-1); l1=residual[mask].mean(); loss=(1-a.ssim_weight)*l1+a.ssim_weight*masked_ssim_loss(rgb,im,mask); loss.backward(); gs.accumulate(h,w) if step<=a.grow_stop else None; gs.render_info=None; go.step(); gl=float(l1.detach())
            if exchange: feedback=torch.stack([residual.detach(),depth.detach(),alpha.detach()])
        if exchange and world>1: dist.broadcast(feedback,src=0)
        if exchange and nerf_role:
            priority_cache[i]=((feedback[0]+.25*(1-feedback[2])).detach().cpu(),step)
        if nerf_role:
            # Same global ray count across GPU counts; distributed workers get disjoint RNG streams.
            count=a.rays//len(nranks)+(nranks.index(rank)<a.rays%len(nranks))
            priority=priority_cache[i][0].to(device) if i in priority_cache and step-priority_cache[i][1]<=a.feedback_ttl else torch.zeros_like(mask,dtype=torch.float32)
            y,x=sample(mask,priority,count,a.adaptive_fraction if coupled and a.mode=='adaptive' else 0.)
            o,d=rays(K,pose,y,x); fo.zero_grad(set_to_none=True); rgb,dep,op,surface,conf=render_nerf(field,o,d,a,True)
            loss=F.mse_loss(rgb,im[y,x]); loss.backward()
            if group is not None:
                for p in field.parameters():
                    if p.grad is not None: p.grad.mul_(count/a.rays); dist.all_reduce(p.grad,group=group)
            fo.step(); nl=float(loss.detach())
            if exchange:
                with torch.no_grad():
                    # Teacher uses post-update estimates. Only training views supply feedback.
                    rgb,dep,op,surface,conf=render_nerf(field,o,d,a,False); score=(feedback[0,y,x]+.25*(1-feedback[2,y,x]))*conf
                    teacher_error=(rgb-im[y,x]).abs().mean(-1); score=score*torch.exp(-teacher_error/.15)*(conf>=a.confidence)*(op>.7); n=min(len(score),a.grow_count); ids=score.topk(n).indices
                    xyz=o[ids]+d[ids]*surface[ids,None]; _,surface_rgb=field(xyz,d[ids]); candidates[:n]=torch.cat([xyz,surface_rgb,score[ids,None]],-1)
        if exchange and nerf_role and group is not None:
            gathered=[torch.empty_like(candidates) for _ in nranks]; dist.all_gather(gathered,candidates,group=group)
            merged=torch.cat(gathered); candidates=merged[merged[:,6].topk(a.grow_count).indices].contiguous()
        if exchange and world>1: dist.broadcast(candidates,src=leader)
        if gs_role and exchange and step<=a.grow_stop: pending.append(candidates.detach().cpu())
        if gs_role and a.warmup<step<=a.grow_stop and step%a.grow_every==0:
            pool=torch.cat(pending).to(device) if pending else candidates; growth=gs.update(pool,go,a); pending.clear()
        if gs_role and a.opacity_reset>0 and a.warmup<step<a.grow_stop and step%a.opacity_reset==0:
            with torch.no_grad():
                ids=gs.active.nonzero().flatten(); changed=ids[gs.logit[ids,0]>math.log(.1/.9)]
                gs.logit[changed]=math.log(.1/.9)
                for v in go.state.get(gs.logit,{}).values():
                    if torch.is_tensor(v) and v.shape==gs.logit.shape: v[changed]=0
        if (gs_role and not math.isfinite(gl)) or (nerf_role and not math.isfinite(nl)): raise FloatingPointError(f'Nonfinite loss at step {step}, rank {rank}')
        # Synchronize per step for reliable critical-path timing (same in every mode).
        sync(); duration=time.perf_counter()-step_start; train_seconds+=duration; interval_seconds+=duration
        if step%a.log_every==0 or step==1:
            now=time.perf_counter(); vals=torch.tensor([gl if gs_role else 0.,nl if rank==leader else 0.],device=device)
            if world>1: dist.all_reduce(vals)
            if rank==0:
                row=[step,train_seconds,interval_seconds/max(1,step-last_log),*vals.tolist(),int(gs.active.sum()) if gs else 0,*growth]
                path=a.out/'train.csv'; new=not path.exists()
                with path.open('a') as f:
                    wr=csv.writer(f);
                    if new: wr.writerow(['step','elapsed_s','approx_step_s','gs_l1','nerf_mse','gaussians','nerf_added','cloned','pruned'])
                    wr.writerow(row)
                print(row,flush=True)
            t0=time.perf_counter(); last_log=step; interval_seconds=0.
        if step%a.eval_every==0 or step==a.steps:
            sync()
            if gs_role: evaluate(gs,None,test,a,device,step,'gs')
            if gs_role and a.eval_train_views:
                import copy
                ta=copy.copy(a); ta.eval_views=a.eval_train_views; evaluate(gs,None,train,ta,device,step,'gs_train')
            if nerf_role and rank==leader: evaluate(None,field,test,a,device,step,'nerf')
            if nerf_role and rank==leader and a.eval_train_views:
                import copy
                ta=copy.copy(a); ta.eval_views=a.eval_train_views; evaluate(None,field,train,ta,device,step,'nerf_train')
            sync(); t0=time.perf_counter()
        if step%a.save_every==0 or step==a.steps:
            folder=a.out/f'checkpoint_{step}'; folder.mkdir(exist_ok=True,parents=True)
            ck={'step':step,'world':world,'mode':a.mode,'cpu_rng':torch.get_rng_state(),'gpu_rng':torch.cuda.get_rng_state(device),'priority_cache':priority_cache,'pending':pending,'train_seconds':train_seconds}
            if gs_role: ck.update(gs=gs.state_dict(),go=go.state_dict())
            if nerf_role: ck.update(field=field.state_dict(),fo=fo.state_dict())
            torch.save(ck,folder/f'rank{rank}.pt'); sync(); t0=time.perf_counter()
    if world>1: dist.destroy_process_group()

@torch.no_grad()
def evaluate(gs,field,scene,a,device,step,label):
    from PIL import Image
    from skimage.metrics import structural_similarity
    rows=[]; folder=a.out/f'eval_{step}'/label; folder.mkdir(parents=True,exist_ok=True)
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        lp=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).to(device)
    except Exception as e: print('LPIPS unavailable:',e,flush=True); lp=None
    indices=np.linspace(0,len(scene)-1,min(a.eval_views,len(scene)),dtype=int) if a.eval_views and not (a.full_final_eval and step==a.steps and not label.endswith('_train')) else range(len(scene))
    for j,i in enumerate(indices):
        i=int(i)
        im,mask,K,pose=scene.get(i,device); h,w=mask.shape
        if gs is not None: rgb,_,_=gs.render(K,pose,h,w)
        else:
            y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij'); o,d=rays(K,pose,y.flatten(),x.flatten()); rgb=torch.cat([render_nerf(field,oo,dd,a,False)[0] for oo,dd in zip(o.split(a.eval_chunk),d.split(a.eval_chunk))]).reshape(h,w,3)
        rgb=rgb.clamp(0,1); mse=(rgb[mask]-im[mask]).square().mean().clamp_min(1e-12); pred=torch.where(mask[...,None],rgb,im); v=pred.cpu().numpy(); gt=im.cpu().numpy()
        s=structural_similarity(v,gt,data_range=1.,channel_axis=-1); l=float(lp(pred.permute(2,0,1)[None],im.permute(2,0,1)[None])) if lp else None
        if lp: lp.reset()
        rows.append({'view':i,'psnr':float(-10*torch.log10(mse)),'ssim':float(s),'lpips':l});
        if j<4:
            Image.fromarray((v*255).astype(np.uint8)).save(folder/f'{i:03d}.png')
            Image.fromarray((gt*255).astype(np.uint8)).save(folder/f'{i:03d}_gt.png')
    summary={k:float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None for k in ('psnr','ssim','lpips')}; (folder/'metrics.json').write_text(json.dumps({'mean':summary,'views':rows},indent=2)); print(label,step,summary,flush=True)

if __name__=='__main__': main()
