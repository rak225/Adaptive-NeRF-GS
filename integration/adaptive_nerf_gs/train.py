import argparse, csv, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


def args():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['gs','uniform','adaptive','nerf'],default='adaptive')
    for name,val in [('steps',15000),('warmup',1000),('rays',4096),('samples',48),('proposal',64),('exchange',20),('grow-every',500),('grow-count',512),('capacity',250000),('initial',50000),('downscale',4),('seed',42),('eval-every',2500),('log-every',100),('save-every',2500)]: p.add_argument('--'+name,type=int,default=val)
    for name,val in [('near',0.05),('far',20.),('adaptive-fraction',.7),('confidence',.45),('voxel',.01),('prune-opacity',.01),('nerf-lr',.003),('gs-lr',.002)]: p.add_argument('--'+name,type=float,default=val)
    p.add_argument('--encoding',choices=['hash','fourier'],default='hash'); p.add_argument('--resume',type=Path)
    return p.parse_args()

class Scene:
    def __init__(self,a,split):
        from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
        from nerfstudio.data.datasets.base_dataset import InputDataset
        from nerfstudio.cameras.cameras import CameraType
        self.ds=InputDataset(ColmapDataParserConfig(data=a.data,colmap_path=__import__("pathlib").Path("sparse/0"),downscale_factor=a.downscale,eval_mode='interval',eval_interval=8,orientation_method='up',center_method='poses',load_3D_points=True).setup().get_dataparser_outputs(split=split))
        self.c=self.ds.cameras; self.cache={}
        if not torch.all(self.c.camera_type==CameraType.PERSPECTIVE.value): raise ValueError('Only perspective COLMAP cameras supported')
    def __len__(self): return len(self.ds)
    def get(self,i,device):
        import cv2
        if i not in self.cache:
            c=self.c; image=self.ds.get_image_float32(i).numpy(); h,w=image.shape[:2]
            K=np.array([[float(c.fx[i]),0,float(c.cx[i])],[0,float(c.fy[i]),float(c.cy[i])],[0,0,1]],np.float32)
            # Nerfstudio uses pixel centers at .5; OpenCV uses integer centers.
            if c.distortion_params is not None:
                k1,k2,k3,k4,p1,p2=c.distortion_params[i].tolist()
                if abs(k4)>1e-8: raise ValueError('Unsupported fourth radial distortion coefficient')
                if max(map(abs,[k1,k2,k3,p1,p2]))>1e-8:
                    kc=K.copy(); kc[:2,2]-=.5
                    image=cv2.undistort(image,kc,np.array([k1,k2,p1,p2,k3]),None,kc)
                    mask=cv2.undistort(np.ones((h,w),np.float32),kc,np.array([k1,k2,p1,p2,k3]),None,kc)>.999
                else: mask=np.ones((h,w),bool)
            else: mask=np.ones((h,w),bool)
            pose=torch.eye(4); pose[:3]=c.camera_to_worlds[i]; pose[:3,1:3]*=-1 # OpenGL -> OpenCV
            if not mask.any(): raise ValueError('No valid undistorted pixels')
            self.cache[i]=(torch.from_numpy(image.copy()),torch.from_numpy(mask),torch.from_numpy(K),pose)
        return tuple(x.to(device) for x in self.cache[i])
    def points(self):
        m=self.ds.metadata
        return m['points3D_xyz'].float(),m['points3D_rgb'].float()/255


def rays(K,pose,y,x):
    d=torch.stack([(x+.5-K[0,2])/K[0,0],(y+.5-K[1,2])/K[1,1],torch.ones_like(x)],-1).float()
    return pose[:3,3].expand_as(d), d@pose[:3,:3].T


def contract(x):
    r=x.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    return (torch.where(r>1,(2-1/r)*x/r,x)+2)/4

class Field(nn.Module):
    def __init__(self,encoding):
        super().__init__(); self.encoding=encoding
        if encoding=='hash':
            import tinycudann as tcnn
            self.enc=tcnn.Encoding(3,{'otype':'HashGrid','n_levels':16,'n_features_per_level':2,'log2_hashmap_size':19,'base_resolution':16,'per_level_scale':math.exp(math.log(2048/16)/15)})
            n=self.enc.n_output_dims
        else: n=39
        self.geo=nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,33))
        self.color=nn.Sequential(nn.Linear(36,64),nn.ReLU(),nn.Linear(64,3))
    def forward(self,x,d):
        shape=x.shape[:-1]; x=contract(x).reshape(-1,3)
        if self.encoding=='hash': e=self.enc(x.contiguous()).float()
        else:
            v=x[...,None]*2**torch.arange(6,device=x.device)*math.pi
            e=torch.cat([x,v.sin().flatten(1),v.cos().flatten(1)],-1)
        g=self.geo(e); direction=F.normalize(d,dim=-1).reshape(-1,3)
        return F.softplus(g[:,0]-1).reshape(shape),self.color(torch.cat([g[:,1:],direction,torch.ones_like(direction[:,:1])],-1)).sigmoid().reshape(*shape,3)


def integrate(field,o,d,t,far):
    pts=o[:,None]+d[:,None]*t[...,None]
    sigma,rgb=field(pts,d[:,None].expand_as(pts))
    delta=torch.cat([t[:,1:]-t[:,:-1],far-t[:,-1:]],-1)*d.norm(dim=-1,keepdim=True)
    alpha=-torch.expm1(-sigma*delta.clamp_min(0)); weights=alpha*torch.cumprod(torch.cat([torch.ones_like(alpha[:,:1]),1-alpha+1e-10],-1),-1)[:,:-1]
    opacity=weights.sum(-1); depth=(weights*t).sum(-1)/opacity.clamp_min(1e-6)
    return (weights[...,None]*rgb).sum(-2),depth,opacity,weights


def render_nerf(field,o,d,a,training):
    n=len(o); edges=torch.linspace(0,1,a.proposal+1,device=o.device)
    edges=1/(1/a.near*(1-edges)+1/a.far*edges)
    u=torch.rand(n,a.proposal,device=o.device) if training else torch.full((n,a.proposal),.5,device=o.device)
    t=edges[:-1]+u*(edges[1:]-edges[:-1]); far=torch.full((n,1),a.far,device=o.device)
    with torch.no_grad():
        _,_,_,w=integrate(field,o,d,t,far)
        pdf=w+1e-4; pdf/=pdf.sum(-1,keepdim=True); cdf=torch.cat([torch.zeros_like(pdf[:,:1]),pdf.cumsum(-1)],-1)
        u=(torch.arange(a.samples,device=o.device)[None]+(torch.rand(n,a.samples,device=o.device) if training else .5))/a.samples
        u = u.expand(cdf.shape[0], -1).contiguous()
        ix=torch.searchsorted(cdf.contiguous(),u.contiguous(),right=True).clamp(1,a.proposal)-1
        frac=(u-cdf.gather(1,ix))/pdf.gather(1,ix).clamp_min(1e-8)
        fine=edges[ix]+frac*(edges[ix+1]-edges[ix]); t=torch.cat([t,fine],-1).sort(-1).values
    rgb,depth,opacity,w=integrate(field,o,d,t,far)
    peak=w.argmax(-1,keepdim=True); surface=t.gather(1,peak).squeeze(-1)
    # confidence: termination mass near a single surface, not opacity alone
    local=(w*((t-surface[:,None]).abs() < (.05*surface[:,None]+.01))).sum(-1)
    return rgb,depth,opacity,surface,local

class Gaussians(nn.Module):
    def __init__(self,xyz,rgb,a,device):
        super().__init__(); from scipy.spatial import cKDTree
        n=min(a.initial,len(xyz),a.capacity); ix=torch.randperm(len(xyz))[:n]; xyz=xyz[ix].to(device); rgb=rgb[ix].to(device)
        if n<2: raise ValueError('Need at least two COLMAP points')
        scale=torch.tensor(cKDTree(xyz.cpu().numpy()).query(xyz.cpu().numpy(),k=2)[0][:,1],device=device,dtype=torch.float32).clamp(.001,.1)
        self.register_buffer('active',torch.zeros(a.capacity,dtype=torch.bool,device=device)); self.active[:n]=True
        for name,k in [('means',3),('logscale',3),('quats',4),('logit',1),('color',3)]: setattr(self,name,nn.Parameter(torch.zeros(a.capacity,k,device=device)))
        with torch.no_grad():
            self.means[:n]=xyz; self.logscale[:n]=scale[:,None].log(); self.quats[:,0]=1; self.logit[:n]=-2; self.color[:n]=torch.logit(rgb.clamp(.001,.999))
    def render(self,K,pose,h,w):
        from gsplat import rasterization
        i=self.active.nonzero().flatten()
        rgb,alpha,_=rasterization(self.means[i],F.normalize(self.quats[i],dim=-1),self.logscale[i].clamp(-9,0).exp(),self.logit[i,0].sigmoid(),self.color[i].sigmoid(),torch.linalg.inv(pose)[None],K[None],w,h,render_mode='RGB+ED',packed=True)
        return rgb[0,:,:,:3],rgb[0,:,:,3],alpha[0,:,:,0]
    @torch.no_grad()
    def update(self,candidates,opt,a):
        from scipy.spatial import cKDTree
        active=self.active.nonzero().flatten(); prune=active[self.logit[active,0].sigmoid()<a.prune_opacity]; prune=prune[:max(0,len(active)-100)]
        self.active[prune]=False; active=self.active.nonzero().flatten()
        # baseline growth: high world-position gradient, with local perturbation
        grad=self.means.grad[active].norm(dim=-1) if self.means.grad is not None else torch.zeros(len(active),device=active.device)
        budget=a.grow_count//2 if (candidates[:,6]>0).any() else a.grow_count
        n=min(budget,int((grad>0).sum()),int((~self.active).sum())); clones=active[grad.topk(n).indices] if n else active[:0]
        free=(~self.active).nonzero().flatten()[:n]
        for p in self.parameters(): p[free]=p[clones]
        self.means[free]+=torch.randn_like(self.means[free])*self.logscale[free].exp()*.3; self.logscale[free]-=.35; self.logit[free]-=.7; self.active[free]=True
        # NeRF-driven insertion, only where no existing primitive is nearby
        cand=candidates[torch.isfinite(candidates).all(-1)&(candidates[:,6]>0)]
        if len(cand):
            cand=cand[cand[:,6].argsort(descending=True)]; xyz=cand[:,:3].cpu().numpy(); existing=self.means[self.active].cpu().numpy()
            distance=cKDTree(existing).query(xyz,k=1)[0]; keep=np.flatnonzero(distance>a.voxel)
            seen=set(); selected=[]
            for j in keep:
                key=tuple(np.floor(xyz[j]/a.voxel).astype(np.int64))
                if key not in seen: seen.add(key); selected.append(j)
            n2=min(len(selected),a.grow_count-len(free),int((~self.active).sum())); new=(~self.active).nonzero().flatten()[:n2]; c=cand[selected[:n2]]
            self.means[new]=c[:,:3]; self.color[new]=torch.logit(c[:,3:6].clamp(.001,.999)); self.logscale[new]=math.log(a.voxel); self.quats[new]=0; self.quats[new,0]=1; self.logit[new]=-2; self.active[new]=True
        else: new=free[:0]
        reset=torch.cat([prune,free,new])
        for p in self.parameters():
            for v in opt.state.get(p,{}).values():
                if torch.is_tensor(v) and v.shape==p.shape: v[reset]=0
        return len(new),len(free),len(prune)


def sample(mask,priority,n,fraction):
    valid=mask.flatten().float(); base=valid/valid.sum().clamp_min(1)
    p=priority.flatten().clamp_min(0)*valid; p=p/p.sum() if p.sum()>0 else base
    idx=torch.multinomial((1-fraction)*base+fraction*p,n,replacement=True)
    return idx//mask.shape[1],idx%mask.shape[1]


def main():
    a=args(); rank=int(os.environ.get('RANK',0)); world=int(os.environ.get('WORLD_SIZE',1)); local=int(os.environ.get('LOCAL_RANK',0))
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.cuda.set_device(local); device=torch.device('cuda',local)
    if world>1: dist.init_process_group('nccl')
    if world>1 and a.mode=='gs': raise ValueError('GS baseline uses one GPU')
    if not (0<a.near<a.far and a.rays>=world and 0<=a.adaptive_fraction<1 and a.grow_every%a.exchange==0): raise ValueError('Invalid bounds, rays, adaptive fraction or exchange/growth intervals')
    gs_role=rank==0 and a.mode!='nerf'; nerf_role=(world==1 or rank>0 or a.mode=='nerf') and a.mode!='gs'; leader=0 if world==1 or a.mode=='nerf' else 1
    nranks=list(range(0 if a.mode=='nerf' else 1,world)) if world>1 else [0]
    group=dist.new_group(nranks) if world>1 and len(nranks)>1 else None
    torch.manual_seed(a.seed); np.random.seed(a.seed); train=Scene(a,'train'); test=Scene(a,'test') if rank==0 or rank==leader else None
    if rank==0: a.out.mkdir(parents=True,exist_ok=True); (a.out/'config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    field=Field(a.encoding).to(device) if nerf_role else None; fo=torch.optim.Adam(field.parameters(),lr=a.nerf_lr) if nerf_role else None
    if nerf_role and group is not None:
        for p in field.parameters(): dist.broadcast(p.data,src=leader,group=group)
    gs=Gaussians(*train.points(),a,device) if gs_role else None; go=torch.optim.Adam(gs.parameters(),lr=a.gs_lr) if gs_role else None
    start=0
    if a.resume:
        ck=torch.load(a.resume/f'rank{rank}.pt',map_location=device,weights_only=False); start=ck['step'];
        if ck.get('world')!=world or ck.get('mode')!=a.mode: raise ValueError('Resume requires identical world size and mode')
        if field is not None: field.load_state_dict(ck['field']); fo.load_state_dict(ck['fo'])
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
        if gs_role:
            go.zero_grad(set_to_none=True); rgb,depth,alpha=gs.render(K,pose,h,w); residual=(rgb-im).abs().mean(-1); loss=residual[mask].mean(); loss.backward(); go.step(); gl=float(loss.detach())
            if exchange: feedback=torch.stack([residual.detach(),depth.detach(),alpha.detach()])
        if exchange and world>1: dist.broadcast(feedback,src=0)
        if exchange and nerf_role:
            priority_cache[i]=(feedback[0]+.25*(1-feedback[2])).detach().cpu()
        if nerf_role:
            # Same global ray count across GPU counts; distributed workers get disjoint RNG streams.
            count=a.rays//len(nranks)+(nranks.index(rank)<a.rays%len(nranks))
            priority=priority_cache[i].to(device) if i in priority_cache else torch.zeros_like(mask,dtype=torch.float32)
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
                    score=score*(conf>=a.confidence)*(op>.7); n=min(len(score),a.grow_count); ids=score.topk(n).indices
                    candidates[:n]=torch.cat([o[ids]+d[ids]*surface[ids,None],rgb[ids],score[ids,None]],-1)
        if exchange and nerf_role and group is not None:
            gathered=[torch.empty_like(candidates) for _ in nranks]; dist.all_gather(gathered,candidates,group=group)
            merged=torch.cat(gathered); candidates=merged[merged[:,6].topk(a.grow_count).indices].contiguous()
        if exchange and world>1: dist.broadcast(candidates,src=leader)
        if gs_role and exchange: pending.append(candidates.detach().cpu())
        if gs_role and step>a.warmup and step%a.grow_every==0:
            pool=torch.cat(pending).to(device) if pending else candidates; growth=gs.update(pool,go,a); pending.clear()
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
            if nerf_role and rank==leader: evaluate(None,field,test,a,device,step,'nerf')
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
    for i in range(len(scene)):
        im,mask,K,pose=scene.get(i,device); h,w=mask.shape
        if gs is not None: rgb,_,_=gs.render(K,pose,h,w)
        else:
            y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij'); o,d=rays(K,pose,y.flatten(),x.flatten()); rgb=torch.cat([render_nerf(field,oo,dd,a,False)[0] for oo,dd in zip(o.split(2048),d.split(2048))]).reshape(h,w,3)
        rgb=rgb.clamp(0,1); mse=(rgb[mask]-im[mask]).square().mean().clamp_min(1e-12); pred=torch.where(mask[...,None],rgb,im); v=pred.cpu().numpy(); gt=im.cpu().numpy()
        s=structural_similarity(v,gt,data_range=1.,channel_axis=-1); l=float(lp(pred.permute(2,0,1)[None],im.permute(2,0,1)[None])) if lp else None
        if lp: lp.reset()
        rows.append({'view':i,'psnr':float(-10*torch.log10(mse)),'ssim':float(s),'lpips':l});
        if i<4: Image.fromarray((v*255).astype(np.uint8)).save(folder/f'{i:03d}.png')
    summary={k:float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None for k in ('psnr','ssim','lpips')}; (folder/'metrics.json').write_text(json.dumps({'mean':summary,'views':rows},indent=2)); print(label,step,summary,flush=True)

if __name__=='__main__': main()
