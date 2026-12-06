"""Single-GPU research implementation of Fang et al. (arXiv:2507.23374v1).
Requires sibling train_v2.py. See V3_README.md for approximations.
"""
import argparse, csv, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from train_v2 import Scene, Field, contract, rays, spacing, unspacing, masked_ssim_loss, evaluate


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    for k,v in dict(steps=30000,pretrain_epochs=10,pretrain_steps=0,pretrain_rays=8192,rays=4096,initial=1000000,capacity=5000000,hash_levels=16,hash_log2_size=17,width=128,frequencies=10,proposal=64,samples=64,downscale=4,seed=42,decode_chunk=32768,eval_chunk=1024,eval_views=4,eval_every=5000,save_every=5000,log_every=100,grow_every=100,grow_start=500,grow_stop=15000,grow_count=16384,nerf_add=200).items(): p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(near=.05,far=20.,nerf_lr=.001,gs_lr=.001,pos_lr=.00016,edge_fraction=.8,voxel=.01,grow_grad=.0002,prune_opacity=.005,split_scale=.01,max_scale=.1,point_alpha=.01).items(): p.add_argument('--'+k.replace('_','-'),type=float,default=v)
    p.add_argument('--full-final-eval',action='store_true'); p.add_argument('--encoding',default='torchhash',choices=['torchhash'])
    return p.parse_args()


def render(field,o,d,a,training=True):
    # Hierarchical samples, with per-sample opacity retained for Eq. 9.
    n=len(o); dev=o.device
    bounds=spacing(torch.tensor([a.near,a.far],device=dev)); edges=unspacing(torch.linspace(0,1,a.proposal+1,device=dev)*(bounds[1]-bounds[0])+bounds[0]).expand(n,-1)
    def sample_cells(e):
        u=torch.rand_like(e[:,:-1]) if training else .5
        return e[:,:-1]+u*(e[:,1:]-e[:,:-1])
    def integrate(t,e):
        xyz=o[:,None]+d[:,None]*t[...,None]; sig,col=field(xyz,d[:,None].expand_as(xyz)); delta=(e[:,1:]-e[:,:-1])*d.norm(dim=-1,keepdim=True)
        alpha=-torch.expm1(-sig*delta); w=alpha*torch.cumprod(torch.cat([torch.ones_like(alpha[:,:1]),1-alpha+1e-10],1),1)[:,:-1]
        return (w[...,None]*col).sum(1),w,alpha,xyz
    t=sample_cells(edges)
    with torch.no_grad():
        _,w,_,_=integrate(t,edges); pdf=w+1e-3; pdf=pdf/pdf.sum(1,keepdim=True); cdf=torch.cat([torch.zeros_like(pdf[:,:1]),pdf.cumsum(1)],1)
        u=(torch.arange(a.samples,device=dev)[None]+(torch.rand(n,a.samples,device=dev) if training else .5))/a.samples; u=u.expand(n,-1).contiguous()
        ix=torch.searchsorted(cdf.contiguous(),u,right=True).clamp(1,a.proposal)-1
        f=((u-cdf.gather(1,ix))/pdf.gather(1,ix)).clamp(0,1); fine=edges.gather(1,ix)+f*(edges.gather(1,ix+1)-edges.gather(1,ix)); t=torch.cat([t,fine],1).sort(1).values
        e=torch.cat([edges[:,:1],(t[:,1:]+t[:,:-1])/2,edges[:,-1:]],1)
    rgb,w,alpha,xyz=integrate(t,e); opacity=w.sum(1); med=(w.cumsum(1)<.5*opacity[:,None]).sum(1).clamp_max(t.shape[1]-1)
    z=t.gather(1,med[:,None]).squeeze(1); probs=w/opacity[:,None].clamp_min(1e-8); entropy=-(probs*probs.clamp_min(1e-8).log()).sum(1).mean()
    return rgb,z,opacity,entropy,alpha,xyz


def pixels(mask,n,weights=None):
    ids=mask.flatten().nonzero().flatten(); w=None if weights is None else weights.flatten()[ids].clamp_min(0)+1e-8
    ix=torch.randint(len(ids),(n,),device=mask.device) if w is None else torch.multinomial(w,n,replacement=True)
    return ids[ix]//mask.shape[1],ids[ix]%mask.shape[1]


def nerf_step(field,im,mask,K,pose,a,n):
    y,x=pixels(mask,n); o,d=rays(K,pose,y,x); rgb,_,_,ent,_,_=render(field,o,d,a)
    return (rgb-im[y,x]).abs().mean()+1e-4*ent


@torch.no_grad()
def initialize(field,scene,a,dev):
    # Allocate the same number of samples per image up to rounding.
    chunks=[]; nviews=len(scene); edge_total=round(a.initial*a.edge_fraction)
    for i in range(nviews):
        im,mask,K,pose=scene.get(i,dev); gray=im.mean(-1); edge=torch.zeros_like(gray); edge[:,1:]+=(gray[:,1:]-gray[:,:-1]).abs(); edge[1:]+=(gray[1:]-gray[:-1]).abs()
        ne=edge_total*(i+1)//nviews-edge_total*i//nviews; nr=(a.initial-edge_total)*(i+1)//nviews-(a.initial-edge_total)*i//nviews
        # Hard upper-quartile edge mask; weighted sampling within it.
        em=mask&(edge>=torch.quantile(edge[mask],.75)); em=em if em.any() else mask
        for m,n,wt in [(em,ne,edge),(mask,nr,None)]:
            if not n: continue
            y,x=pixels(m,n,wt)
            for yy,xx in zip(y.split(a.eval_chunk),x.split(a.eval_chunk)):
                o,d=rays(K,pose,yy,xx); _,z,op,_,_,_=render(field,o,d,a,False); chunks.append((o+d*z[:,None]).cpu())
    return torch.cat(chunks).to(dev)


class NeuralGS(nn.Module):
    def __init__(self,field,points,a):
        super().__init__(); self.field=field; self.a=a; n=len(points); self.register_buffer('anchors',points.clone()); self.dp=nn.Parameter(torch.zeros_like(points)); self.df=nn.Parameter(points.new_zeros(n,2*a.hash_levels))
        self.decoder=nn.Sequential(nn.Linear(3+2*a.hash_levels,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,56)).to(points.device)
        with torch.no_grad():
            self.decoder[-1].weight.mul_(.01); self.decoder[-1].bias.zero_(); self.decoder[-1].bias[0]=-2.; self.decoder[-1].bias[1:4]=math.log(a.voxel); self.decoder[-1].bias[4]=1
        self.register_buffer('grad_sum',points.new_zeros(n)); self.register_buffer('grad_count',points.new_zeros(n)); self.info=None
    def decode(self,p,df):
        f=self.field.enc(contract(p))+df; v=self.decoder(torch.cat([p,f],-1)); return v
    def attributes(self):
        p=self.anchors+self.dp; parts=[]
        for pp,ff in zip(p.split(self.a.decode_chunk),self.df.split(self.a.decode_chunk)):
            parts.append(checkpoint(self.decode,pp,ff,use_reentrant=False) if torch.is_grad_enabled() else self.decode(pp,ff))
        v=torch.cat(parts); return p,v[:,0].sigmoid(),v[:,1:4].clamp(-9,0).exp(),F.normalize(v[:,4:8],dim=-1),v[:,8:].reshape(-1,16,3)
    def render(self,K,pose,h,w):
        from gsplat import rasterization
        p,op,s,q,sh=self.attributes(); rgb,alpha,info=rasterization(p,q,s,op,sh,torch.linalg.inv(pose)[None],K[None],w,h,packed=True,sh_degree=3,render_mode='RGB+ED')
        if torch.is_grad_enabled():
            info['means2d'].retain_grad(); self.info=info; self.attrs=(p,op,s,q,sh)
        return rgb[0,:,:,:3],rgb[0,:,:,3],alpha[0,:,:,0]
    @torch.no_grad()
    def accumulate(self,h,w):
        g=self.info['means2d'].grad
        if g is not None:
            ids=self.info['gaussian_ids'].long(); v=(g*g.new_tensor([w/2,h/2])).norm(dim=-1); self.grad_sum.index_add_(0,ids,v); self.grad_count.index_add_(0,ids,torch.ones_like(v))
    @torch.no_grad()
    def grow(self,opt,candidates,step):
        # Dynamic residual arrays; preserve Adam state for retained rows.
        a=self.a; p,op,s,_,_=self.attributes(); keep=(op>=a.prune_opacity)&(s.amax(1)<=a.max_scale if step>3000 else torch.ones_like(op,dtype=torch.bool));
        if keep.sum()<100: keep[op.topk(min(100,len(op))).indices]=True
        ids=keep.nonzero().flatten(); score=self.grad_sum[ids]/self.grad_count[ids].clamp_min(1); eligible=ids[score>a.grow_grad]; room=max(0,a.capacity-len(ids)); n=min(len(eligible),a.grow_count,room)
        chosen=eligible[(self.grad_sum[eligible]/self.grad_count[eligible].clamp_min(1)).topk(n).indices] if n else ids[:0]
        # Copy features and perturb large primitives. Decoder determines new scales.
        child=p[chosen]+torch.randn_like(p[chosen])*s[chosen]*(s[chosen].amax(1,keepdim=True)>a.split_scale)*.5
        new=candidates[:0]; room-=n
        if len(candidates) and room>0:
            from scipy.spatial import cKDTree
            xyz=candidates.cpu().numpy(); dist=cKDTree(p[ids].cpu().numpy()).query(xyz)[0]; valid=np.flatnonzero(dist>a.voxel); seen=set(); selected=[]
            for j in valid:
                key=tuple(np.floor(xyz[j]/a.voxel).astype(np.int64))
                if key not in seen: seen.add(key); selected.append(j)
                if len(selected)>=min(a.nerf_add,room): break
            new=candidates[selected] if selected else candidates[:0]
        anchors=torch.cat([self.anchors[ids],child,new]); oldn=len(p); add=len(child)+len(new)
        for name,values in [('dp',torch.cat([self.dp[ids],torch.zeros_like(child),torch.zeros_like(new)])),('df',torch.cat([self.df[ids],self.df[chosen],self.df.new_zeros(len(new),self.df.shape[1])]))]:
            old=getattr(self,name); param=nn.Parameter(values); state=opt.state.pop(old,{})
            for k,v in list(state.items()):
                if torch.is_tensor(v) and v.shape==old.shape: state[k]=torch.cat([v[ids],v.new_zeros((add,*v.shape[1:]))])
            for group in opt.param_groups:
                group['params']=[param if x is old else x for x in group['params']]
            opt.state[param]=state; setattr(self,name,param)
        self.anchors=anchors; self.grad_sum=p.new_zeros(len(anchors)); self.grad_count=p.new_zeros(len(anchors)); return len(new),n,oldn-len(ids)


def gs_rays(gs,mask,K,pose,a):
    p,op,*_=gs.attrs; h,w=mask.shape
    with torch.no_grad():
        cam=(p.detach()-pose[:3,3])@pose[:3,:3]; z=cam[:,2]; x=(cam[:,0]/z.clamp_min(1e-6)*K[0,0]+K[0,2]-.5).round().long(); y=(cam[:,1]/z.clamp_min(1e-6)*K[1,1]+K[1,2]-.5).round().long(); ids=((z>0)&(x>=0)&(x<w)&(y>=0)&(y<h)).nonzero().flatten(); ids=ids[mask[y[ids],x[ids]]]
        if not len(ids):
            yy,xx=pixels(mask,a.rays); return yy,xx,None
        # Opacity-weighted choice of visible centers (frustum visibility approximation).
        chosen=ids[torch.multinomial(op.detach()[ids].clamp_min(1e-8),a.rays,replacement=True)]
        return y[chosen],x[chosen],chosen


def main():
    a=args()
    if int(os.environ.get('WORLD_SIZE','1'))!=1: raise RuntimeError('V3 currently supports one GPU only')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    if not 0<a.initial<=a.capacity or a.nerf_add<1 or a.grow_every<1 or a.log_every<1 or a.eval_every<1 or a.save_every<1 or a.eval_chunk<1 or a.decode_chunk<1 or a.steps<1 or a.rays<1 or a.pretrain_rays<1 or a.pretrain_epochs<1 or a.pretrain_steps<0: raise ValueError('Invalid population settings')
    dev=torch.device('cuda:0'); torch.manual_seed(a.seed); np.random.seed(a.seed); a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'config.json').exists(): raise FileExistsError(a.out)
    (a.out/'config.json').write_text(json.dumps(vars(a),default=str,indent=2)); train=Scene(a,'train'); test=Scene(a,'test'); field=Field(a).to(dev); fo=torch.optim.Adam(field.parameters(),lr=a.nerf_lr)
    # A full epoch is one pass over all valid image pixels in expectation, not unique rays.
    counts=[int(train.get(i,'cpu')[1].sum()) for i in range(len(train))]; batches=math.ceil(sum(counts)/a.pretrain_rays); pre=a.pretrain_steps or a.pretrain_epochs*batches
    print('Pretraining batches:',pre,'batches/epoch:',batches,flush=True); rng=np.random.default_rng(a.seed); prob=np.array(counts)/sum(counts); start=time.perf_counter()
    for step in range(1,pre+1):
        im,mask,K,pose=train.get(int(rng.choice(len(train),p=prob)),dev); fo.zero_grad(set_to_none=True)
        # Split ray batch to bound temporary hash-grid activations.
        total=0.
        for n in [min(a.eval_chunk,a.pretrain_rays-k) for k in range(0,a.pretrain_rays,a.eval_chunk)]:
            loss=nerf_step(field,im,mask,K,pose,a,n); (loss*n/a.pretrain_rays).backward(); total+=float(loss.detach())*n/a.pretrain_rays
        if not math.isfinite(total): raise FloatingPointError('pretraining loss')
        fo.step()
        if step==1 or step%a.log_every==0: print('pretrain',step,total,flush=True)
    torch.cuda.synchronize(); print('Pretraining seconds:',time.perf_counter()-start,flush=True); torch.save(field.state_dict(),a.out/'pretrained_nerf.pt')
    points=initialize(field,train,a,dev); gs=NeuralGS(field,points,a); opt=torch.optim.Adam([{'params':field.parameters(),'lr':a.nerf_lr},{'params':gs.decoder.parameters(),'lr':a.gs_lr},{'params':[gs.dp],'lr':a.pos_lr},{'params':[gs.df],'lr':a.gs_lr}]); elapsed=0.; interval=0.; last=0
    with (a.out/'train.csv').open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['step','elapsed_s','approx_step_s','gs_l1','nerf_l1','gaussians','nerf_added','cloned','pruned','joint_rgb','joint_opacity']); f.flush()
        for step in range(1,a.steps+1):
            t=time.perf_counter(); im,mask,K,pose=train.get(int(rng.integers(len(train))),dev); h,w=mask.shape; opt.zero_grad(set_to_none=True)
            rgb,_,alpha=gs.render(K,pose,h,w); p,op,s,*_=gs.attrs; gl=(rgb[mask]-im[mask]).abs().mean(); gs_loss=gl+.2*masked_ssim_loss(rgb,im,mask)+.001*s.prod(1).mean(); yy,xx,ids=gs_rays(gs,mask,K,pose,a); o,d=rays(K,pose,yy,xx)
            nr,_,no,ent,sa,xyz=render(field,o,d,a); nl=(nr-im[yy,xx]).abs().mean(); jr=(nr-rgb[yy,xx]).abs().mean()
            # Match local NeRF sample opacity to selected Gaussian opacity.
            if ids is not None:
                nearest=(xyz.detach()-p.detach()[ids,None]).square().sum(-1).argmin(1); jo=(sa.gather(1,nearest[:,None]).squeeze(1)-op[ids]).abs().mean()
            else: jo=nr.new_zeros(())
            loss=gs_loss+.1*(nl+1e-4*ent)+.05*jr+.001*jo+1e-4*gs.df.square().mean()+1e-4*gs.dp.square().mean()
            if not torch.isfinite(loss): raise FloatingPointError(f'nonfinite step {step}')
            loss.backward(); gs.accumulate(h,w); opt.step(); growth=(0,0,0)
            if a.grow_start<=step<=a.grow_stop and step%a.grow_every==0:
                with torch.no_grad():
                    scores=sa.detach().flatten(); ix=scores.topk(min(4096,len(scores))).indices; cand=xyz.detach().reshape(-1,3)[ix[scores[ix]>a.point_alpha]]
                gs.info=None; gs.attrs=None; growth=gs.grow(opt,cand,step)
            else: gs.info=None; gs.attrs=None
            torch.cuda.synchronize(); duration=time.perf_counter()-t; elapsed+=duration; interval+=duration
            if step==1 or step%a.log_every==0 or step==a.steps:
                row=[step,elapsed,interval/(step-last),float(gl.detach()),float(nl.detach()),len(gs.anchors),*growth,float(jr.detach()),float(jo.detach())]; wr.writerow(row); f.flush(); print(row,flush=True); last=step; interval=0.
            if step%a.eval_every==0 or step==a.steps:
                evaluate(gs,None,test,a,dev,step,'gs'); evaluate(None,field,test,a,dev,step,'nerf')
            if step%a.save_every==0 or step==a.steps:
                folder=a.out/f'checkpoint_{step}'; folder.mkdir(); torch.save({'model':gs.state_dict(),'optimizer':opt.state_dict(),'step':step},folder/'model.pt')
    print('EXPERIMENT COMPLETE',flush=True)

if __name__=='__main__': main()
