import unittest
from types import SimpleNamespace
import torch
from train import Field, rays, render_nerf, sample, contract
class Test(unittest.TestCase):
    def test_ray(self):
        K=torch.tensor([[2.,0.,.5],[0.,2.,.5],[0.,0.,1.]])
        o,d=rays(K,torch.eye(4),torch.tensor([0]),torch.tensor([0])); torch.testing.assert_close(d,torch.tensor([[0.,0.,1.]]))
    def test_sampling(self):
        torch.manual_seed(0); mask=torch.tensor([[True,True],[False,True]]); p=torch.tensor([[10.,0.],[100.,0.]])
        y,x=sample(mask,p,10000,.7); self.assertTrue(mask[y,x].all()); self.assertGreater(float(((y==0)&(x==0)).float().mean()),.75)
    def test_render(self):
        f=Field('fourier'); a=SimpleNamespace(near=.05,far=4.,proposal=8,samples=8)
        o=torch.zeros(16,3); d=torch.randn(16,3); rgb,depth,op,surface,conf=render_nerf(f,o,d,a,True); self.assertEqual(rgb.shape,(16,3)); self.assertTrue(torch.isfinite(rgb).all()); self.assertTrue((conf<=op+1e-6).all()); rgb.mean().backward(); self.assertTrue(all(p.grad is not None for p in f.parameters()))
    def test_contract(self):
        x=contract(torch.randn(100,3)*100); self.assertTrue(((x>=0)&(x<=1)).all())
if __name__=='__main__': unittest.main()
