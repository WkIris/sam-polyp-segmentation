"""Fast CPU regression tests for the additional protocols. No images or weights required."""
from pathlib import Path
from unittest import TestCase, main
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze
from train_replay import point_ids, point_for
from run_stage3_distill import distillation_loss


class Protocol(TestCase):
    def test_prompt_budget(self):
        replay=[dict(image_id=i) for i in range(300)]
        all_ids={str(i) for i in range(300)}
        one,two,three=(point_ids(replay,42,e) for e in (1,2,3))
        self.assertEqual(len(one),150)
        self.assertEqual(two,all_ids-one)
        self.assertEqual(three,one)
        self.assertEqual(one,point_ids(replay[::-1],42,1))
        self.assertNotEqual(one,point_ids(replay,43,1))
        with self.assertRaises(ValueError):
            point_ids([replay[0]]*300,42,1)

    def test_click_on_foreground(self):
        fg=np.zeros((25,25),dtype=bool)
        fg[4:21,3:22]=True
        fg[8:16,8:16]=False
        x,y=point_for(fg)
        self.assertTrue(fg[int(y),int(x)])
        with self.assertRaises(ValueError):
            point_for(~np.ones_like(fg))

    def test_feature_switch(self):
        shape=(1,2,1,1)
        emb=torch.tensor([0.,1.]).view(*shape).requires_grad_()
        teach=torch.tensor([1.,0.]).view(*shape).requires_grad_()
        pred=torch.zeros((3,3),requires_grad=True)
        target=torch.ones((3,3),requires_grad=True)
        a, m, f=distillation_loss(pred,target,emb,teach,0.)
        b, mm, ff=distillation_loss(pred,target,emb,teach,.5)
        self.assertAlmostEqual(a.item(),m)
        self.assertEqual(m,mm)
        self.assertEqual(f,ff)
        self.assertAlmostEqual((b-a).item(),.5*f,places=6)
        a.backward()
        self.assertEqual(emb.grad.abs().max().item(),0)
        b.backward()
        self.assertGreater(emb.grad.abs().sum().item(),0)
        self.assertIsNone(teach.grad)
        self.assertIsNone(target.grad)

    def test_cluster_and_pairing(self):
        # A group must always contribute all its observations together.
        self.assertEqual(analyze.bootstrap([1.,3.],["a","a"]),[2.,2.])
        self.assertEqual(analyze.paired_p([-1.,1.],["a","b"]),1.)
        self.assertEqual(analyze.paired_p([1.,1.],["a","a"]),1.)
        self.assertLess(analyze.paired_p([1.]*30,list(range(30))),0.0001)
        self.assertEqual(analyze.holm([.03,.01,.5]),[.06,.03,.5])
        self.assertEqual(analyze.holm([.03,.031,.032]),[.09,.09,.09])
        with self.assertRaises(ValueError):
            analyze.compare({("1",""):45.},{("2",""):45.},None)
        with self.assertRaises(ValueError):
            analyze.grouped([1,np.nan],["a","b"])


if __name__=="__main__":
    main()
