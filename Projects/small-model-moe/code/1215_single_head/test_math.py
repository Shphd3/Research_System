"""Exact identities for the E02 measurements. No checkpoint or sample access."""
import os
import sys
from pathlib import Path
import unittest

import torch
os.environ.update(DEVICE='cpu',OUT='.')
from run import span
from diagnose import region
from split import partition


class Identities(unittest.TestCase):
    def test_read_write_coefficient(self):
        for pair in ([0,1],[0,2],[2,3]):
            bank=torch.zeros(4,3,3,requires_grad=True,dtype=torch.double)
            x=torch.tensor([1.,-2.,4.],dtype=torch.double)
            dy=torch.tensor([.5,-1.,3.],dtype=torch.double)
            a=bank[[0,1]].mean(0)
            g=torch.autograd.grad(dy@(a@x),bank)[0]
            fraction=len(set(pair)&{0,1})/2
            torch.testing.assert_close(2*g[pair].mean(0),fraction*torch.outer(dy,x))

    def test_gradient_parts(self):
        rng=torch.Generator().manual_seed(1215)
        def matrix(n,m):
            return torch.randn((n,m),generator=rng,dtype=torch.double)
        u,v=[torch.linalg.qr(matrix(96,8),mode='reduced').Q for _ in range(2)]
        for block in 'qkvo':
            s=span(block)
            self.assertEqual(s,region(block))
            x=matrix(14,96)
            y=matrix(14,96)
            g=y[s].T@x[s]
            h,c,z=partition(g,u,v)
            torch.testing.assert_close(h+c+z,g)
            torch.testing.assert_close(c,(y[s]-y[s]@u@u.T).T@(x[s]@v@v.T))
            ref=matrix(96,96)
            j=partition(ref,u,v)
            torch.testing.assert_close(sum((p*q).sum() for p,q in zip((h,c,z),j)),(g*ref).sum())
            # Different samples can have equal and opposite cross-component effects.
            torch.testing.assert_close((h*c).sum(),torch.tensor(0.,dtype=torch.double),rtol=0.,atol=1e-10)


if __name__=='__main__':
    unittest.main()
