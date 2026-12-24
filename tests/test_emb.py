import torch
import torch.nn as nn 

import numpy as np

from nn.layers import Embedding , Linear
from tests.util import compare


np.random.seed(42)

# Hyper parameters
B , T  = 1,4

emb_d = 16
VOCAB_SIZE = 8


"""
I am here using an Model of the word emb and the fc 
because by this we can be able to test the embedding and the fc thing of transposed

By this we can be able to prove both things : )
"""

class Model():
    def __init__(self,VOCAB_SIZE,emb_d):
        self.web = Embedding(VOCAB_SIZE,emb_d)
        self.fc = Linear(emb_d,VOCAB_SIZE,bias=False)
        self.fc.weights.data = self.web.linear.weights.data.T
        self.fc.weights.grad = self.web.linear.weights.grad.T

    def forward(self , ids):
        emb = self.web(ids)
        return self.fc(emb)

    def backward(self,dL):
        self.web.backward(self.fc.backward(dL))
        return None




class Model_T(nn.Module):
    def __init__(self, VOCAB_SIZE, emb_d):
        super().__init__()
        print(VOCAB_SIZE,emb_d)
        self.web = nn.Embedding(VOCAB_SIZE, emb_d)
        self.fc = nn.Linear(emb_d, VOCAB_SIZE, bias=False)
        
        # Weight tying (shares both .data and .grad automatically)
        self.fc.weight = self.web.weight

    def forward(self, ids):
        return self.fc(self.web(ids))



m = Model(VOCAB_SIZE,emb_d)
r = Model_T(VOCAB_SIZE,emb_d)
r.double()


ids = np.arange(VOCAB_SIZE).reshape(-1,T)
ids_t = torch.from_numpy(ids)

dL = np.random.randn(2,4,VOCAB_SIZE)
t_dL = torch.from_numpy(dL).requires_grad_()


with torch.no_grad():
    m.web.linear.weights.data = r.web.weight.detach().cpu().numpy().copy()
    m.fc.weights.data = r.fc.weight.data.numpy().copy().T


def test_emb():
    out = m.forward(ids) 
    out_t= r(ids_t)


    dx = m.backward(dL)
    out_t.backward(torch.from_numpy(dL))


    print("\n--- Embedding Tests ---")
    
    compare("Forward", out, out_t.detach().numpy())

    compare("dweb_linear",  m.web.linear.weights.grad, r.web.weight.grad.numpy())

    compare("dfc", m.fc.weights.grad, r.fc.weight.grad.numpy().T)

