import torch
import torch.nn as nn

import numpy as np
from nn.multi_head_attention import MultiHead
from tests.test_rope import T_RoPE

class MultiHead_T(nn.Module):
    def __init__(self, emb_d,n_head):
        super().__init__()
        self.emb_d = emb_d
        self.n_head = n_head 
        self.qkv = nn.Linear(emb_d, 3 * emb_d , bias=False , dtype=torch.float64)
        self.proj = nn.Linear(emb_d, emb_d, bias=False, dtype=torch.float64)

        Dh = emb_d // n_head
        self.rope = T_RoPE(Dh)

    def forward(self , x,mask = None):
        B, T, D = x.shape
        if D != self.emb_d:
            raise ValueError(f"required emb_d is {self.emb_d} but got {D}")

        tril = torch.tril(torch.ones((T,T),device=x.device))

        nh = self.n_head
        Dh = self.emb_d // nh 

        qkv = self.qkv(x)

        Q , K , V = torch.split(qkv , self.emb_d , dim=-1)

        Q = Q.view(B,T,nh,Dh).transpose(2,1) # (B,nh,T,Dh)
        K = K.view(B,T,nh,Dh).transpose(2,1) # (B,nh,T,Dh)
        V = V.view(B,T,nh,Dh).transpose(2,1) # (B,nh,T,Dh)
        Q = self.rope(Q)
        K = self.rope(K)
        

        scores = Q @ K.transpose(-2,-1) # (B,nh,T,Dh) @ (B,nh,Dh,T) ---> (B,nh,T,T)
        
        scores *=  Dh ** -0.5 # here we are dividing by the sqrt(head_size) which make the unite var ~ 1
        
        scores = scores.masked_fill(tril == 0 , float("-inf"))  

        wei = torch.softmax(scores,dim=-1)

        out = wei @ V # (B,nh,T,T) @ (B,nh,T,Dh) ---> (B,nh,T,Dh)

        out = out.transpose(2,1).contiguous().view(B,T,D)
        
        out = self.proj(out)
        return out




emb_d = 128
n_head = 4

B ,T = 32,8


x = np.random.randn(B,T,emb_d).astype(np.float64)
t_x = torch.from_numpy(x).requires_grad_(True)

dL = np.random.randn(B,T,emb_d)

m_ma = MultiHead(emb_d=emb_d,n_head=n_head , block_size=2048)
t_ma = MultiHead_T(emb_d=emb_d,n_head=n_head)
with torch.no_grad():

    t_ma.qkv.weight.data.copy_(torch.tensor(m_ma.qkv.weights.data.T).requires_grad_())
    t_ma.proj.weight.data.copy_(torch.tensor(m_ma.proj.weights.data.T).requires_grad_())

m_out = m_ma(x)
t_out = t_ma(t_x)


def test_ma():
    # 1.  forward 
    assert np.allclose(m_out, t_out.detach().numpy(), atol=1e-6), "Forward mismatch!"

    # 2. backward 
    m_dx = m_ma.backward(dL) 
    t_out.backward(torch.from_numpy(dL))

    # 3. Check gradient
    print(np.abs(m_dx - t_x.grad.numpy()).max())
    assert np.allclose(m_dx, t_x.grad.numpy(), atol=1e-6), "dx mismatch!"
    assert np.allclose(m_ma.qkv.weights.grad.T, t_ma.qkv.weight.grad.numpy(), atol=1e-6), "qkv grad mismatch!"
    assert np.allclose(m_ma.proj.weights.grad.T, t_ma.proj.weight.grad.numpy(), atol=1e-6), "proj grad mismatch!"
    print("All forward and backward checks passed!")

    # 4 cache cleanup 
    assert len(m_ma.cache) == 0