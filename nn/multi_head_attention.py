import numpy as np

from nn.base import Base
from nn.layers import Linear
from nn.utils import softmax
from nn.rope import RoPE


class MultiHead(Base):
    def __init__(self, emb_d ,n_head , block_size , dtype=np.float64 , bias=False):
        super().__init__()
        self.n_head = n_head
        self.emb_d = emb_d

        self.qkv = Linear(emb_d , 3 * emb_d , bias=bias ,dtype=dtype)
        self.proj = Linear(emb_d , emb_d , bias=bias , dtype=dtype)

        self.rope = RoPE(emb_d/n_head, max_seq_len=block_size)

        self.cache = []

    def forward(self, x, masked=True):
        B,T,emb_d = x.shape

        if self.emb_d != emb_d:
            raise ValueError(f"the last dim of x is {emb_d} but required as {emb_d}")

        nh = self.n_head
        Dh = emb_d // nh
        
        
        qkv = self.qkv(x) # (B,T, emb_d) @ (emb_d , 3*emb_d) ---> (B , T, 3*emb_d)
        q,k,v = np.split(qkv , 3  , axis=-1) # (B , T, 3*emb_d) ---> q(B , T, emb_d), k(B , T, emb_d) , v(B , T, emb_d)


        q = q.reshape((B,T,nh,Dh)).transpose(0,2,1,3) # (B, T, emb_d) ---> (B,T,nh,Dh) ---> (B,nh,T,Dh)
        k = k.reshape((B,T,nh,Dh)).transpose(0,2,1,3) # (B, T, emb_d) ---> (B,T,nh,Dh) ---> (B,nh,T,Dh)
        v = v.reshape((B,T,nh,Dh)).transpose(0,2,1,3) # (B, T, emb_d) ---> (B,T,nh,Dh) ---> (B,nh,T,Dh)

        # RoPE
        q,k = self.rope(q,k)
        
        if masked:
            mask = np.tril(np.ones((T,T)))
        else:
            mask = None

        wei , (scores, qk_masked) = MultiHead._attention(k,q,v,Dh=Dh , mask=mask) # (B,nh,T,Dh)

        wei_t = wei.transpose(0,2,1,3) # (B,nh,T,Dh) ---> (B,T,nh,Dh)

        wei_r = wei_t.reshape(B,T,nh*Dh) # (B,T,emb_d)
        

        out = self.proj(wei_r) # (B,T,emb_d) @ (emb_d, emb_d) ---> (B,T,emb_d)
        
        self.cache.append((k , q, v, scores, mask, B, T, nh, Dh))
        return out



    @staticmethod
    def _attention(k, q, v,Dh,mask=None):
        """Attention Calculation ..   """

        ## (B,nh,T,Dh)
        
        qk_t = q @ k.transpose(0,1,3,2) # (B,nh,T,Dh) @ (B,nh,Dh,T) ---> (B,nh,T,T)
        qk_scal = qk_t * Dh ** -0.5   # (B,nh,T,T)

        if mask is not None:
            qk_masked = np.where(mask == 0 , float("-inf") , qk_scal) # (B,nh,T,T)

        else:
            qk_masked = qk_scal
        
        scores = softmax(qk_masked) # (B,nh,T,T)

        wei = scores @ v # (B,nh,T,T) @ (B,nh,T,Dh) ---> (B,nh,T,Dh)
        
        chache = (scores, qk_masked)
        
        return wei , chache
    


    def backward(self, dL):
        # dL (B,T,emb_d)

        k , q, v, scores, mask, B, T, nh, Dh= self.cache.pop()

        dwei_r = self.proj.backward(dL) # (B,T,emb_d) @ (emb_d,Dh) ---> (B,T,Dh)
        dwei_t = dwei_r.reshape(B,T,nh,Dh) # (B,T,Dh) ---> (B,T,nh,Dh)
        dwei = dwei_t.transpose(0,2,1,3)   # (B,T,nh,Dh) ---> (B,nh,T,Dh)

        dv = scores.transpose(0,1,3,2) @ dwei # (B,nh,T,T) @ (B,nh,T,Dh) ---> (B,nh,T,Dh)
        dscores = dwei @ v.transpose(0,1,3,2) # (B,nh,T,Dh) @ (B,nh,Dh,T) ---> (B,nh,T,T)

        dqk_masked = scores * (dscores - np.sum(dscores * scores, axis=-1, keepdims=True)) # (B,nh,T,T) * (B,nh,T,T) ---> (B,nh,T,T)
         
        if mask is not None:
            dqk_masked = np.where(mask == 0, 0.0, dqk_masked)

        dqk_t = dqk_masked * Dh ** -0.5 # (B,nh,T,T)

        dq = dqk_t @ k # (B,nh,T,T) @ (B,nh,T,Dh) ---> (B,nh,T,Dh)
        dk = dqk_t.transpose(0,1,3,2) @ q  # (B,nh,T,T) @ (B,nh,T,Dh) ---> (B,nh,T,Dh)

        dq,dk = self.rope.backward(dq,dk)

        dk = dk.transpose(0,2,1,3).reshape(B,T,nh*Dh) # (B,nh,T,Dh) ---> (B,T,nh,Dh) ---> (B,T,nh*Dh)
        dq = dq.transpose(0,2,1,3).reshape(B,T,nh*Dh) # (B,nh,T,Dh) ---> (B,T,nh,Dh) ---> (B,T,nh*Dh)
        dv = dv.transpose(0,2,1,3).reshape(B,T,nh*Dh) # (B,nh,T,Dh) ---> (B,T,nh,Dh) ---> (B,T,nh*Dh)

        dqkv = np.concat([dq, dk, dv], axis=-1) # (B, T, 3*emb_d)
        dx = self.qkv.backward(dqkv)
        
        return dx



    def parameters(self):
        return [*self.qkv.parameters() , *self.proj.parameters()]

    def zero_grad(self):
        self.qkv.zero_grad()
        self.proj.zero_grad()