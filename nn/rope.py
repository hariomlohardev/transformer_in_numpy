import numpy as np
from nn.base import Base

class RoPE(Base):
    def __init__(self , dim, max_seq_len, base=10000, dtype=np.float64):
        assert dim % 2 == 0
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        #----------
        self.dtype = dtype

        self.sin_cache, self.cos_cache = self._build_cache()

    def __call__(self, q,k):
        return self.forward(q,k)

    def forward(self,q,k):
        if self.dim != q.shape[-1]:
            raise ValueError(f"req dim is {self.dim} but given {q.shape[-1]}")
        
        if self.dim != k.shape[-1]:
            raise ValueError(f"req dim is {self.dim} but given {k.shape[-1]}")
        
        T = q.shape[2] # (B,nh,T,Dh)
        if T > self.max_seq_len:
            raise ValueError(f"T={T} > max {self.max_seq_len}")

        sin = self.sin_cache[:T]
        cos = self.cos_cache[:T]

        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]

        return RoPE.apply_rotary(q,sin,cos), RoPE.apply_rotary(k,sin,cos)


    def backward(self, dq, dk):
        cos_cache = self.cos_cache[:dq.shape[2]][None,None,:,:]
        sin_cache = self.sin_cache[:dq.shape[2]][None,None,:,:]

        def rotate_backward(g):
            B,nh,T,Dh = g.shape

            g = g.reshape(B,nh,T,Dh//2,2)

            g0 = g[...,0]        
            g1 = g[...,1]        

            dx0 = cos_cache * g0 + sin_cache * g1
            dx1 = -sin_cache * g0 + cos_cache * g1

            return np.stack([dx0,dx1] , axis=-1).reshape(B,nh,T,Dh)

        return rotate_backward(dq), rotate_backward(dk)
        

    def _build_cache(self):
        t = np.arange(0, self.dim, 2 ,dtype=self.dtype)
        theta = self.base ** (-t/self.dim)

        k = np.arange(0,self.max_seq_len, dtype=self.dtype)

        alpha = np.outer(k, theta)

        sin = np.sin(alpha)
        cos = np.cos(alpha)
        return sin, cos

    @staticmethod
    def apply_rotary(x,sin,cos):
        B,nh,T,Dh = x.shape
        x = x.reshape(B,nh,T,Dh//2,2)
        x0 = x[...,0]
        x1 = x[...,1]

        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos

        return np.stack([out0, out1], axis=-1).reshape(B, nh, T, Dh)
