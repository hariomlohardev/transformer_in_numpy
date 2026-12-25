import numpy as np

from nn.base import Base
from nn.multi_head_attention import MultiHead
from nn.norm import LayerNorm
from nn.ffn import FFN


class DecoderBlock(Base):
    def __init__(self,emb_d, n_head, block_size ,  dtype = np.float64):
        super().__init__()
        self.mha = MultiHead(emb_d=emb_d , n_head=n_head, block_size=block_size, dtype=dtype)
        self.norm1 = LayerNorm(emb_d=emb_d, dtype=dtype)
        self.ffn = FFN(emb_d , ffn_type="gelu", dtype=dtype)
        self.norm2 = LayerNorm(emb_d=emb_d, dtype=dtype)

        self.input = None


    def forward(self, x):
        self.input = x
        norm1_x = self.norm1(x)
        mha_x = self.mha(norm1_x)
        z1 = x + mha_x

        norm2_x = self.norm2(z1)
        ffn_x = self.ffn(norm2_x)

        z = z1 + ffn_x
        return z

    def backward(self, dL):

        dffn_x = dL
        dnorm2 = self.ffn.backward(dffn_x)
        dz1 = dL + self.norm2.backward(dnorm2)

        dmha_x = dz1

        dnorm1 = self.mha.backward(dmha_x)
        dx = dz1 + self.norm1.backward(dnorm1)

        return dx

    def parameters(self):
        return [*self.mha.parameters() , *self.norm1.parameters() , *self.ffn.parameters() , *self.norm2.parameters()]

    def zero_grad(self):
        self.mha.zero_grad()
        self.ffn.zero_grad()