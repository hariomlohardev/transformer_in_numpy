from tests.util import compare
import torch
import torch.nn as nn
from tests.test_multi_head_attention import MultiHead_T
from tests.test_ffn import Torch_FFN

import numpy as np
from nn.block import DecoderBlock

# Hyper parameters
B , T , C = 1,4,6
n_head = 2
emb_d = 16

x_t = torch.randn((B,T,emb_d)).double().requires_grad_()
x = x_t.detach().numpy()
dL = np.random.randn(B,T,emb_d)


class T_DecoderBlock(nn.Module):
    def __init__(self, ffn_mult=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_d, dtype=torch.float64)
        self.mha = MultiHead_T(emb_d=emb_d, n_head=n_head)

        self.norm2 = nn.LayerNorm(emb_d, dtype=torch.float64)
        self.ffn = Torch_FFN(emb_d)
    def forward(self, x):
        norm1_x = self.norm1(x)
        mha_x = self.mha(norm1_x)
        z1 = x + mha_x

        norm2_x = self.norm2(z1)
        ffn_x = self.ffn(norm2_x)
        z = z1 + ffn_x

        return z





block = DecoderBlock(emb_d,n_head,block_size=2048)
ref = T_DecoderBlock()
ref.double()



with torch.no_grad():
    ref.norm1.weight.copy_(torch.from_numpy(block.norm1.gamma.data))
    ref.norm1.bias.copy_(torch.from_numpy(block.norm1.beta.data))

    ref.mha.qkv.weight.copy_(torch.from_numpy(block.mha.qkv.weights.data.T))
    ref.mha.proj.weight.copy_(torch.from_numpy(block.mha.proj.weights.data.T))

    ref.norm2.weight.copy_(torch.from_numpy(block.norm2.gamma.data))
    ref.norm2.bias.copy_(torch.from_numpy(block.norm2.beta.data))

    ref.ffn.lin_in.weight.copy_(torch.from_numpy(block.ffn.lin_in.weights.data.T))
    ref.ffn.lin_out.weight.copy_(torch.from_numpy(block.ffn.lin_out.weights.data.T))




def test_block():
    block.zero_grad()
    ref.zero_grad()
    out = block(x)
    out_t = ref(x_t)
    out_t.backward(torch.from_numpy(dL))

    dx = block.backward(dL)

    print("\n--- FFN_GELU Tests ---")

    compare("Forward", out, out_t.detach().numpy(),atol=1e-7)

    compare("dx", dx, x_t.grad.numpy(),atol=1e-7)

