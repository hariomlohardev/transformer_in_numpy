import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.util import compare



import numpy as np

from nn.ffn import FFN

SEED = 8451
np.random.seed(SEED)
torch.manual_seed(SEED)


emb_d = 128
n_head = 4

B ,T = 32,8

class Torch_FNN_GELU(nn.Module):
    def __init__(self, D , dtype = torch.float64):
        super().__init__()
        H = 4*D
        self.lin_in = nn.Linear(in_features=D , out_features=H,bias=False, dtype=dtype)
        self.lin_out = nn.Linear(in_features=H , out_features=D,bias=False, dtype=dtype)

        self.gelu = nn.GELU()

    def forward(self , x):
        x_in = self.lin_in(x)
        non_ln = self.gelu(x_in)
        x_out = self.lin_out(non_ln)
        return x_out



class Torch_FFN_SwiGLU(nn.Module):
    def __init__(self, D, H, dtype=torch.float64):
        super().__init__()

        self.gate_proj = nn.Linear(D, H, bias=False,dtype=dtype)
        self.up_proj = nn.Linear(D, H,bias=False, dtype=dtype)
        self.down_proj = nn.Linear(H, D,bias=False, dtype=dtype)

    def forward(self, x):
        gate = self.gate_proj(x)
        value = self.up_proj(x)

        hidden = F.silu(gate) * value

        return self.down_proj(hidden)


def test_fnn_gelu():

    x = np.random.randn(B,T,emb_d).astype(np.float64)
    x_t = torch.from_numpy(x).requires_grad_(True)

    dL = np.random.randn(B,T,emb_d)

    gelu = FFN(emb_d ,ffn_type="gelu")
    ref = Torch_FNN_GELU(emb_d)
    with torch.no_grad():
        # Transpose weights because PyTorch stores Linear weights as (out_features, in_features)
        gelu.net.lin_in.weights.data = ref.lin_in.weight.numpy().T
        gelu.net.lin_out.weights.data = ref.lin_out.weight.numpy().T



    out = gelu(x)
    out_t = ref(x_t)

    out_t.backward(torch.from_numpy(dL))

    dx = gelu.backward(dL)
    dx_t = x_t.grad

    print("\n--- FFN_GELU Tests ---")

    compare("Forward", out, out_t.detach().numpy(),atol=1e-7)

    compare("dx", dx, x_t.grad.numpy(),atol=1e-7)

    compare("dlin_in",  gelu.net.lin_in.weights.grad, ref.lin_in.weight.grad.numpy().T)

    compare("dlin_out", gelu.net.lin_out.weights.grad, ref.lin_out.weight.grad.numpy().T)


def test_fnn_swiglu():

    x = np.random.randn(B,T,emb_d).astype(np.float64)
    x_t = torch.from_numpy(x).requires_grad_(True)

    dL = np.random.randn(B,T,emb_d)
    H=8*emb_d//3

    s_gelu = FFN(emb_d ,ffn_type="swiglu")
    ref = Torch_FFN_SwiGLU(emb_d, H=H)

    with torch.no_grad():
        # Transpose weights because PyTorch stores Linear weights as (out_features, in_features)
        s_gelu.net.down_proj.weights.data = ref.down_proj.weight.numpy().T
        s_gelu.net.up_proj.weights.data = ref.up_proj.weight.numpy().T
        s_gelu.net.gate_proj.weights.data = ref.gate_proj.weight.numpy().T



    out = s_gelu(x)
    out_t = ref(x_t)

    out_t.backward(torch.from_numpy(dL))

    dx = s_gelu.backward(dL)
    dx_t = x_t.grad

    print("\n--- FFN_GELU Tests ---")

    compare("Forward", out, out_t.detach().numpy(),atol=1e-7)

    compare("dx", dx, x_t.grad.numpy(),atol=1e-7)

    compare("dgate_proj", s_gelu.net.gate_proj.weights.grad, ref.gate_proj.weight.grad.numpy().T)

    compare("dup_proj", s_gelu.net.up_proj.weights.grad, ref.up_proj.weight.grad.numpy().T)

    compare("ddown_proj",  s_gelu.net.down_proj.weights.grad, ref.down_proj.weight.grad.numpy().T)