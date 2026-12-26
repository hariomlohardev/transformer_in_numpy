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

class Torch_FFN(nn.Module):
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


def test_fnn_gelu():

    x = np.random.randn(B,T,emb_d).astype(np.float64)
    x_t = torch.from_numpy(x).requires_grad_(True)

    dL = np.random.randn(B,T,emb_d)

    gelu = FFN(emb_d )
    ref = Torch_FFN(emb_d)
    with torch.no_grad():
        # Transpose weights because PyTorch stores Linear weights as (out_features, in_features)
        gelu.lin_in.weights.data = ref.lin_in.weight.numpy().T
        gelu.lin_out.weights.data = ref.lin_out.weight.numpy().T



    out = gelu(x)
    out_t = ref(x_t)

    out_t.backward(torch.from_numpy(dL))

    dx = gelu.backward(dL)
    dx_t = x_t.grad

    print("\n--- FFN_GELU Tests ---")

    compare("Forward", out, out_t.detach().numpy(),atol=1e-7)

    compare("dx", dx, x_t.grad.numpy(),atol=1e-7)

    compare("dlin_in",  gelu.lin_in.weights.grad, ref.lin_in.weight.grad.numpy().T)

    compare("dlin_out", gelu.lin_out.weights.grad, ref.lin_out.weight.grad.numpy().T)

