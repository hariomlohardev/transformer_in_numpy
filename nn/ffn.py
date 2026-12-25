import numpy as np

from nn.layers import Linear
from nn.non_linearity import GELU , SwiGLU

from nn.base import Base



class FFN(Base):
    def __init__(self, D, ffn_type="gelu", bias=False , dtype = np.float64):
        super().__init__()
        if ffn_type == "gelu":
            self.net = FFN_GELU(D, H=4*D, bias=bias, dtype=dtype) # 2 linears
        elif ffn_type == "swiglu":
            self.net = SwiGLU(D, H=8*D//3, bias=bias, dtype=dtype) # 3 linears
        else:
            raise ValueError(ffn_type)

    def forward(self, x):
        return self.net(x)

    def backward(self, dL):
        return self.net.backward(dL)

    def zero_grad(self):
        self.net.zero_grad()



class FFN_GELU(Base):
    def __init__(self, D, H = None,bias=False, dtype=np.float64):
        super().__init__()
        if H is None: H = 4*D 

        self.lin_in = Linear(in_features=D , out_features=H, bias=bias, dtype=dtype)
        self.lin_out = Linear(in_features=H , out_features=D, bias=bias , dtype=dtype)

        self.gelu = GELU()

    def forward(self, x):
        x_in = self.lin_in(x)
        non_ln = self.gelu(x_in)
        x_out = self.lin_out(non_ln)
        return x_out

    def backward(self, dL):
        dx = self.lin_out.backward(dL)
        dx = self.gelu.backward(dx)
        dx = self.lin_in.backward(dx)
        return dx

    def parameters(self):
        return [*self.lin_in.parameters() , *self.lin_out.parameters()]

    def zero_grad(self):
        self.lin_in.zero_grad()
        self.lin_out.zero_grad()



