import numpy as np 
from nn.base import Base 
from nn.layers import Linear 
from nn.utils import sigmoid

class ReLU(Base):
    def __init__(self):
        self.is_non_linearity = True

    def forward(self , x):
        self.input = x
        return np.maximum(x , 0)

    def backward(self , dL):
        grad_input = dL.copy()
        grad_input[self.input <= 0] = 0
        return grad_input



class Sigmoid(Base):
    from nn.utils import sigmoid
    def __init__(self):
        self.is_non_linearity = True

    def forward(self , x):
        self.input = x
        return self.sigmoid(x)

    
    def backward(self, dL):
        out = self.sigmoid(self.input)
        return Sigmoid._backward(out , dL)

    def _backward(out , dL):
        return out *(1-out) *dL


class Tanh(Base):
    def __init__(self):
        self.is_non_linearity = True

    
    @staticmethod
    def tanh(x):
        numerator = np.exp(x) -  np.exp(-x)
        denomenator = np.exp(x) +  np.exp(-x)
        return numerator / denomenator

    def forward(self , x):
        self.input = x
        return self.tanh(x)

    
    def _backward(out, dL):
        return (1 - out ** 2) * dL

    def backward(self, dL):
        return self._backward(Tanh.tanh(self.input) , dL)



class GELU(Base):
    def __init__(self):
        super().__init__()
        self.cache = []

        self.input = None


    def forward(self,x):
        hat = 1 + erf(x / np.sqrt(2))

        self.input = x
        self.cache.append((hat))
        return 0.5 * x * (hat)

    def backward(self, dL):
        hat = self.cache.pop()

        first_half = 0.5 * (hat)
        second_half = self.input * (2 * np.pi) ** -0.5 * np.exp(-self.input**2 / 2)
        return dL * (first_half + second_half)


def erf(x):
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429

    t = 1 / (1 + 0.3275911 * np.abs(x))

    polynomial = (
        (((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t)
    )

    return np.sign(x) * (1 - polynomial * np.exp(-x**2))



class SwiGLU(Base):
    def __init__(self, D, H, bias = False):
        super().__init__()
        self.gate_proj = Linear(D, H, bias=bias)
        self.up_proj   = Linear(D, H, bias=bias)
        self.down_proj = Linear(H, D, bias=bias)

        self.cache = []
        self.input = None


    def forward(self , x):
        self.input = x

        gate = self.gate_proj(x)
        value = self.up_proj(x)

        sig  = sigmoid(gate)
        
        y = gate * sig * value
        self.cache.append((gate, value, sig))
        return self.down_proj(y)


    def backward(self, dL):
        gate, value, sig = self.cache.pop()

        # Down projection
        dy = self.down_proj.backward(dL)

        # Swish branch gradient
        dgate = dy * value * (
            sig + gate * sig * (1 - sig)
        )

        # Value branch gradient
        dvalue = dy * (gate * sig)

        # Both projections
        dx_gate = self.gate_proj.backward(dgate)
        dx_value = self.up_proj.backward(dvalue)

        return dx_gate + dx_value
    

    def zero_grad(self):
        self.gate_proj.zero_grad()
        self.up_proj_proj.zero_grad()
        self.down_proj.zero_grad()


    def parameters(self):
        return [*self.gate_proj.parameters() , *self.up_proj.parameters() , *self.down_proj.parameters()]