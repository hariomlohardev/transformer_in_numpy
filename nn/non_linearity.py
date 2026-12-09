import numpy as np 
from nn.base import Base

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
    def __init__(self):
        self.is_non_linearity = True

    @staticmethod
    def sigmoid(x):
        return 1/(1 + np.exp(- x))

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
