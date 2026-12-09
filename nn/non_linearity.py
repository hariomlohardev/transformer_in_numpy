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
        return self.sigmoid(self.input)* (1 - self.sigmoid(self.input))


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

    
    def _backward(input, dL):
        return (1 - Tanh.tanh(input) ** 2)

    def backward(self, dL):
        return self._backward(self.input , dL)
