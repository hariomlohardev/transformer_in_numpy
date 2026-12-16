import numpy as np
from nn.base import Base
from nn.node import Node
from nn.non_linearity import Sigmoid , Tanh

class Linear(Base):
    def __init__(self , in_features , out_features , bias = True , dtype=np.float64 , seed = 42):
        self.in_features = in_features
        self.out_features = out_features
        self.dtype = dtype
        self.is_non_linearity = False


        rng = np.random.default_rng(seed=seed)
        self.inputs = []

        self.weights = Node(data=(rng.standard_normal((in_features, out_features))).astype(dtype))

        if bias == True :
            self.bias = Node(data=np.zeros(shape=(1 , out_features) , dtype=dtype))
        else :
            self.bias = None

    def forward(self,x:np.ndarray):

        if not x.shape[-1] == self.in_features:
            raise ValueError(f"Input X has shape of (N,{x.shape[-1]}) but Linear needs an shape of (N , {self.in_features})")
        
        self.inputs.append(x) 
        out = x @ self.weights.data
        if self.bias is not None:
            out = out + self.bias.data
        return out

    def zero_grad(self):
        self.weights.zero_grad()
        if self.bias is not None:
            self.bias.zero_grad()

        
    def backward(self, dL):
        x = self.inputs.pop()
        self.weights.grad += x.T @ dL
        if self.bias is not None:
            self.bias.grad += np.sum(dL, axis=0, keepdims=True)
        return dL @ self.weights.data.T

    def numel(self):
        return len(self.weights.data) + len(self.bias.data) if self.bias is not None else 0


    def __repr__(self):
        return f"Linear(in_features={self.in_features} , out_features={self.out_features} , bias = {"True" if self.bias is not None else "False"})"

    def parameters(self):
        return [self.weights , self.bias]





