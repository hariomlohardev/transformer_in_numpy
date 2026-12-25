import numpy as np
from nn.base import Base
from nn.node import Node

class Linear(Base):
    def __init__(self , in_features , out_features , bias = True , dtype=np.float64 , seed = 42):
        self.in_features = in_features
        self.out_features = out_features
        self.dtype = dtype
        self.is_non_linearity = False


        rng = np.random.default_rng(seed=seed)
        self.inputs = []

        scale = 1.0 / np.sqrt(in_features)
        self.weights = Node(data=(rng.standard_normal((in_features, out_features)) * scale).astype(dtype))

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
        
        x_flat = x.reshape(-1, x.shape[-1]) # (B, T, C_in) ---> (B*T, C_in)
        dL_flat = dL.reshape(-1, dL.shape[-1]) # (B, T, C_out) ---> (B*T, C_out)

        
        self.weights.grad += x_flat.T @ dL_flat # (C_in, B*T) @ (B*T, C_out) ---> (C_in , C_out)

        
        if self.bias is not None:
            axes = tuple(range(dL.ndim - 1))
            self.bias.grad += np.sum(dL, axis=axes, keepdims=True).reshape(self.bias.grad.shape)
            

        return dL @ self.weights.data.T # (B, T, C_out) @ (C_out, C_in) ---> (B, T, C_in)


    def numel(self):
        return self.weights.numel() + (self.bias.numel() if self.bias is not None else 0)


    def __repr__(self):
        return f"Linear(in_features={self.in_features} , out_features={self.out_features} , bias = {"True" if self.bias is not None else "False"})"

    def parameters(self):
        return [self.weights] if self.bias is None else [self.weights, self.bias]








class Embedding(Base):
    def __init__(self,VOCAB_SIZE , emb_d , dtype=np.float64):
        super().__init__()
        self.VOCAB_SIZE = VOCAB_SIZE
        self.emb_d = emb_d
        self.linear = Linear(VOCAB_SIZE , emb_d, bias= False , dtype=dtype)

        self.input = None

    def forward(self, ids:np.ndarray):
        if ids.max() >= self.VOCAB_SIZE or ids.min() < 0:
            raise ValueError(f"Token IDs must be in [0, {self.VOCAB_SIZE - 1}], got range [{ids.min()}, {ids.max()}]")

        self.input = ids

        return self.linear.weights.data[ids]

    def backward(self, dL):

        np.add.at(self.linear.weights.grad, self.input, dL)
        return None

    def zero_grad(self):
        self.linear.zero_grad()


    def parameters(self):
        return self.linear.parameters()