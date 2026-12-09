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

        self.weights = Node(data=(rng.standard_normal((in_features, out_features))).astype(dtype))

        if bias == True :
            self.bias = Node(data=np.zeros(shape=(1 , out_features) , dtype=dtype))
        else :
            self.bias = None

    def forward(self,x:np.ndarray):

        if not x.shape[-1] == self.in_features:
            raise ValueError(f"Input X has shape of (N,{x.shape[-1]}) but Linear needs an shape of (N , {self.in_features})")
        
        self.input = x
        out = x @ self.weights.data
        if self.bias is not None:
            out = out + self.bias.data
        return out

    def _zero_grad(self):
        self.weights.zero_grad()
        if self.bias is not None:
            self.bias.zero_grad()

        
    def backward(self , dL):
        self.weights.grad += self.input.T @ dL

        if self.bias is not None:
            self.bias.grad += np.sum(dL, axis=0, keepdims=True)

        return dL @ self.weights.data.T

    def numel(self):
        return len(self.weights.data) + len(self.bias.data) if self.bias is not None else 0


    def __repr__(self):
        return f"Linear(in_features={self.in_features} , out_features={self.out_features} , bias = {"True" if self.bias is not None else "False"})"

    def parameters(self):
        return [self.weights , self.bias]







class LSTMCell():
    def __init__(self , input_size, hidden_size, bias=True , dtype=None):

        # getings inputs saved
        self.input_size = input_size
        self.hidden_size = hidden_size
        

        self.ln1 = Linear(in_features=input_size , out_features= 4 * hidden_size)



        self.cache = None

    def forward(self , x):
        c_prev, h_prev = self.c, self.h_t 

        z = self.ln1(x) + self.ln2(self.h_t) 
        i , f, g , o = np.split(z, 4, axis=1)
        i = Sigmoid.sigmoid(i)
        f = Sigmoid.sigmoid(f)
        g = Tanh.tanh(g)
        o = Sigmoid.sigmoid(o)
        
        c = f * c_prev + i * g

        tc = Tanh.tanh(c)
        self.h = o * tc

        output = self.fc(self.h)

        self.cache = (x, h_prev, c_prev, i, f, g, o, tc)
        return output

    def backward(self , dL , dh_next = 0, dc_next = 0):

        x, h_prev, c_prev, i, f, g, o, tc = self.cache

        ## backward on fc
        dh = self.fc.backward(dL) + dh_next


        do = dh * tc
        dtc = o * dh
        dc = 1 - tc **2 + dc_next


        df = dc * c_prev
        di = dc * g
        dg = i * dc

        do *= o * (1-o)
        df *= f * (1-f)
        di *= i * (1-i)

        dg *= 1 - g ** 2




        ## backward on h
        dh = self.h.backward
        d_tanh_c = self.tanh_c.backward(dh * self.sig_o.input)
        d_sig_o = self.sig_o(self.tanh_c.input * dh)

