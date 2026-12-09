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







class LSTMCell(Base):
    def __init__(self , input_size, hidden_size, bias=True , dtype=None):

        # getings inputs saved
        self.input_size = input_size
        self.hidden_size = hidden_size
        

        ## Where the first input enters in order to do some compute
        self.ln = Linear(input_size , (4 * hidden_size) , bias=bias , dtype=dtype)

        ## this is the short term meroy hidden state 
        self.hd_ln = Linear(hidden_size , (4 * hidden_size), bias=bias , dtype=dtype)

        ## Cache only 
        self.cache = None

    def __call__(self,x, h_prev=None , c_prev=None):
        return self.forward(x, h_prev, c_prev)

    def forward(self, x, h_prev=None , c_prev=None):
        if not x.shape[-1] == self.input_size:
            raise ValueError(f"shape mismatch input is {x.shape=} and Cell shape is (N,{self.input_size})")

        N = x.shape[0]

        if h_prev is None:
            h_prev = np.zeros((N, self.hidden_size))

        if c_prev is None:
            c_prev = np.zeros((N, self.hidden_size))


        z = self.ln(x) + self.hd_ln(h_prev)
        i , f , g , o = np.split(z , 4 , axis=-1)

        i = Sigmoid.sigmoid(i) # input gate
        f = Sigmoid.sigmoid(f) # forgot get
        g = Tanh.tanh(g) # cell state 
        o = Sigmoid.sigmoid(o) # output gate

        c_new = f * c_prev + i * g # DONE for backward

        tc = Tanh.tanh(c_new) # DONE for backward

        h_new = o * tc # DONE for backward

        self.cache = (x , tc , i , f , g , o , h_prev , c_prev)

        return h_new , c_new

                

    def backward(self , dL , dh_next = 0, dc_next = 0):

        x , tc , i , f , g , o , h_prev , c_prev = self.cache
        
        dh = dL + dh_next


        do = dh * tc
        dtc = o * dh

        dc = Tanh._backward(tc, dtc) + dc_next


        df = dc * c_prev 
        dc_prev = f * dc

        di  = dc * g
        dg  =  i * dc

        do = Sigmoid._backward(o , do)
        dg = Tanh._backward(g , dg)
        df = Sigmoid._backward(f , df)
        di = Sigmoid._backward(i , di)


        dz = np.concatenate([di, df, dg, do], axis=-1)

        dln = self.ln.backward(dz)
        dhd_ln = self.hd_ln.backward(dz)

        dx = dln
        dh_prev = dhd_ln + dh

        return dx, dh_prev, dc_prev


    def parameters(self):
        return [*self.ln.parameters() , *self.hd_ln.parameters()]






class LSTM(Base):
    def __init__(self , input_size, hidden_size, num_layers=1, bias=True , dtype = None):
        super().__init__()
        self.num_layers = num_layers

        self.layers = []
        for i in range(num_layers):
            in_ = input_size if i == 0 else hidden_size
            self.layers.append(LSTMCell(in_ , hidden_size , bias=bias ,dtype=dtype))

        self.h = [None] * num_layers
        self.c = [None] * num_layers


    def reset_state(self):
        self.h = [None] * self.num_layers
        self.c = [None] * self.num_layers
        


    def forward(self, x , reset=True):
        if reset:
            self.reset_state()

        outputs = []
        
        for t in range(x.shape[1]):
            _x = x[:, t, :]
            
            out_t = self.forward_t(_x)
            outputs.append(out_t)
            
        # Stack along time axis -> (batch_size, seq_len, hidden_size)
        output = np.stack(outputs, axis=1)
        h_n = np.stack(self.h , axis=0)
        c_n = np.stack(self.c , axis=0)
        return output, (h_n, c_n)

    def forward_t(self , x):
        for i in range(self.num_layers):
            layer = self.layers[i]
            h = self.h[i]
            c = self.c[i]
            h_new , c_new = layer(x, h ,c)

            self.h[i] = h_new
            self.c[i] = c_new
            x = h_new

        return x

    def backward(self, grad_output):
        return "will be impleted"