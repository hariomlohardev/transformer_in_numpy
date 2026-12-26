import numpy as np

    
class SGD():
    def __init__(self, parameters , lr = 0.01):
        self.parameters = parameters
        self.lr = lr

    def step(self):
        for p in self.parameters:
            p.data -= self.lr * p.grad 

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()




class AdamW():
    def __init__(self,parameters:list , lr ,betas :tuple[float,float] = (0.9,0.999), eps=1e-8, weight_decay = 0.0 , decoupled = True):
        self.params = parameters
        self.lr = lr
        self.betas = betas
        self.weight_decay = weight_decay
        self.decoupled = decoupled
        self.eps = eps

        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def step(self):

        self.t +=1
        B1 = self.betas[0] 
        B2 = self.betas[1]
        for i, p in enumerate(self.params):
            g = p.grad
            if self.weight_decay and not self.decoupled:
                g = g + self.weight_decay * p.data    # L2 variant
                
            self.m[i] = B1 * self.m[i] + (1 - B1) * g

            self.v[i] = B2 * self.v[i] + (1 - B2) * (g * g)

            m_hat = self.m[i] / (1-B1 ** self.t)
            v_hat = self.v[i] / (1-B2 ** self.t)

            p.data -= (self.lr * m_hat) / (v_hat**0.5 + self.eps)

            if self.weight_decay and self.decoupled:
                p.data -= self.lr * self.weight_decay * p.data  # AdamW variant

        
    def zero_grad(self):
            for p in self.params:
                p.zero_grad()