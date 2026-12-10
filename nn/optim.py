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




class Adam():
    def __init__(self, parameters, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.0, decoupled=True):
        self.params = parameters
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.decoupled = decoupled      # True = AdamW, False = L2
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]


    def step(self):

        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t

        for i, p in enumerate(self.params):
            g = p.grad
            if self.wd and not self.decoupled:
                g = g + self.wd * p.data              # L2 variant

            self.m[i] = self.b1 * self.m[i] + (1- self.b1)* g
            self.v[i] = self.b2 * self.v[i] + (1- self.b2)* g * g


            m_hat = self.m[i] / (1-self.b1) 
            v_hat = self.v[i] / (1-self.b2) 

            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

            if self.wd and self.decoupled:
                p.data -= self.lr * self.wd * p.data  # AdamW variant


    def zero_grad(self):
        for p in self.params:
            p.zero_grad()