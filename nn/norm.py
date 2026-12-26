import numpy as np

from nn.node import Node
from nn.base import Base


class LayerNorm(Base):
    def __init__(self, emb_d, eps = 1e-5, dtype = np.float64):
        self.eps = eps
        self.emb_d = emb_d

        self.gamma = Node(np.ones(emb_d, dtype=dtype))
        self.beta = Node(np.zeros(emb_d, dtype=dtype))

        self.input = None
        self.cache = []

    def forward(self,x):
        self.input = x

        mean  = np.mean(x, axis=-1 , keepdims=True)
        var  = np.var(x, axis=-1 , keepdims=True)
        std = (var + self.eps)**0.5

        x_hat = (x - mean) / std

        y = self.gamma.data * x_hat + self.beta.data

        self.cache.append((std , x_hat))

        return y

        
    def backward(self, dL):
        D = self.emb_d

        std, x_hat = self.cache.pop()

        self.beta.grad += np.sum(dL, axis=tuple(range(dL.ndim - 1)))

        self.gamma.grad += np.sum(dL * x_hat, axis=tuple(range(dL.ndim - 1)))

        dx_hat = dL * self.gamma.data
        dx_direct = dx_hat / std

        dx_mean = -np.sum(dx_hat, axis=-1, keepdims=True) / (D * std)

        dx_variance = -x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True) / (D * std)

        dx = dx_direct + dx_mean + dx_variance

        return dx


    
    def zero_grad(self):
        self.gamma.zero_grad()
        self.beta.zero_grad()

    def parameters(self):
        return [self.gamma ,self.beta]




class RMSNorm(Base):
    def __init__(self, emb_d, eps = 1e-5):
        self.gamma = Node(np.ones((emb_d)))
        self.eps = eps

        self.input = None
        self.cache = []

    def forward(self , x):
        self.input = x
        mean_x = np.mean(x**2, axis=-1, keepdims=True)
        x_hat = (mean_x + self.eps) ** -0.5

        self.cache.append((x_hat,mean_x))
        return self.gamma.data * x * x_hat
    

    def backward(self, dL):
        x_hat, mean_x = self.cache.pop()

        self.gamma.grad += np.sum(
            dL * self.input * x_hat,
            axis=(0, 1)
        )

        dx_direct = dL * self.gamma.data * x_hat

        dx_rms = (
            self.input * x_hat**3
            * np.sum(
                dL * self.gamma.data * self.input,
                axis=-1,
                keepdims=True
            ) / self.input.shape[-1]
        )

        return dx_direct - dx_rms

    def zero_grad(self):
        self.gamma.zero_grad()

    def parameters(self):
        return self.gamma