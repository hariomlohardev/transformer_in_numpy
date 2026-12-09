import numpy as np

    
class SGD():
    def __init__(self, model , lr = 0.01):
        self.model = model
        self.lr = lr

    def step(self):
        for p in self.model.parameters():
            p.data -= self.lr * p.grad 
    