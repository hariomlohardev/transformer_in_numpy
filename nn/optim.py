import numpy as np

    
class SGD():
    def __init__(self, model , lr = 0.01):
        self.model = model
        self.lr = lr

    def step(self):
        for n in self.model.nn:
            if n.is_non_linearity == False:
                n.weights.data -= self.lr * n.weights.grad
                if n.bias is not None:
                    n.bias.data -= self.lr * n.bias.grad
    