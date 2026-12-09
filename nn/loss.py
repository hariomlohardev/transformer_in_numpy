import numpy as np

class MSELoss():
    def __init__(self, model):
        self.model = model
        self.loss = None
        self.y = None
        self.y_hat = None

    def __call__(self, y, y_hat):
        return self.mseloss_(y, y_hat)

    def mseloss_(self, y, y_hat):
        if len(y) != len(y_hat):
            raise ValueError(f"{len(y)=} and {len(y_hat)=} length of both should be equal")
        
        self.y = y
        self.y_hat = y_hat
        loss = np.mean((y - y_hat)**2, axis=1, keepdims=True)
        self.loss = loss
        return self

    def backward(self):
        N = self.y.shape[1]
        dL = 2 * (self.y_hat - self.y) / N
        
        for n in self.model.nn[::-1]:
            dL = n.backward(dL)
