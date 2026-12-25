import numpy as np
from nn.utils import softmax


class CrossEntropy():
    def __init__(self, model):
        self.model = model

        self.y = None
        self.loss = None
        self.probs = None



    def __call__(self, y_hat:np.ndarray, y:np.ndarray):
        return self.forward(y_hat,y)


    def forward(self, y_hat:np.ndarray, y:np.ndarray):

        self.orig_shape = y_hat.shape

        y_hat_flat = y_hat.reshape(-1, y_hat.shape[-1])
        y_flat = y.reshape(-1)


        assert len(y_flat) == len(y_hat_flat) , "logits and ys should be of same length"

        # Softmax to make to probs
        probs = softmax(y_hat_flat)
        
        self.y = y_flat
        self.probs = probs

        # filteration things 
        z = probs[np.arange(len(y_flat)), y_flat]

        # taking -log(z) the CE 
        z = -np.log(z)

        # loss reduction of mean
        loss = np.mean(z)

        return loss


    def backward(self):
        N = len(self.y)
        dlogits = self.probs.copy()
        
        # Must be -= 1 (p - 1), NOT = -1
        dlogits[np.arange(N), self.y] -= 1
        dlogits /= N

        # Reshape (512, VOCAB_SIZE) back to (16, 32, VOCAB_SIZE)
        dlogits = dlogits.reshape(self.orig_shape)
        self.model.backward(dlogits)

