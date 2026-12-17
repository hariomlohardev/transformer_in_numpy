import numpy as np


class Node():
    def __init__(self , data):
        self.data = data
        self.grad = np.zeros_like(data)


    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    def numel(self):
        return self.data.size

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        return f"Node(data = {self.data})"