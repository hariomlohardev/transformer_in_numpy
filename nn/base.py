from abc import ABC, abstractmethod
import numpy as np

class Base(ABC):
    def __init__(self):
        self.input = None
        self.is_non_linearity = False

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @abstractmethod
    def forward(self, *args, **kwargs):
        pass

    @abstractmethod
    def backward(self, grad_output):
        pass

    def parameters(self):
        return []
