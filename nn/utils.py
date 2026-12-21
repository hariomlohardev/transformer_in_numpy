import numpy as np


def softmax(z):
  z_shifted = z - np.max(z, axis=-1, keepdims=True)
  exp_z = np.exp(z_shifted)
  return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

def sigmoid(x):
    return 1/(1 + np.exp(- x))