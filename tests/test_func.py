import numpy as np
from utils.func import softmax

B,T,C = 4,32,64

def test_softmax():
    scores = np.random.randn(B,T,C)
    wei = softmax(scores)
    assert np.allclose(np.sum(wei, axis=-1) , np.ones((B,T))) , " failed the softmax test"