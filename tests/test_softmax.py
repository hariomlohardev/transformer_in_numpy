import numpy as np
import torch
from nn.utils import softmax

B,T,C = 4,32,64

def test_softmax():
    z = np.random.randn(B,T,C)

    m_sfm = softmax(z)
    t_sfm = torch.softmax(torch.from_numpy(z), dim=-1)

    assert np.allclose(m_sfm , t_sfm.numpy()) , "the comp with pytorch failed"
    assert np.allclose(np.sum(m_sfm, axis=-1) , np.ones((B,T))) , "sum to 1 failed"