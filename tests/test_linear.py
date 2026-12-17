import torch
import torch.nn as nn
import numpy as np
from nn.layers import Linear

in_features = 8
out_features = 16

x = np.random.randn(4,16,in_features)
dL = np.random.randn(4,16,out_features)


def test_linear():

    m_linear = Linear(in_features=in_features, out_features=out_features,bias=True)
    t_linear = nn.Linear(in_features=in_features, out_features=out_features,bias=True, dtype=torch.float64)

    # copy the weights and bias
    t_linear.weight.data.copy_(torch.from_numpy(m_linear.weights.data.T).requires_grad_())
    t_linear.bias.data.copy_(torch.from_numpy(m_linear.bias.data.squeeze()).requires_grad_())

    m_out = m_linear(x)
    t_x = torch.from_numpy(x).requires_grad_()
    t_out = t_linear(t_x)

    assert np.allclose(m_out , t_out.detach().numpy())

    t_out.backward(torch.from_numpy(dL))
    dx = m_linear.backward(dL)

    assert np.allclose(t_x.grad.numpy() ,dx)

    assert sum([p.numel() for p in m_linear.parameters()]) == sum([p.numel() for p in t_linear.parameters()])

    m_linear.zero_grad()
    assert np.all(m_linear.weights.grad == 0 )