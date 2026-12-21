
import numpy as np
import torch
import torch.nn as nn

from nn.norm import LayerNorm , RMSNorm


np.random.seed(42)
torch.manual_seed(42)

B, T, D = 2, 4, 8
eps = 1e-5

x = np.random.randn(B, T, D)
x_torch = torch.tensor(x, dtype=torch.float64, requires_grad=True)


def compare(name, m, t):
    diff = np.max(np.abs(m - t))
    assert np.allclose(m,t)

    print(f"{name:12} | max error: {diff:.12e} | {'PASS' if diff < 1e-9 else 'FAIL'}")


def test_layernorm():
    ln = LayerNorm(D, eps=eps)

    # PyTorch reference
    ref = nn.LayerNorm(D, eps=eps, dtype=torch.float64)

    # Give both implementations identical parameters
    gamma = np.random.randn(D)
    beta = np.random.randn(D)

    ln.gamma.data = gamma.copy()
    ln.beta.data = beta.copy()

    with torch.no_grad():
        ref.weight.copy_(torch.tensor(gamma))
        ref.bias.copy_(torch.tensor(beta))

    
    # Forward Pass
    y = ln.forward(x)
    y_ref = ref(x_torch)

    # incoming Grads
    dL = np.random.randn(B, T, D)
    dL_torch = torch.tensor(dL, dtype=torch.float64)

    # Backward
    (y_ref * dL_torch).sum().backward()

    dx = ln.backward(dL)


    print("\n--- LayerNorm Tests ---")

    compare("Forward", y, y_ref.detach().numpy())

    compare("dx", dx, x_torch.grad.detach().numpy())

    compare("dgamma", ln.gamma.grad, ref.weight.grad.numpy())

    compare("dbeta", ln.beta.grad, ref.bias.grad.numpy())




def test_rmsnorm():
    x_torch = torch.tensor(
        x.copy(),
        dtype=torch.float64,
        requires_grad=True
    )

    rms = RMSNorm(D, eps=eps)

    ref = nn.RMSNorm(D, eps=eps, dtype=torch.float64)
    gamma = np.random.randn(D)

    rms.gamma.data = gamma.copy()

    with torch.no_grad():
        ref.weight.copy_(torch.tensor(gamma))

    
    # Forward Pass
    y = rms.forward(x)
    y_ref = ref(x_torch)

    # incoming Grads
    dL = np.random.randn(B, T, D)
    dL_torch = torch.tensor(dL, dtype=torch.float64)

    # Backward
    (y_ref * dL_torch).sum().backward()

    dx = rms.backward(dL)


    print("\n--- RMSNorm Tests ---")
    print("gamma grad:", rms.gamma.grad)
    print("dx norm:", np.linalg.norm(dx))
    print("reference dx norm:", np.linalg.norm(x_torch.grad.numpy()))

    compare("Forward", y, y_ref.detach().numpy())

    compare("dx", dx, x_torch.grad.numpy())

    compare("dgamma", rms.gamma.grad, ref.weight.grad.numpy())




