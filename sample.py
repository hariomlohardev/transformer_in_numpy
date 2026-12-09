import numpy as np

def get_sample(num_samples=1000, num_inputs=10, num_outputs=5,
               hidden_dim=164, noise_std=0.1, SEED=42):
    np.random.seed(SEED)

    # 1. Input features
    X = np.random.randn(num_samples, num_inputs)

    # 2. Ground-truth network: Linear -> ReLU -> Linear
    W1 = np.random.randn(num_inputs, hidden_dim) * np.sqrt(2 / num_inputs)
    b1 = np.random.randn(1, hidden_dim) * 0.5
    W2 = np.random.randn(hidden_dim, num_outputs) * np.sqrt(2 / hidden_dim)
    b2 = np.random.randn(1, num_outputs) * 0.5

    hidden = np.maximum(0, X @ W1 + b1)   # layer 1 + ReLU
    y_clean = hidden @ W2 + b2            # layer 2

    # 3. Add noise
    y = y_clean + np.random.randn(num_samples, num_outputs) * noise_std

    return X, y