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


def get_lstm_samples():

    rng = np.random.default_rng(0)
    B, T, I = 128, 8, 64

    X = rng.standard_normal((B, T, I))                    # (128, 8, 32)

    # Target: a weighted sum over time of a fixed projection of each step.
    # Later time steps matter more, so the LSTM has a real temporal pattern to learn.
    w  = rng.standard_normal(I) / np.sqrt(I)              # (32,)
    tw = np.linspace(0.2, 1.0, T)                         # (8,)
    y  = ((X @ w) * tw).sum(axis=1, keepdims=True)        # (128, 1)
    y += 0.05 * rng.standard_normal((B, 1))               # small noise

    print(X.shape, y.shape)   # (128, 8, 32) (128, 1)
    return X, y



import numpy as np

def make_dataset(N=128, T=8, I=64, n_out=1,
                 phi_range=(0.3, 0.9),   # autocorrelation of each feature over time
                 mix=0.3,                # cross-feature correlation strength
                 seasonal=0.5,           # max amplitude of sinusoidal component
                 gamma=0.7,              # recency decay for the sequence term
                 noise=0.1,              # target noise (relative to target std)
                 seed=0):
    rng = np.random.default_rng(seed)

    # ---- 1. inputs: AR(1) per feature ----
    phi = rng.uniform(*phi_range, size=I)                       # (I,)
    X = np.zeros((N, T, I))
    X[:, 0] = rng.standard_normal((N, I))
    for t in range(1, T):
        X[:, t] = phi * X[:, t-1] + np.sqrt(1 - phi**2) * rng.standard_normal((N, I))

    # ---- 2. correlated features ----
    M = np.eye(I) + mix * rng.standard_normal((I, I)) / np.sqrt(I)
    X = X @ M

    # ---- 3. seasonality + per-feature trend ----
    t_idx = np.arange(T)[:, None]                               # (T, 1)
    amp   = rng.uniform(0, seasonal, I)
    freq  = rng.uniform(0.5, 2.0, I)
    phase = rng.uniform(0, 2*np.pi, I)
    X += amp * np.sin(2*np.pi * freq * t_idx / T + phase)       # (T, I) broadcasts over N
    X += 0.05 * rng.standard_normal(I) * t_idx

    # ---- 4. targets (one weight set per output) ----
    def w(): return rng.standard_normal((n_out, I)) / np.sqrt(I)
    w_first, w_mid, w_last, w_seq, w_reg = w(), w(), w(), w(), w()

    first = X[:, 0]        @ w_first.T                          # (N, n_out)
    mid   = X[:, T // 2]   @ w_mid.T
    last  = X[:, -1]       @ w_last.T
    reg   = X[:, 0]        @ w_reg.T

    # (a) long-range interaction: step 0 gates step T-1 -> needs memory
    term_a = np.tanh(first) * last
    # (b) nonlinear term from the middle step
    term_b = np.tanh(2 * mid)
    # (c) recency-weighted sum over all steps
    decay  = gamma ** (T - 1 - np.arange(T))                    # (T,)
    seq    = np.einsum('ntI,oI->nto', X, w_seq)                 # (N, T, n_out)
    term_c = (seq * decay[None, :, None]).sum(axis=1)
    # (d) regime switch decided at t=0 changes how (c) counts
    regime = np.where(reg > 0, 1.0, -0.5)

    y = term_a + term_b + regime * term_c
    y = (y - y.mean(0)) / y.std(0)                              # standardize
    y += noise * rng.standard_normal(y.shape)
    return X, y
