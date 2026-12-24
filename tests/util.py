import numpy as np

def compare(name, m, t, rtol=1e-12, atol=1e-12):
    diff = np.max(np.abs(m - t))
    ok = np.allclose(m, t, rtol=rtol, atol=atol)
    print(f"{name:12} | max error: {diff:.3e} | {'PASS' if ok else 'FAIL'}")
    assert ok, f"{name} mismatch, max error {diff:.3e}"