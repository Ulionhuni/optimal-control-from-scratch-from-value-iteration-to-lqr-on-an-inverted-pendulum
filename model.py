"""
Optimal Control from Scratch: From Value Iteration to LQR on an Inverted Pendulum

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - pendulum_step
import numpy as np

def pendulum_step(state, u):
    """One Euler step of the inverted pendulum. state is (theta, omega) or a batch (N, 2); u is the torque.
    Returns the next state as a new float array with the same shape."""
    s = np.asarray(state, dtype=float)
    theta = s[..., 0]
    omega = s[..., 1]
    u = np.asarray(u, dtype=float)

    alpha = (GRAVITY / LENGTH) * np.sin(theta) + (u - FRICTION * omega) / (MASS * LENGTH ** 2)
    out = np.empty_like(s)
    out[..., 0] = theta + DT * omega
    out[..., 1] = omega + DT * alpha
    return out

# Step 2 - discretize
import numpy as np

_EPS = 1e-9

def _bin(x, low, high, n):
    width = (high - low) / n
    idx = np.floor((x - low) / width + _EPS).astype(int)
    return np.clip(idx, 0, n - 1)

def discretize(states, n_theta, n_omega, omega_max):
    """Grid cell index i_theta * n_omega + i_omega for each state; n_theta * n_omega for a fallen state.
    states: (N, 2) gives an int array (N,); a single state (2,) gives a Python int."""
    s = np.asarray(states, dtype=float)
    single = s.ndim == 1
    s = np.atleast_2d(s)
    theta, omega = s[:, 0], s[:, 1]

    i = _bin(theta, -THETA_FAIL, THETA_FAIL, n_theta)
    j = _bin(omega, -omega_max, omega_max, n_omega)
    idx = i * n_omega + j
    idx[np.abs(theta) > THETA_FAIL] = n_theta * n_omega # all fallen states share one index
    return int(idx[0]) if single else idx

