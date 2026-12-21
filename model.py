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

