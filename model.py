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

# Step 3 - collect_transitions
import numpy as np


def collect_transitions(n_episodes, max_steps, rng):
    """Random-torque rollouts from random starts. Returns (S, A, R, S2): states (N, 2), action indices (N,),
    rewards (N,) and next states (N, 2). An episode ends after the transition that makes the pendulum fall."""
    S, A, R, S2 = [], [], [], []

    for _ in range(n_episodes):
        theta0 = rng.uniform(-THETA_FAIL, THETA_FAIL) # angle
        omega0 = rng.uniform(-2.0, 2.0) # veloicty
        state = np.array([theta0, omega0], dtype=float)

        for _ in range(max_steps):
            a = int(rng.integers(len(TORQUES)))
            u = TORQUES[a]
            next_state = pendulum_step(state, u)

            r = -float(stage_cost(state, u))
            fallen = abs(next_state[0]) > THETA_FAIL
            if fallen:
                r -= FALL_COST
            
            S.append(state)
            A.append(a)
            R.append(r)
            S2.append(next_state)

            if fallen:
                break
            state = next_state
    return (
        np.asarray(S, dtype=float).reshape(-1, 2),
        np.asarray(A, dtype=int),
        np.asarray(R, dtype=float),
        np.asarray(S2, dtype=float).reshape(-1, 2)
    )

# Step 10 - linearize
import numpy as np


def linearize(f, s0, u0, eps=1e-5):
    """Central-difference Jacobians of f(state, u) at (s0, u0). Returns (A, B) with shapes (n, n) and (n, 1)."""
    s0 = np.asarray(s0, dtype=float)
    n = s0.shape[0]
    A = np.empty((n, n))

    for j in range(n):
        e = np.zeros(n)
        e[j] = eps
        A[:, j] = (np.asarray(f(s0 + e, u0)) - np.asarray(f(s0 - e, u0))) / (2 * eps)
    
    B = ((np.asarray(f(s0, u0 + eps)) - np.asarray(f(s0, u0 - eps))) / (2 * eps)).reshape(n, 1)
    return A, B

# Step 11 - lqr_gains
import numpy as np


def lqr_gains(A, B, Q, R, Q_final, horizon):
    """Backward Riccati recursion. Returns (K, P): gains K of shape (horizon, m, n) with u_t = -K[t] @ x_t, and
    cost-to-go matrices P of shape (horizon + 1, n, n) with P[horizon] = Q_final."""
    n, m = B.shape
    K = np.zeros((horizon, m, n))
    P = np.zeros((horizon + 1, n, n))

    P[horizon] = Q_final
    for t in range(horizon - 1, -1, -1):
        Pn = P[t + 1]
        K[t] = np.linalg.solve(R + B.T @ Pn @ B, B.T @ Pn @ A)
        P[t] = Q + A.T @ Pn @ (A - B @ K[t])
    
    return K, P

