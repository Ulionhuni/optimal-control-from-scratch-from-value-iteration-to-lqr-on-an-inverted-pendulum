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

# Step 4 - estimate_model
import numpy as np


def estimate_model(s_idx, a_idx, rewards, s2_idx, n_states, n_actions):
    """Count transitions into P (n_states, n_actions, n_states) and average rewards into R (n_states, n_actions).
    Unvisited pairs lead to the last state with reward -FALL_COST; the last state is terminal with reward 0."""
    s = np.asarray(s_idx, dtype=int)
    a = np.asarray(a_idx, dtype=int)
    s2 = np.asarray(s2_idx, dtype=int)
    r = np.asarray(rewards, dtype=float)
    fallen = n_states - 1 

    # Counting 
    counts = np.zeros((n_states, n_actions, n_states))
    np.add.at(counts, (s, a, s2), 1.0)
    r_sum = np.zeros((n_states, n_actions))
    np.add.at(r_sum, (s, a), r)

    visits = counts.sum(axis=2) # N(s, a)
    seen = visits > 0
    
    # Visited pairs: empirical frequencies and mean rewards
    # Unvisited pairs: pessimistic default.
    P = np.zeros((n_states, n_actions, n_states))
    R = np.full((n_states, n_actions), -FALL_COST)
    P[seen] = counts[seen] / visits[seen][:, None]
    R[seen] = r_sum[seen] / visits[seen]
    P[~seen, fallen] = 1.0

    # The fallen state is terminal
    P[fallen] = 0.0
    P[fallen, :, fallen] = 1.0
    R[fallen] = 0.0

    return P, R

# Step 5 - value_iteration
import numpy as np


def value_iteration(P, R, gamma, tol=1e-6):
    """Synchronous value iteration from V = 0 until the largest change in a sweep is below tol.
    Returns (V, policy): V has shape (n_states,), policy is the greedy action per state for that V."""
    P = np.asarray(P, dtype=float)
    R = np.asarray(R, dtype=float)
    V = np.zeros(P.shape[0])

    while True: 
        Q = R + gamma * (P @ V)
        V_new = Q.max(axis=1)
        delta = np.max(np.abs(V_new - V))
        V = V_new
        if delta < tol:
            break
        
    Q = R + gamma * (P @ V)
    policy = np.argmax(Q, axis=1).astype(int)
    return V, policy

# Step 6 - run_policy
import numpy as np


def run_policy(policy, s0, max_steps):
    """Run policy(state, t) in the simulator from s0 until the pendulum falls or max_steps torques were applied.
    Returns (steps, cost): the number of torques applied and the summed stage_cost of those steps."""
    state = np.array(s0, dtype=float)
    cost = 0.0
    t = 0

    while t < max_steps and abs(state[0]) <= THETA_FAIL:
        u = policy(state.copy(), t)
        cost += float(stage_cost(state, u))
        state = pendulum_step(state, u)
        t += 1
    
    return int(t), float(cost)

# Step 7 - value_features
import numpy as np


def value_features(states):
    """Features (1, theta^2, theta * omega, omega^2) for each state: float array (N, 4). A single state gives (1, 4)."""
    s = np.atleast_2d(np.asarray(states, dtype=float))
    theta, omega = s[:, 0], s[:, 1]
    return np.column_stack([np.ones_like(theta), theta**2, theta * omega, omega**2])

# Step 8 - lookahead_q
import numpy as np


def lookahead_q(states, w, gamma):
    """Q[i, a] = -stage_cost(s_i, TORQUES[a]) + (gamma * value of the next state, or -FALL_COST if it has fallen).
    The value of a state is value_features(state) @ w. Returns a float array (N, len(TORQUES))."""
    s = np.atleast_2d(np.asarray(states, dtype=float))
    w = np.asarray(w, dtype=float)
    N, n_a = s.shape[0], len(TORQUES)
    Q = np.empty((N, n_a))

    for a, u in enumerate(TORQUES):
        s2 = pendulum_step(s, u)
        cost = np.array([stage_cost(si, u) for si in s], dtype=float)
        fallen = np.abs([s2[:, 0]]) > THETA_FAIL
        future = np.where(fallen, -FALL_COST, gamma * (value_features(s2) @ w))
        Q[:, a] = -cost + future
    
    return Q

# Step 9 - fitted_value_iteration
import numpy as np


def fitted_value_iteration(states, gamma, n_iters):
    """Start from w = 0; n_iters times: targets y = max over torques of lookahead_q(states, w, gamma), then
    w = least-squares fit of value_features(states) @ w to y. Returns w, a float array (4,)."""
    s = np.asarray(states, dtype=float)
    phi = value_features(s)
    w = np.zeros(4)

    for _ in range(n_iters):
        y = lookahead_q(s, w, gamma).max(axis=1) # Bellman targets
        w, *_ = np.linalg.lstsq(phi, y, rcond=None) # project onto span(phi)

    return np.asarray(w, dtype=float)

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

# Step 12 - lqr_controller
import numpy as np


def lqr_controller(gains, u_max=None):
    """Return policy(state, t) that gives u = -gains[t] @ state as a float, limited to [-u_max, u_max] when
    u_max is not None."""
    gains = np.asarray(gains, dtype=float)

    def policy(state, t):
        x = np.asarray(state, dtype=float)
        u = -(gains[t] @ x)[0]
        if u_max is not None:
            u = np.clip(u, -u_max, u_max)
        return float(u)
    
    return policy

# Step 13 - KalmanFilter
import numpy as np


class KalmanFilter:
    """Gaussian belief (x, Sigma) for x' = A x + B u + w, y = C x + v, with cov(w) = W and cov(v) = V."""

    def __init__(self, A, B, C, W, V, x0, Sigma0):
        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.C = np.array(C, dtype=float)
        self.W = np.array(W, dtype=float)
        self.V = np.array(V, dtype=float)
        self.x = np.array(x0, dtype=float)
        self.Sigma = np.array(Sigma0, dtype=float)

    def predict(self, u):
        """x <- A x + B u, Sigma <- A Sigma A^T + W. Returns the new x."""
        u = np.atleast_1d(np.asarray(u, dtype=float))       
        self.x = self.A @ self.x + self.B @ u
        self.Sigma = self.A @ self.Sigma @ self.A.T + self.W
        return self.x


    def update(self, y):
        """K = Sigma C^T (C Sigma C^T + V)^-1, x <- x + K (y - C x), Sigma <- (I - K C) Sigma. Returns the new x."""
        y = np.atleast_1d(np.asarray(y, dtype=float))       
        S = self.C @ self.Sigma @ self.C.T + self.V          # innovation covariance (p, p)
        K = np.linalg.solve(S.T, (self.Sigma @ self.C.T).T).T   # = Sigma @ C^T @  S^-1, shape (n, p)
        self.x = self.x + K @ (y - self.C @ self.x)
        n = self.x.shape[0]
        self.Sigma = (np.eye(n) - K @ self.C) @ self.Sigma
        return self.x

# Step 14 - run_lqg
import numpy as np


def run_lqg(controller, kf, s0, n_steps, rng, use_filter=True):
    """Simulate the pendulum with process noise (cov kf.W) and a noisy sensor (kf.C, cov kf.V). The controller
    acts on the Kalman estimate (use_filter=True) or on the raw reading (use_filter=False).
    Returns (steps, cost, est_error)."""
    state = np.array(s0, dtype=float)
    p = kf.C.shape[0]
    meas_std = np.sqrt(np.diag(kf.V))
    proc_std = np.sqrt(np.diag(kf.W))

    cost = 0.0
    err_total = 0.0
    steps = 0

    for t in range(n_steps):
        if abs(state[0]) > THETA_FAIL: # fallen?
            break

        y = kf.C @ state + meas_std * rng.standard_normal(p) # measure (draw #1)

        if use_filter: # estimate
            estimate = np.array(kf.update(y), dtype=float)
        else:
            estimate = np.array(y, dtype=float)

        err_total += float(np.sum((estimate - state) ** 2)) # estimation error

        u = controller(estimate.copy(), t) # act on the estimate,
        cost += float(stage_cost(state, u)) # pay for the true state

        state = pendulum_step(state, u) + proc_std * rng.standard_normal(2) # move (draw #2)

        if use_filter: # predict
            kf.predict(u)

        steps += 1

    est_error = err_total / steps if steps > 0 else 0.0
    return int(steps), float(cost), float(est_error)

