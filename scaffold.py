"""
Optimal Control from Scratch: From Value Iteration to LQR on an Inverted Pendulum scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Optimal Control from Scratch: From Value Iteration to LQR on an Inverted Pendulum.

Story: one pendulum, four ways to choose its torque. A model counted from random rollouts
on a grid of cells and solved by value iteration; a quadratic value function fitted by
fitted value iteration; the linear quadratic regulator from the backward Riccati recursion
on the linearized dynamics; and LQR on a Kalman filter's estimate when the state is only
seen through a noisy sensor. Every controller is run on the same nonlinear simulator from
the same 20 starting states and scored by steps balanced (out of 500) and by cost.
Takes well under a minute on a CPU.
"""
import numpy as np

# One inverted pendulum is used in every step: a point mass on a rigid rod that turns about a pivot at its base.
# A state is (theta, omega): theta is the angle from upright in radians, omega is the angular velocity in rad/s.
GRAVITY = 9.81       # m/s^2
LENGTH = 0.8         # m, length of the rod
MASS = 0.5           # kg, the point mass at the end of the rod
FRICTION = 0.05      # N m s, friction at the pivot (it adds the torque -FRICTION * omega)
DT = 0.02            # s, length of one time step
THETA_FAIL = 0.6     # rad, the pendulum has fallen when abs(theta) > THETA_FAIL
TORQUES = np.array([-2.0, 0.0, 2.0])          # N m, the torques a discrete controller can choose from
Q_COST = np.array([[1.0, 0.0], [0.0, 0.1]])   # cost weights on theta^2 and omega^2
R_COST = np.array([[0.01]])                   # cost weight on torque^2
FALL_COST = 20.0     # extra cost paid once, on the step that makes the pendulum fall

GAMMA = 0.95         # discount factor of the two value-iteration methods
HORIZON = 500        # steps per run: 10 seconds
OMEGA_MAX = 3.0      # the velocity range covered by the grid is -OMEGA_MAX to OMEGA_MAX


def stage_cost(state, u):
    """Cost of applying torque u in a state: theta^2 + 0.1 * omega^2 + 0.01 * u^2."""
    state = np.asarray(state, dtype=float)
    u = np.asarray(u, dtype=float)
    return Q_COST[0, 0] * state[..., 0] ** 2 + Q_COST[1, 1] * state[..., 1] ** 2 + R_COST[0, 0] * u ** 2


def score(policy, starts):
    """Mean steps balanced and mean cost of a controller over the starting states."""
    runs = [run_policy(policy, s, HORIZON) for s in starts]
    return float(np.mean([r[0] for r in runs])), float(np.mean([r[1] for r in runs]))


def grid_controller(data, n, gamma=GAMMA):
    """Bin the transitions on an n x n grid, count a model, solve it, and return (controller, model facts)."""
    S, A, R, S2 = data
    P, Rm = estimate_model(discretize(S, n, n, OMEGA_MAX), A, R, discretize(S2, n, n, OMEGA_MAX), n * n + 1, len(TORQUES))
    V, table = value_iteration(P, Rm, gamma)
    untried = int(((P[:-1, :, -1] == 1.0) & (Rm[:-1] == -FALL_COST)).sum())
    return (lambda state, t: TORQUES[table[discretize(state, n, n, OMEGA_MAX)]]), untried, V


def main():
    rng = np.random.default_rng(0)
    starts = np.stack([rng.uniform(-0.3, 0.3, 20), rng.uniform(-0.5, 0.5, 20)], axis=1)
    summary = []

    # ---- 1. The pendulum without a controller ----
    print("[1] the pendulum: 20 starting states with |theta| <= 0.3 rad and |omega| <= 0.5 rad/s, 500 steps = 10 s")
    steps, cost = score(lambda state, t: 0.0, starts)
    print(f"    no torque:       falls after {steps:6.1f} steps on average")
    noise = np.random.default_rng(1)
    steps, cost = score(lambda state, t: TORQUES[noise.integers(len(TORQUES))], starts)
    print(f"    random torques:  falls after {steps:6.1f} steps on average")
    summary.append(("random torques", steps, cost))

    # ---- 2. A model from data, solved by value iteration ----
    data = collect_transitions(2000, 30, np.random.default_rng(0))
    fell = int((np.abs(data[3][:, 0]) > THETA_FAIL).sum())
    print(f"\n[2] model from data: {len(data[0])} transitions from 2000 random-torque episodes ({fell} ended in a fall)")
    print("    grid      cells   untried (cell, torque) pairs   steps balanced     cost")
    for n in (5, 9, 15, 21):
        controller, untried, V = grid_controller(data, n)
        steps, cost = score(controller, starts)
        print(f"    {n:>2} x {n:<2}   {n * n:>5}   {untried:>10}                     {steps:8.1f}      {cost:7.3f}")
        if n == 15:
            summary.append(("value iteration on a 15 x 15 grid", steps, cost))
            grid15 = controller
    print("    the same 15 x 15 grid with less data:")
    for episodes in (20, 100, 500):
        small = collect_transitions(episodes, 30, np.random.default_rng(0))
        controller, untried, V = grid_controller(small, 15)
        steps, cost = score(controller, starts)
        print(f"    {len(small[0]):>6} transitions   {untried:>4} untried pairs        {steps:8.1f}      {cost:7.3f}")

    # ---- 3. Fitted value iteration ----
    sample = data[0][np.random.default_rng(2).permutation(len(data[0]))[:500]]
    w = fitted_value_iteration(sample, GAMMA, 300)
    w_more = fitted_value_iteration(sample, GAMMA, 301)
    fvi = lambda state, t: TORQUES[np.argmax(lookahead_q(state, w, GAMMA)[0])]
    steps, cost = score(fvi, starts)
    print("\n[3] fitted value iteration: 500 sampled states, value = w . (1, theta^2, theta * omega, omega^2)")
    print(f"    weights after 300 iterations: {np.round(w, 2).tolist()}   largest change in iteration 301: {np.max(np.abs(w_more - w)):.1e}")
    print(f"    steps balanced {steps:.1f}   cost {cost:.3f}")
    summary.append(("fitted value iteration, 4 weights", steps, cost))

    # ---- 4. LQR on the linearized pendulum ----
    A, B = linearize(pendulum_step, [0.0, 0.0], 0.0)
    K, P = lqr_gains(A, B, Q_COST, R_COST, Q_COST, HORIZON)
    lqr = lqr_controller(K, u_max=2.0)
    steps, cost = score(lqr, starts)
    predicted = float(np.mean([s @ P[0] @ s for s in starts]))
    print("\n[4] LQR: linearize around upright, backward Riccati recursion over 500 steps")
    print(f"    A = {np.round(A, 5).tolist()}   B = {np.round(B, 5).ravel().tolist()}")
    print(f"    gain K[0] = {np.round(K[0], 3).ravel().tolist()}   K[480] = {np.round(K[480], 3).ravel().tolist()}   K[499] = {np.round(K[499], 3).ravel().tolist()}")
    print(f"    steps balanced {steps:.1f}   cost {cost:.3f}   cost predicted by x0' P[0] x0 on the linear model: {predicted:.3f}")
    summary.append(("LQR, torque limited to 2 N m", steps, cost))
    print("    harder starts, at rest:      theta0 = 0.40         0.45         0.50")
    for name, controller in (("grid 15 x 15", grid15), ("fitted value iteration", fvi), ("LQR", lqr)):
        runs = [run_policy(controller, [th, 0.0], HORIZON) for th in (0.40, 0.45, 0.50)]
        print(f"      {name:<24}" + "".join(f"   {r[0]:>3} steps {r[1]:5.1f}" if r[0] == HORIZON else f"   {r[0]:>3} steps  fell" for r in runs))

    # ---- 5. Noisy measurements: LQR on raw readings against LQR on a Kalman estimate ----
    W = np.diag([1e-6, 0.05 ** 2])
    V = np.diag([0.05 ** 2, 1.0 ** 2])
    print("\n[5] disturbances on the pendulum and a noisy sensor (0.05 rad on the angle, 1.0 rad/s on the velocity), 20 runs")
    print("                                             steps balanced     cost    mean squared estimation error")
    rows = (("LQR on the exact state", np.eye(2), 1e-18 * np.eye(2), False),
            ("LQR on raw sensor readings", np.eye(2), V, False),
            ("LQR on the Kalman filter estimate", np.eye(2), V, True),
            ("Kalman filter, angle sensor only", np.array([[1.0, 0.0]]), V[:1, :1], True))
    for name, C, V_used, use_filter in rows:
        runs = []
        for k, s in enumerate(starts):
            kf = KalmanFilter(A, B, C, W, V_used, [0.0, 0.0], np.eye(2))
            runs.append(run_lqg(lqr, kf, s, HORIZON, np.random.default_rng(100 + k), use_filter))
        steps, cost, err = (float(np.mean([r[j] for r in runs])) for j in range(3))
        print(f"    {name:<36}     {steps:8.1f}    {cost:7.3f}    {err:.4f}")
        summary.append((name + ", with noise", steps, cost))

    print("\nsummary (a cost marked * was cut short by falls)    steps balanced (of 500)     cost")
    for name, steps, cost in summary:
        print(f"  {name:<50} {steps:8.1f}          {cost:8.3f}{'' if steps == HORIZON else ' *'}")


if __name__ == "__main__":
    main()

