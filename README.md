# Optimal Control from Scratch: From Value Iteration to LQR on an Inverted Pendulum

Balance an inverted pendulum four ways, in NumPy, and measure which way does it best. You write a small simulator (angle, angular velocity, a torque, Euler integration), then treat it as a black box and learn a model of it from data: cut the continuous state into a grid of cells, collect transitions from seeded rollouts, and estimate transition probabilities and rewards by counting. Value iteration on that learned model gives a first controller. Fitted value iteration replaces the grid with a value function that is linear in a few features of the continuous state. Then you linearize the dynamics around upright with finite differences and solve the finite-horizon linear quadratic regulator (LQR) by the backward Riccati recursion, which gives one feedback gain per time step. Last, the controller loses direct access to the state: a Kalman filter estimates it from noisy sensor readings and LQR acts on the estimate. The final script prints how many steps each controller keeps the pendulum up and what it costs (random torques, the grid policy, fitted value iteration, LQR), and the cost under noisy measurements with and without the Kalman filter.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** pendulum_step
- [x] **2.** discretize
- [x] **3.** collect_transitions
- [x] **4.** estimate_model
- [x] **5.** value_iteration
- [x] **6.** run_policy
- [x] **7.** value_features
- [x] **8.** lookahead_q
- [x] **9.** fitted_value_iteration
- [x] **10.** linearize
- [x] **11.** lqr_gains
- [x] **12.** lqr_controller
- [x] **13.** KalmanFilter
- [x] **14.** run_lqg

---

Built on Deep-ML.
