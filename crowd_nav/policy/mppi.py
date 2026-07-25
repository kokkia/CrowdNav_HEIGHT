"""Model Predictive Path Integral controller for CrowdSim.

This is a CrowdSim-specific implementation of MPPI.  It keeps a warm-started
sequence of linear/angular velocity commands, samples noisy command sequences,
rolls them out with unicycle dynamics, and uses path-integral weights to update
the nominal sequence.  Humans are predicted with a constant-velocity model.
"""

import numpy as np

from crowd_nav.policy.policy import Policy


class MPPI(Policy):
    """Sampling-based local planner compatible with CrowdSim's test runner."""

    def __init__(self, config):
        super().__init__(config)
        self.name = "MPPI"
        cfg = getattr(config, "mppi", None)

        def value(name, default):
            return getattr(cfg, name, default) if cfg is not None else default

        self.dt = config.env.time_step
        self.horizon = int(value("horizon", 20))
        self.num_samples = int(value("num_samples", 1000))
        self.num_iterations = int(value("num_iterations", 1))
        self.lambda_ = float(value("lambda_", 1.0))
        self.sigma = np.asarray(
            [value("noise_sigma_v", 0.20), value("noise_sigma_w", 0.40)],
            dtype=np.float64,
        )
        self.exploration = float(value("exploration", 0.05))
        self.goal_weight = float(value("goal_weight", 1.0))
        self.terminal_goal_weight = float(value("terminal_goal_weight", 15.0))
        self.heading_weight = float(value("heading_weight", 0.4))
        self.collision_cost = float(value("collision_cost", 1000.0))
        self.discomfort_weight = float(value("discomfort_weight", 8.0))
        self.control_weight = float(value("control_weight", 0.05))
        self.control_change_weight = float(value("control_change_weight", 0.2))
        self.safety_margin = float(value("safety_margin", 0.05))
        self.visualization_num_samples = int(
            value("visualization_num_samples", 30)
        )

        if self.horizon <= 0 or self.num_samples <= 0 or self.num_iterations <= 0:
            raise ValueError("MPPI horizon, num_samples and num_iterations must be positive")

        self.v_min = float(config.robot.v_min)
        self.v_max = float(config.robot.v_max)
        self.w_min = float(config.robot.w_min)
        self.w_max = float(config.robot.w_max)
        dwa_cfg = getattr(config, "dwa", None)
        default_max_accel = getattr(dwa_cfg, "max_accel", 0.5)
        default_max_delta_yaw_rate = getattr(dwa_cfg, "max_delta_yaw_rate", 1.0)
        self.max_dv = float(value("max_accel", default_max_accel)) * self.dt
        self.max_dw = float(
            value("max_delta_yaw_rate", default_max_delta_yaw_rate)
        ) * self.dt
        self.robot_radius = float(config.robot.radius)
        self.discomfort_dist = float(config.reward.discomfort_dist)
        self.rng = np.random.RandomState(int(value("seed", config.env.seed)))
        self.nominal = np.zeros((self.horizon, 2), dtype=np.float64)
        self.last_weights = None
        self.last_costs = None
        self.last_trajectory = None
        self.last_sample_trajectories = np.empty(
            (0, self.horizon + 1, 3), dtype=np.float64
        )

    def reset(self, v=0.0, w=0.0):
        """Clear the warm start at the beginning of an episode."""
        self.nominal.fill(0.0)
        self.nominal[:, 0] = np.clip(v, self.v_min, self.v_max)
        self.nominal[:, 1] = np.clip(w, self.w_min, self.w_max)

    @staticmethod
    def _wrap_angle(angle):
        return (angle + np.pi) % (2.0 * np.pi) - np.pi

    def _limit_controls(self, controls, current_control):
        """Apply velocity and acceleration limits along every sampled sequence."""
        previous = np.broadcast_to(current_control, controls[:, 0].shape)
        for t in range(self.horizon):
            controls[:, t, 0] = np.clip(
                controls[:, t, 0], previous[:, 0] - self.max_dv,
                previous[:, 0] + self.max_dv,
            )
            controls[:, t, 1] = np.clip(
                controls[:, t, 1], previous[:, 1] - self.max_dw,
                previous[:, 1] + self.max_dw,
            )
            controls[:, t, 0] = np.clip(controls[:, t, 0], self.v_min, self.v_max)
            controls[:, t, 1] = np.clip(controls[:, t, 1], self.w_min, self.w_max)
            previous = controls[:, t]
        return controls

    def _obstacle_clearance(self, x, y, obstacles):
        """Signed clearance from a circular robot to axis-aligned rectangles."""
        if obstacles.size == 0:
            return np.full_like(x, np.inf)
        ox = obstacles[:, 0][None, :]
        oy = obstacles[:, 1][None, :]
        x2 = (obstacles[:, 0] + obstacles[:, 2])[None, :]
        y2 = (obstacles[:, 1] + obstacles[:, 3])[None, :]
        dx = np.maximum(np.maximum(ox - x[:, None], 0.0), x[:, None] - x2)
        dy = np.maximum(np.maximum(oy - y[:, None], 0.0), y[:, None] - y2)
        outside = np.hypot(dx, dy)
        inside = ((x[:, None] >= ox) & (x[:, None] <= x2)
                  & (y[:, None] >= oy) & (y[:, None] <= y2))
        signed = np.where(inside, -self.robot_radius, outside - self.robot_radius)
        return np.min(signed, axis=1)

    def _rollout_cost(self, initial_state, controls, env):
        count = controls.shape[0]
        x = np.full(count, initial_state[0], dtype=np.float64)
        y = np.full(count, initial_state[1], dtype=np.float64)
        theta = np.full(count, initial_state[2], dtype=np.float64)
        goal = np.asarray([env.robot.gx, env.robot.gy], dtype=np.float64)
        obstacles = np.asarray(getattr(env, "cur_obstacles", []), dtype=np.float64)
        obstacles = obstacles.reshape((-1, 4)) if obstacles.size else np.empty((0, 4))
        humans = list(getattr(env, "humans", []))
        costs = np.zeros(count, dtype=np.float64)
        trajectories = np.empty((count, self.horizon + 1, 3), dtype=np.float64)
        trajectories[:, 0] = np.stack((x, y, theta), axis=1)
        previous_control = np.broadcast_to(initial_state[3:5], (count, 2))

        for t in range(self.horizon):
            v = controls[:, t, 0]
            w = controls[:, t, 1]
            dtheta = w * self.dt
            straight = np.abs(w) < 1e-6
            next_x = x + v * np.cos(theta) * self.dt
            next_y = y + v * np.sin(theta) * self.dt
            turning = ~straight
            next_x[turning] = x[turning] + v[turning] / w[turning] * (
                np.sin(theta[turning] + dtheta[turning]) - np.sin(theta[turning])
            )
            next_y[turning] = y[turning] - v[turning] / w[turning] * (
                np.cos(theta[turning] + dtheta[turning]) - np.cos(theta[turning])
            )
            x, y = next_x, next_y
            theta = self._wrap_angle(theta + dtheta)
            trajectories[:, t + 1] = np.stack((x, y, theta), axis=1)

            goal_dist = np.hypot(goal[0] - x, goal[1] - y)
            costs += self.goal_weight * goal_dist * self.dt
            delta_control = controls[:, t] - previous_control
            costs += self.control_weight * (v * v + 0.2 * w * w) * self.dt
            costs += self.control_change_weight * np.sum(delta_control * delta_control, axis=1)
            previous_control = controls[:, t]

            min_clearance = self._obstacle_clearance(x, y, obstacles)
            if getattr(self.config.sim, "borders", False):
                arena = float(self.config.sim.arena_size)
                border_clearance = np.minimum(arena - np.abs(x), arena - np.abs(y)) - self.robot_radius
                min_clearance = np.minimum(min_clearance, border_clearance)

            prediction_time = (t + 1) * self.dt
            for human in humans:
                hx = human.px + human.vx * prediction_time
                hy = human.py + human.vy * prediction_time
                clearance = np.hypot(x - hx, y - hy) - self.robot_radius - human.radius
                min_clearance = np.minimum(min_clearance, clearance)

            collision = min_clearance <= self.safety_margin
            costs += self.collision_cost * collision
            discomfort = np.maximum(
                self.discomfort_dist + self.safety_margin - min_clearance, 0.0
            )
            costs += self.discomfort_weight * discomfort * discomfort

        terminal_dist = np.hypot(goal[0] - x, goal[1] - y)
        goal_heading = np.arctan2(goal[1] - y, goal[0] - x)
        costs += self.terminal_goal_weight * terminal_dist
        costs += self.heading_weight * np.abs(self._wrap_angle(goal_heading - theta))
        return costs, trajectories

    def _optimize(self, initial_state, env):
        current_control = initial_state[3:5]
        nominal = self.nominal.copy()
        for _ in range(self.num_iterations):
            noise = self.rng.normal(
                0.0, self.sigma,
                size=(self.num_samples, self.horizon, 2),
            )
            controls = nominal[None, :, :] + noise
            random_count = int(self.num_samples * self.exploration)
            if random_count:
                controls[-random_count:, :, 0] = self.rng.uniform(
                    self.v_min, self.v_max, (random_count, self.horizon)
                )
                controls[-random_count:, :, 1] = self.rng.uniform(
                    self.w_min, self.w_max, (random_count, self.horizon)
                )
            controls[0] = nominal
            controls = self._limit_controls(controls, current_control)
            costs, sampled_trajectories = self._rollout_cost(
                initial_state, controls, env
            )
            shifted = costs - np.min(costs)
            weights = np.exp(-shifted / max(self.lambda_, 1e-8))
            weight_sum = np.sum(weights)
            if not np.isfinite(weight_sum) or weight_sum <= 0.0:
                weights = np.full(self.num_samples, 1.0 / self.num_samples)
            else:
                weights /= weight_sum
            nominal = np.sum(weights[:, None, None] * controls, axis=0)
            nominal = self._limit_controls(nominal[None], current_control)[0]
            self.last_costs = costs
            self.last_weights = weights

        path_count = min(self.visualization_num_samples, self.num_samples)
        if path_count > 0:
            top_indices = np.argsort(weights)[-path_count:][::-1]
            self.last_sample_trajectories = sampled_trajectories[top_indices].copy()
        else:
            self.last_sample_trajectories = np.empty(
                (0, self.horizon + 1, 3), dtype=np.float64
            )

        _, optimal_trajectories = self._rollout_cost(
            initial_state, nominal[None, :, :], env
        )
        self.last_trajectory = optimal_trajectories[0]
        return nominal

    def _discrete_action(self, env, desired_control):
        if self.config.env.action_space != "discrete":
            raise ValueError("MPPI currently requires env.action_space == 'discrete'")
        current = np.asarray(
            getattr(env, "desiredVelocity", [env.robot.v, env.robot.w]),
            dtype=np.float64,
        )
        best_action = None
        best_error = np.inf
        for action, delta in env.action_convert.items():
            candidate = current + np.asarray(delta, dtype=np.float64)
            candidate[0] = np.clip(candidate[0], self.v_min, self.v_max)
            candidate[1] = np.clip(candidate[1], self.w_min, self.w_max)
            error = ((candidate[0] - desired_control[0]) / max(self.sigma[0], 1e-6)) ** 2
            error += ((candidate[1] - desired_control[1]) / max(self.sigma[1], 1e-6)) ** 2
            if error < best_error:
                best_error = error
                best_action = int(action)
        return best_action

    def predict(self, env):
        """Plan from the simulator state and return the legacy planner tuple."""
        if getattr(env, "step_counter", 0) == 0:
            self.reset(env.robot.v, env.robot.w)
        initial_state = np.asarray(
            [env.robot.px, env.robot.py, env.robot.theta, env.robot.v, env.robot.w],
            dtype=np.float64,
        )
        nominal = self._optimize(initial_state, env)
        action = self._discrete_action(env, nominal[0])
        selected_delta = np.asarray(env.action_convert[action], dtype=np.float64)
        selected_control = initial_state[3:5] + selected_delta
        selected_control[0] = np.clip(selected_control[0], self.v_min, self.v_max)
        selected_control[1] = np.clip(selected_control[1], self.w_min, self.w_max)

        self.nominal[:-1] = nominal[1:]
        self.nominal[-1] = nominal[-1]
        current_after = self.last_trajectory[1].copy()
        return selected_control, self.last_trajectory.copy(), current_after, action
