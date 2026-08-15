"""Observation wrapper that builds a robot-centric occupancy grid."""

from collections import deque

import gym
import numpy as np


class GridObservationWrapper(gym.ObservationWrapper):
    """Add an egocentric grid generated from lidar and detected humans.

    In ``robot`` frame the robot is at the centre, +y is forward and +x is
    left. ``world`` frame is a fixed global grid defined by ``world_bounds``.
    The channels are free space, lidar hits, humans, goal, and robot.
    """

    CHANNELS = ("free", "obstacle", "human", "goal", "robot")

    def __init__(self, env, config):
        super().__init__(env)
        # Defaults also let copied configs from older checkpoints enable the wrapper.
        grid_config = getattr(config, "grid", None)
        self.resolution = float(getattr(grid_config, "resolution", 0.25))
        self.extent = float(getattr(grid_config, "extent", 5.0))
        self.keep_original = bool(getattr(grid_config, "keep_original", True))
        ob_space_config = getattr(config, "ob_space", None)
        default_frame = getattr(ob_space_config, "human_state_frame", "robot")
        self.frame = str(getattr(grid_config, "frame", default_frame)).lower()
        self.trajectory_enabled = bool(getattr(grid_config, "trajectory_enabled", False))
        self.history_frames = int(getattr(grid_config, "history_frames", 8))
        self.history_stride = int(getattr(grid_config, "history_stride", 1))
        self.trajectory_output_after = int(
            getattr(grid_config, "trajectory_output_after", self.history_frames)
        )

        if self.resolution <= 0 or self.extent <= 0:
            raise ValueError("grid.resolution and grid.extent must be positive")
        if self.frame not in ("robot", "world"):
            raise ValueError("grid.frame must be 'robot' or 'world'")
        if self.history_frames <= 0 or self.history_stride <= 0:
            raise ValueError("grid.history_frames and grid.history_stride must be positive")
        if self.trajectory_output_after <= 0:
            raise ValueError("grid.trajectory_output_after must be positive")

        if self.frame == "world":
            bounds = getattr(
                grid_config,
                "world_bounds",
                (-self.extent, self.extent, -self.extent, self.extent),
            )
            if len(bounds) != 4:
                raise ValueError("grid.world_bounds must be (x_min, x_max, y_min, y_max)")
            self.x_min, self.x_max, self.y_min, self.y_max = map(float, bounds)
        else:
            self.x_min = self.y_min = -self.extent
            self.x_max = self.y_max = self.extent
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("grid bounds must have min < max")

        self.grid_width = int(np.ceil((self.x_max - self.x_min) / self.resolution))
        self.grid_height = int(np.ceil((self.y_max - self.y_min) / self.resolution))
        self.max_grid_distance = np.hypot(
            self.x_max - self.x_min, self.y_max - self.y_min
        )
        grid_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(len(self.CHANNELS), self.grid_height, self.grid_width),
            dtype=np.float32,
        )

        spaces = dict(env.observation_space.spaces)
        if not self.keep_original:
            spaces.pop("spatial_edges", None)
            spaces.pop("point_clouds", None)
            spaces.pop("obstacle_vertices", None)
        spaces["occupancy_grid"] = grid_space
        if self.trajectory_enabled:
            trajectory_shape = (self.history_frames, self.grid_height, self.grid_width)
            spaces["human_trajectory_grid"] = gym.spaces.Box(
                low=0.0, high=1.0, shape=trajectory_shape, dtype=np.float32
            )
            spaces["robot_trajectory_grid"] = gym.spaces.Box(
                low=0.0, high=1.0, shape=trajectory_shape, dtype=np.float32
            )
            spaces["trajectory_valid"] = gym.spaces.Box(
                low=0.0, high=1.0, shape=(self.history_frames,), dtype=np.float32
            )
        self.observation_space = gym.spaces.Dict(spaces)
        history_capacity = (self.history_frames - 1) * self.history_stride + 1
        self._position_history = deque(maxlen=history_capacity)
        self._episode_frame = 0

    def reset(self, **kwargs):
        self._position_history.clear()
        self._episode_frame = 0
        return super().reset(**kwargs)

    def _point_to_cell(self, x, y):
        # Small tolerance prevents trigonometric float noise moving boundary points
        # into an adjacent cell (e.g. cos(pi / 2) being slightly negative).
        tolerance = 1e-6
        col = np.floor((x - self.x_min) / self.resolution + tolerance).astype(np.int64)
        # Row zero is +y: robot-forward in robot frame, world +y in world frame.
        row = np.floor((self.y_max - y) / self.resolution + tolerance).astype(np.int64)
        return row, col

    def _inside(self, row, col):
        return (row >= 0) & (row < self.grid_height) & (col >= 0) & (col < self.grid_width)

    def _robot_position(self, observation):
        robot_node = np.asarray(observation["robot_node"], dtype=np.float32).reshape(-1)
        if robot_node.size < 5:
            raise ValueError(
                "world grid and trajectory history require absolute robot_state "
                "[px, py, gx, gy, theta]"
            )
        return robot_node[:2]

    def _robot_theta(self, observation):
        robot_node = np.asarray(observation["robot_node"]).reshape(-1)
        return float(robot_node[4] if robot_node.size >= 5 else robot_node[2])

    def _world_to_robot_rotation(self, observation):
        theta = self._robot_theta(observation)
        angle = -(theta - np.pi / 2.0)
        return np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]], dtype=np.float32)

    def _humans_in_world_frame(self, observation):
        humans = np.asarray(observation.get("spatial_edges", []), dtype=np.float32)
        if humans.size == 0:
            return np.empty((0, 2), dtype=np.float32)
        humans = np.atleast_2d(humans)[:, :2]
        humans = humans[~np.all(np.isclose(humans, 15.0), axis=1)]

        source_frame = getattr(self.env.unwrapped.config.ob_space, "human_state_frame", "robot")
        if source_frame == "world":
            return humans + self._robot_position(observation)
        if source_frame == "robot":
            rotation = self._world_to_robot_rotation(observation)
            return humans @ rotation + self._robot_position(observation)
        raise ValueError("ob_space.human_state_frame must be 'robot' or 'world'")

    def _world_points_to_grid_frame(self, points, observation):
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if self.frame == "world":
            return points
        relative_points = points - self._robot_position(observation)
        return relative_points @ self._world_to_robot_rotation(observation).T

    def _humans_in_grid_frame(self, observation):
        return self._world_points_to_grid_frame(
            self._humans_in_world_frame(observation), observation
        )

    def _trajectory_observation(self, observation):
        self._episode_frame += 1
        self._position_history.append((
            self._robot_position(observation).copy(),
            self._humans_in_world_frame(observation).copy(),
        ))

        shape = (self.history_frames, self.grid_height, self.grid_width)
        human_grid = np.zeros(shape, dtype=np.float32)
        robot_grid = np.zeros(shape, dtype=np.float32)
        valid = np.zeros((self.history_frames,), dtype=np.float32)
        if self._episode_frame < self.trajectory_output_after:
            return human_grid, robot_grid, valid

        sampled = self._sampled_position_history()
        offset = self.history_frames - len(sampled)
        for index, (robot_world, humans_world) in enumerate(sampled, start=offset):
            robot_point = self._world_points_to_grid_frame(robot_world, observation)[0]
            robot_row, robot_col = self._point_to_cell(robot_point[0], robot_point[1])
            if self._inside(robot_row, robot_col):
                robot_grid[index, robot_row, robot_col] = 1.0

            human_points = self._world_points_to_grid_frame(humans_world, observation)
            if human_points.size:
                rows, cols = self._point_to_cell(human_points[:, 0], human_points[:, 1])
                inside = self._inside(rows, cols)
                human_grid[index, rows[inside], cols[inside]] = 1.0
            valid[index] = 1.0
        return human_grid, robot_grid, valid

    def _sampled_position_history(self):
        sampled = list(self._position_history)[::-self.history_stride]
        return sampled[:self.history_frames][::-1]

    def _human_history_union(self, observation):
        """Project retained human positions regardless of output warm-up."""
        history_grid = np.zeros((self.grid_height, self.grid_width), dtype=np.float32)
        for _, humans_world in self._sampled_position_history():
            human_points = self._world_points_to_grid_frame(humans_world, observation)
            if not human_points.size:
                continue
            rows, cols = self._point_to_cell(human_points[:, 0], human_points[:, 1])
            inside = self._inside(rows, cols)
            history_grid[rows[inside], cols[inside]] = 1.0
        return history_grid

    def _goal_in_grid_frame(self, observation):
        robot_node = np.asarray(observation["robot_node"], dtype=np.float32).reshape(-1)
        if robot_node.size >= 5:
            goal_offset = robot_node[2:4] - robot_node[:2]
        else:
            # Relative robot_node stores a world-frame goal offset.
            goal_offset = robot_node[:2]
        if self.frame == "world":
            return goal_offset + self._robot_position(observation)
        return self._world_to_robot_rotation(observation) @ goal_offset

    def _draw_lidar(self, grid, observation):
        point_cloud = np.asarray(observation.get("point_clouds", []), dtype=np.float32).reshape(-1)
        if point_cloud.size == 0:
            return

        angles = np.linspace(0.0, 2.0 * np.pi, point_cloud.size, endpoint=False)
        if self.frame == "world":
            angles = angles + self._robot_theta(observation)
        lidar_config = getattr(self.env.unwrapped.config, "lidar", None)
        max_range = float(getattr(lidar_config, "sensor_range", self.extent))
        distances = np.nan_to_num(point_cloud, nan=max_range, posinf=max_range, neginf=0.0)
        distances = np.clip(distances, 0.0, max_range)
        grid_distances = np.minimum(distances, self.max_grid_distance)

        # Sample each ray at cell-sized intervals and mark traversed cells as observed free.
        sample_count = int(np.ceil(self.max_grid_distance / self.resolution))
        samples = np.arange(sample_count + 1, dtype=np.float32) * self.resolution
        ray_distance = np.minimum(samples[:, None], grid_distances[None, :])
        valid_sample = samples[:, None] < grid_distances[None, :]
        if self.frame == "robot":
            x = -ray_distance * np.sin(angles)[None, :]
            y = ray_distance * np.cos(angles)[None, :]
        else:
            x = ray_distance * np.cos(angles)[None, :]
            y = ray_distance * np.sin(angles)[None, :]
            robot_position = self._robot_position(observation)
            x = x + robot_position[0]
            y = y + robot_position[1]
        rows, cols = self._point_to_cell(x, y)
        inside = self._inside(rows, cols) & valid_sample
        grid[0, rows[inside], cols[inside]] = 1.0

        # A reading shorter than the sensor maximum represents a lidar hit.
        hit = point_cloud < (max_range - 1e-4)
        if self.frame == "robot":
            hit_x = -distances[hit] * np.sin(angles[hit])
            hit_y = distances[hit] * np.cos(angles[hit])
        else:
            hit_x = distances[hit] * np.cos(angles[hit])
            hit_y = distances[hit] * np.sin(angles[hit])
            robot_position = self._robot_position(observation)
            hit_x = hit_x + robot_position[0]
            hit_y = hit_y + robot_position[1]
        hit_rows, hit_cols = self._point_to_cell(hit_x, hit_y)
        inside_hit = self._inside(hit_rows, hit_cols)
        grid[1, hit_rows[inside_hit], hit_cols[inside_hit]] = 1.0
        grid[0, hit_rows[inside_hit], hit_cols[inside_hit]] = 0.0

    def observation(self, observation):
        grid = np.zeros(
            (len(self.CHANNELS), self.grid_height, self.grid_width), dtype=np.float32
        )
        self._draw_lidar(grid, observation)

        humans = self._humans_in_grid_frame(observation)
        # Dummy/invisible humans use (15, 15); the visible count removes them reliably.
        visible_count = int(np.asarray(observation.get("detected_human_num", 0)).reshape(-1)[0])
        if humans.size and visible_count > 0:
            humans = humans[:visible_count]
            rows, cols = self._point_to_cell(humans[:, 0], humans[:, 1])
            inside = self._inside(rows, cols)
            grid[2, rows[inside], cols[inside]] = 1.0

        goal = self._goal_in_grid_frame(observation)
        goal_row, goal_col = self._point_to_cell(goal[0], goal[1])
        if self._inside(goal_row, goal_col):
            grid[3, goal_row, goal_col] = 1.0

        robot = self._robot_position(observation) if self.frame == "world" else np.zeros(2)
        robot_row, robot_col = self._point_to_cell(robot[0], robot[1])
        if self._inside(robot_row, robot_col):
            grid[4, robot_row, robot_col] = 1.0

        wrapped = dict(observation)
        if not self.keep_original:
            wrapped.pop("spatial_edges", None)
            wrapped.pop("point_clouds", None)
            wrapped.pop("obstacle_vertices", None)
        wrapped["occupancy_grid"] = grid
        if self.trajectory_enabled:
            human_trajectory, robot_trajectory, trajectory_valid = \
                self._trajectory_observation(observation)
            # Present the observed human trail in the regular human channel.
            # Keeping the temporal tensors below still allows policies to use age.
            grid[2] = np.maximum(grid[2], self._human_history_union(observation))
            wrapped["human_trajectory_grid"] = human_trajectory
            wrapped["robot_trajectory_grid"] = robot_trajectory
            wrapped["trajectory_valid"] = trajectory_valid

        # The base environments sometimes return a scalar or a flat list for a
        # Box declared as (1, N). Normalize those values at the wrapper boundary.
        for key, space in self.observation_space.spaces.items():
            if key not in wrapped or not isinstance(space, gym.spaces.Box):
                continue
            value = np.asarray(wrapped[key], dtype=space.dtype)
            if value.size == int(np.prod(space.shape)):
                wrapped[key] = value.reshape(space.shape)
        return wrapped
