import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import gym
import numpy as np

# Allow both ``python -m pytest ...`` and direct execution from the repository root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from crowd_sim.envs.grid_observation_wrapper import GridObservationWrapper


class DummyCrowdEnv(gym.Env):
    def __init__(self):
        self.config = SimpleNamespace(
            ob_space=SimpleNamespace(human_state_frame="robot"),
            lidar=SimpleNamespace(sensor_range=5.0),
        )
        self.observation_space = gym.spaces.Dict({
            "robot_node": gym.spaces.Box(-np.inf, np.inf, (1, 5), dtype=np.float32),
            "spatial_edges": gym.spaces.Box(-np.inf, np.inf, (2, 4), dtype=np.float32),
            "point_clouds": gym.spaces.Box(0.0, 5.0, (1, 4), dtype=np.float32),
            "detected_human_num": gym.spaces.Box(0.0, 2.0, (1,), dtype=np.float32),
        })


def make_config(keep_original=True, frame="robot", world_bounds=(-2.0, 2.0, -2.0, 2.0),
                trajectory_enabled=False, history_frames=3, history_stride=1,
                trajectory_output_after=3):
    return SimpleNamespace(grid=SimpleNamespace(
        resolution=1.0,
        extent=2.0,
        frame=frame,
        world_bounds=world_bounds,
        keep_original=keep_original,
        trajectory_enabled=trajectory_enabled,
        history_frames=history_frames,
        history_stride=history_stride,
        trajectory_output_after=trajectory_output_after,
    ))


def robot_frame_observation():
    return {
        # theta=0 faces world +x; a goal at world (1, 0) is robot-frame (0, 1).
        "robot_node": np.array([[0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        "spatial_edges": np.array([[0.0, 1.0, 0.0, 0.0],
                                   [15.0, 15.0, 0.0, 0.0]], dtype=np.float32),
        "point_clouds": np.array([[1.0, 5.0, 5.0, 5.0]], dtype=np.float32),
        "detected_human_num": np.array([1.0], dtype=np.float32),
    }


def world_frame_observation():
    return {
        # Robot is at world (-1, 0), facing +y. Goal and human are at (-1, 1).
        "robot_node": np.array([[-1.0, 0.0, -1.0, 1.0, np.pi / 2]], dtype=np.float32),
        "spatial_edges": np.array([[0.0, 1.0, 0.0, 0.0],
                                   [15.0, 15.0, 0.0, 0.0]], dtype=np.float32),
        "point_clouds": np.array([[1.0, 5.0, 5.0, 5.0]], dtype=np.float32),
        "detected_human_num": np.array([1.0], dtype=np.float32),
    }


def test_grid_projects_lidar_human_and_goal():
    wrapper = GridObservationWrapper(DummyCrowdEnv(), make_config())
    result = wrapper.observation(robot_frame_observation())
    grid = result["occupancy_grid"]

    assert grid.shape == (5, 4, 4)
    assert grid[1, 1, 2] == 1.0
    assert grid[2, 1, 2] == 1.0
    assert grid[3, 1, 2] == 1.0
    assert grid[4, 2, 2] == 1.0
    assert wrapper.observation_space.contains(result)


def test_grid_can_drop_raw_spatial_inputs():
    wrapper = GridObservationWrapper(DummyCrowdEnv(), make_config(keep_original=False))
    assert "occupancy_grid" in wrapper.observation_space.spaces
    assert "spatial_edges" not in wrapper.observation_space.spaces
    assert "point_clouds" not in wrapper.observation_space.spaces


def test_world_grid_uses_absolute_positions_when_robot_rotates():
    wrapper = GridObservationWrapper(DummyCrowdEnv(), make_config(frame="world"))
    grid = wrapper.observation(world_frame_observation())["occupancy_grid"]
    assert grid[1, 1, 1] == 1.0
    assert grid[2, 1, 1] == 1.0
    assert grid[3, 1, 1] == 1.0
    assert grid[4, 2, 1] == 1.0


def test_trajectory_mode_emits_history_after_configured_frames():
    config = make_config(frame="world", trajectory_enabled=True)
    wrapper = GridObservationWrapper(DummyCrowdEnv(), config)

    results = []
    for robot_x in (-1.0, 0.0, 1.0):
        observation = world_frame_observation()
        observation["robot_node"] = np.array(
            [[robot_x, 0.0, robot_x, 1.0, np.pi / 2]], dtype=np.float32
        )
        results.append(wrapper.observation(observation))

    assert results[0]["trajectory_valid"].sum() == 0
    assert results[1]["trajectory_valid"].sum() == 0
    # Human-channel visualization grows during the output warm-up period too.
    assert np.count_nonzero(results[0]["occupancy_grid"][2]) == 1
    assert np.count_nonzero(results[1]["occupancy_grid"][2]) == 2
    result = results[2]
    assert result["trajectory_valid"].tolist() == [1.0, 1.0, 1.0]
    assert result["robot_trajectory_grid"][0, 2, 1] == 1.0
    assert result["robot_trajectory_grid"][1, 2, 2] == 1.0
    assert result["robot_trajectory_grid"][2, 2, 3] == 1.0
    assert result["human_trajectory_grid"][0, 1, 1] == 1.0
    assert result["human_trajectory_grid"][1, 1, 2] == 1.0
    assert result["human_trajectory_grid"][2, 1, 3] == 1.0
    # The standard human channel contains the complete observed trail.
    assert result["occupancy_grid"][2, 1, 1] == 1.0
    assert result["occupancy_grid"][2, 1, 2] == 1.0
    assert result["occupancy_grid"][2, 1, 3] == 1.0
    assert wrapper.observation_space.contains(result)


def visualize_test_grids(save_figure=None, show=True):
    from matplotlib import pyplot as plt

    robot_wrapper = GridObservationWrapper(DummyCrowdEnv(), make_config(frame="robot"))
    robot_grid = robot_wrapper.observation(robot_frame_observation())["occupancy_grid"]

    history_frames = len(GridObservationWrapper.CHANNELS)
    history_config = make_config(
        frame="world", world_bounds=(-3.0, 3.0, -3.0, 3.0),
        trajectory_enabled=True, history_frames=history_frames,
        trajectory_output_after=history_frames)
    history_wrapper = GridObservationWrapper(DummyCrowdEnv(), history_config)
    history_result = None
    for robot_x in np.linspace(-2.0, 2.0, history_frames):
        observation = world_frame_observation()
        observation["robot_node"] = np.array(
            [[robot_x, 0.0, robot_x, 1.0, np.pi / 2]], dtype=np.float32
        )
        history_result = history_wrapper.observation(observation)

    cases = (
        ("robot frame", robot_grid),
        ("world frame + human trajectory", history_result["occupancy_grid"]),
    )
    color_maps = ("Blues", "Greys", "Reds", "Greens", "Purples")
    figure, axes = plt.subplots(2, len(GridObservationWrapper.CHANNELS), figsize=(15, 6))

    for row, (frame_name, grid) in enumerate(cases):
        for channel, channel_name in enumerate(GridObservationWrapper.CHANNELS):
            axis = axes[row, channel]
            axis.imshow(grid[channel], vmin=0.0, vmax=1.0,
                        cmap=color_maps[channel], interpolation="nearest")
            axis.set_title("{}\n{} (cells={})".format(
                frame_name, channel_name, int(np.count_nonzero(grid[channel]))))
            axis.set_xticks(np.arange(-0.5, grid.shape[2], 1), minor=True)
            axis.set_yticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
            axis.grid(which="minor", color="gray", linewidth=0.5)
            axis.tick_params(which="both", bottom=False, left=False,
                             labelbottom=False, labelleft=False)

    figure.suptitle("GridObservationWrapper: human trajectory in human channel")
    figure.tight_layout()
    if save_figure is not None:
        output_path = Path(save_figure)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(str(output_path), dpi=150, bbox_inches="tight")
        print("Saved grid visualization to {}".format(output_path))
    if show:
        plt.show()
    else:
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test and visualize the grid observation wrapper")
    parser.add_argument("--no-visualize", action="store_true",
                        help="run assertions without opening a visualization window")
    parser.add_argument("--save-figure", default=None,
                        help="save all grid channels to a PNG or other image file")
    args = parser.parse_args()

    tests = (
        test_grid_projects_lidar_human_and_goal,
        test_grid_can_drop_raw_spatial_inputs,
        test_world_grid_uses_absolute_positions_when_robot_rotates,
        test_trajectory_mode_emits_history_after_configured_frames,
    )
    for test in tests:
        test()
        print("PASS: {}".format(test.__name__))
    print("All {} grid observation wrapper tests passed.".format(len(tests)))
    if not args.no_visualize or args.save_figure is not None:
        visualize_test_grids(save_figure=args.save_figure, show=not args.no_visualize)
