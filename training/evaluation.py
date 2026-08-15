import numpy as np
import torch

from crowd_sim.envs.utils.info import *
from training.networks import utils


class GridObservationVisualizer:
    """Live view of every occupancy-grid channel."""

    CHANNEL_NAMES = ("free", "obstacle", "human", "goal", "robot")
    COLOR_MAPS = ("Blues", "Greys", "Reds", "Greens", "Purples")

    def __init__(self, observation):
        from matplotlib import pyplot as plt

        self.plt = plt
        self.plt.ion()
        grid = self._numpy_grid(observation['occupancy_grid'])
        channel_count = grid.shape[0]
        columns = 3
        rows = int(np.ceil(channel_count / columns))
        self.figure, axes = self.plt.subplots(rows, columns, figsize=(12, 7))
        self.axes = np.asarray(axes).reshape(-1)
        self.images = []

        initial_grid = grid
        for channel in range(channel_count):
            axis = self.axes[channel]
            name = self.CHANNEL_NAMES[channel] if channel < len(self.CHANNEL_NAMES) else "channel_{}".format(channel)
            color_map = self.COLOR_MAPS[channel] if channel < len(self.COLOR_MAPS) else "viridis"
            image = axis.imshow(initial_grid[channel], vmin=0.0, vmax=1.0,
                                cmap=color_map, interpolation="nearest")
            axis.set_title(name)
            axis.set_xticks([])
            axis.set_yticks([])
            self.images.append(image)
        for axis in self.axes[channel_count:]:
            axis.set_visible(False)
        self.figure.suptitle("Occupancy grid channels")
        self.figure.tight_layout()

        self.update(observation)

    @staticmethod
    def _numpy_grid(grid):
        if torch.is_tensor(grid):
            grid = grid.detach().cpu().numpy()
        grid = np.asarray(grid)
        if grid.ndim == 4:
            grid = grid[0]
        if grid.ndim != 3:
            raise ValueError("occupancy_grid must have shape (C,H,W) or (N,C,H,W)")
        return grid

    def update(self, observation):
        grid = self._numpy_grid(observation['occupancy_grid'])
        for channel, image in enumerate(self.images):
            image.set_data(grid[channel])
            self.axes[channel].set_title("{} (cells={})".format(
                self.CHANNEL_NAMES[channel], int(np.count_nonzero(grid[channel]))))
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()

        self.plt.pause(0.001)

    def close(self):
        self.plt.close(self.figure)


def evaluate(actor_critic, eval_envs, num_processes, device, config, logging, test_args):
    """Evaluate the policy model (actor_critic) in multiple testing episodes.

        Parameters:
        actor_critic : torch.nn.Module
            The policy model to evaluate.
        eval_envs : VecEnv
            The vectorized environments for evaluation.
        num_processes : int
            Number of parallel environments to run.
        device : torch.device
            Device for running evaluation (CPU or CUDA).
        config : Config
            Configuration object with environment and training settings.
        logging : logging.Logger
            Logger for evaluation information.
        test_args : argparse.Namespace
            Additional testing arguments like visualization options.
        """

    test_size = config.env.test_size

    eval_episode_rewards = []

    # initialize the RNN hidden states
    eval_recurrent_hidden_states = {}
    if config.robot.policy in ['srnn', 'dsrnn_obs_pc', 'dsrnn_obs_vertex']:
        node_num = 1
        edge_num = actor_critic.base.human_num + 1 + actor_critic.base.obs_num
        eval_recurrent_hidden_states['human_node_rnn'] = torch.zeros(num_processes, node_num,
                                                                     config.SRNN.human_node_rnn_size,
                                                                     device=device)

        eval_recurrent_hidden_states['human_human_edge_rnn'] = torch.zeros(num_processes, edge_num,
                                                                           config.SRNN.human_node_rnn_size,
                                                                           device=device)

    else:
        eval_recurrent_hidden_states['rnn'] = torch.zeros(num_processes, 1, config.SRNN.human_node_rnn_size,
                                                          device=device)

    eval_masks = torch.zeros(num_processes, 1, device=device)

    # initialize testing metrics
    success_times = []
    collision_times = []
    timeout_times = []
    path_lengths = []

    success = 0
    collision = 0
    collision_human = 0
    collision_obs = 0
    collision_wall = 0

    timeout = 0
    too_close_ratios = []
    min_dist = []
    cumulative_rewards = []

    collision_cases = []
    collision_human_cases = []
    collision_obs_cases = []
    collision_wall_cases = []

    timeout_cases = []
    gamma = 0.99
    baseEnv = eval_envs.venv.envs[0].env

    t = 0

    obs = eval_envs.reset()
    grid_visualizer = None
    if getattr(test_args, 'visualize_grid', False):
        if 'occupancy_grid' not in obs:
            raise ValueError('--visualize_grid requires occupancy_grid in the observation')
        grid_visualizer = GridObservationVisualizer(obs)

    # the main testing loop
    for k in range(test_size):
        t += 1
        done = False
        rewards = []
        stepCounter = 0
        episode_rew = 0

        global_time = 0.0
        path = 0.0
        too_close = 0.

        last_pos = obs['robot_node'][0, 0, 0:2].cpu().numpy()  # robot px, py

        while not done:
            stepCounter = stepCounter + 1
            # given observation, forward the robot policy to get action
            planner_policy = getattr(
                test_args, 'policy',
                'dwa' if getattr(test_args, 'dwa', False) else 'learned')
            if planner_policy == 'learned':
                with torch.no_grad():
                    _, action, _, eval_recurrent_hidden_states = actor_critic.act(
                        obs,
                        eval_recurrent_hidden_states,
                        eval_masks,
                        deterministic=True)
                if test_args.visualize and getattr(test_args, 'visualize_attention', False):
                    hh_attn = getattr(actor_critic.base, 'last_hh_attn', None)
                    hr_attn = getattr(actor_critic.base, 'last_hr_attn', None)
                    hh_attn = hh_attn[0].cpu().numpy() if hh_attn is not None else None
                    hr_attn = hr_attn[0].squeeze(-1).cpu().numpy() if hr_attn is not None else None
                    baseEnv.set_attention_weights(
                        hh_attn=hh_attn,
                        hr_attn=hr_attn,
                        threshold=getattr(test_args, 'attention_threshold', 0.15),
                        top_k=getattr(test_args, 'attention_top_k', 1))
            else:  # for DWA and MPPI
                u, predicted_trajectory, curr_state, action = actor_critic.predict(eval_envs.venv.envs[0].env)
                if planner_policy == 'mppi':
                    # The 2-D renderers consume these on the immediately
                    # following render call and remove the artists afterward.
                    baseEnv.mppi_sample_trajectories = actor_critic.last_sample_trajectories
                    baseEnv.mppi_optimal_trajectory = predicted_trajectory


            if not done:
                global_time = baseEnv.global_time
            if test_args.visualize:
                eval_envs.render()

            # step the environment to get reward and next obs
            obs, rew, done, infos = eval_envs.step(action)
            if grid_visualizer is not None:
                grid_visualizer.update(obs)

            path = path + np.linalg.norm(obs['robot_node'][0, 0, :2].cpu().numpy() - last_pos)

            last_pos = obs['robot_node'][0, 0, :2].cpu().numpy()

            rewards.append(rew)

            if isinstance(infos[0]['info'], Danger):
                too_close = too_close + 1
                min_dist.append(infos[0]['info'].min_dist)

            episode_rew += rew[0]

            eval_masks = torch.tensor(
                [[0.0] if done_ else [1.0] for done_ in done],
                dtype=torch.float32,
                device=device)

            for info in infos:
                if 'episode' in info.keys():
                    eval_episode_rewards.append(info['episode']['r'])

        print('')
        print('Reward={}'.format(episode_rew))
        print('Episode', k, 'ends in', stepCounter)
        path_lengths.append(path)
        too_close_ratios.append(too_close / stepCounter * 100)

        if isinstance(infos[0]['info'], ReachGoal):
            success += 1
            success_times.append(global_time)
            print('Success')
        elif isinstance(infos[0]['info'], CollisionHuman):
            collision += 1
            collision_cases.append(k)
            collision_times.append(global_time)
            collision_human += 1
            collision_human_cases.append(k)
            print('Collision with human')
        elif isinstance(infos[0]['info'], CollisionObs):
            collision += 1
            collision_cases.append(k)
            collision_times.append(global_time)
            collision_obs += 1
            collision_obs_cases.append(k)
            print('Collision with obstacle')
        elif isinstance(infos[0]['info'], CollisionWall):
            collision += 1
            collision_cases.append(k)
            collision_times.append(global_time)
            collision_wall += 1
            collision_wall_cases.append(k)
            print('Collision with wall')
        elif isinstance(infos[0]['info'], Timeout):
            timeout += 1
            timeout_cases.append(k)
            timeout_times.append(baseEnv.time_limit)
            print('Time out')
        else:
            raise ValueError('Invalid end signal from environment')

        cumulative_rewards.append(sum([pow(gamma, t * baseEnv.robot.time_step * baseEnv.robot.v_pref)
                                       * reward for t, reward in enumerate(rewards)]))

    # after all testing episodes are done,
    # calculate and log results
    success_rate = success / test_size
    collision_rate = collision / test_size
    timeout_rate = timeout / test_size

    collision_human_rate = collision_human / test_size
    collision_obs_rate = collision_obs / test_size
    collision_wall_rate = collision_wall / test_size
    print(success, collision, timeout)
    assert success + collision + timeout == test_size
    avg_nav_time = sum(success_times) / len(
        success_times) if success_times else baseEnv.time_limit  # baseEnv.env.time_limit

    extra_info = ''
    phase = 'test'
    logging.info(
        '{:<5} {}has success rate: {:.2f}, collision rate: {:.2f}, timeout rate: {:.2f}, '
        'nav time: {:.2f}'.
        format(phase.upper(), extra_info, success_rate, collision_rate, timeout_rate, avg_nav_time))
    logging.info(
        'collision rate with humans: {:.2f}, with obstacles: {:.2f}, with walls: {:.2f}, '.
        format(collision_human_rate, collision_obs_rate, collision_wall_rate))
    if phase in ['val', 'test']:
        total_time = sum(success_times + collision_times + timeout_times)
        if min_dist:
            avg_min_dist = np.average(min_dist)
        else:
            avg_min_dist = float("nan")
        logging.info('average intrusion ratio: %.2f and average minimal distance during intrusions: %.2f',
                     np.mean(too_close_ratios), avg_min_dist)

    logging.info(
        '{:<5} {}has average path length: {:.2f}'.
        format(phase.upper(), extra_info, sum(path_lengths) / test_size))
    logging.info('Collision cases: ' + ' '.join([str(x) for x in collision_cases]))
    logging.info('Collision with Human cases: ' + ' '.join([str(x) for x in collision_human_cases]))
    logging.info('Collision with Obstacle cases: ' + ' '.join([str(x) for x in collision_obs_cases]))
    logging.info('Collision with Wall cases: ' + ' '.join([str(x) for x in collision_wall_cases]))
    logging.info('Timeout cases: ' + ' '.join([str(x) for x in timeout_cases]))

    eval_envs.close()
    if grid_visualizer is not None:
        grid_visualizer.close()

    print(" Evaluation using {} episodes: mean reward {:.5f}\n".format(
        len(eval_episode_rewards), np.mean(eval_episode_rewards)))
