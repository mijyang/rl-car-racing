import argparse

from gymnasium.wrappers import GrayscaleObservation, MaxAndSkipObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize


def preprocess(env):
    env = MaxAndSkipObservation(env, skip=4)         # repeat each action for 4 frames
    return GrayscaleObservation(env, keep_dim=True)  # RGB -> 1 channel


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = make_vec_env("CarRacing-v3", n_envs=args.envs, seed=args.seed,
                       wrapper_class=preprocess, vec_env_cls=SubprocVecEnv)
    env = VecFrameStack(env, n_stack=4)  # lets the agent see motion
    env = VecNormalize(env, norm_obs=False, norm_reward=True)  # steadier training

    model = PPO("CnnPolicy", env, n_steps=512, batch_size=128, n_epochs=10,
                learning_rate=1e-4, use_sde=True, sde_sample_freq=4,
                policy_kwargs=dict(log_std_init=-2, ortho_init=False),
                tensorboard_log="logs/", seed=args.seed, verbose=1)
    model.learn(total_timesteps=args.timesteps, tb_log_name="ppo_carracing")
    model.save("ppo_carracing")
    env.close()
