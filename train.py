import argparse
import os

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env

from common import ENV_ID, ShapedReward


def build_model(algo, env, seed):
    if algo == "ppo":
        return PPO(
            "MlpPolicy",
            env,
            n_steps=1024,
            batch_size=64,
            n_epochs=4,
            gamma=0.999,
            gae_lambda=0.98,
            ent_coef=0.01,
            seed=seed,
            verbose=1,
        )
    return SAC(
        "MlpPolicy",
        env,
        learning_rate=7.3e-4,
        buffer_size=1_000_000,
        batch_size=256,
        tau=0.01,
        gamma=0.99,
        learning_starts=10_000,
        train_freq=1,
        gradient_steps=1,
        seed=seed,
        verbose=1,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--mode", default="baseline",
                        choices=["baseline", "time", "hack", "fixed"])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    steps = args.steps or (1_000_000 if args.algo == "ppo" else 500_000)
    n_envs = 16 if args.algo == "ppo" else 1

    env = make_vec_env(
        ENV_ID,
        n_envs=n_envs,
        seed=args.seed,
        env_kwargs={"continuous": True},
        wrapper_class=ShapedReward,
        wrapper_kwargs={"mode": args.mode},
    )

    model = build_model(args.algo, env, args.seed)
    model.learn(total_timesteps=steps)

    os.makedirs("models", exist_ok=True)
    out = f"models/{args.algo}_{args.mode}_s{args.seed}"
    model.save(out)
    print(f"saved {out}.zip")


if __name__ == "__main__":
    main()
