import argparse
#addhere
import numpy as np
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO, SAC

from common import make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="e.g. models/ppo_baseline_s0")
    parser.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    render_mode = "rgb_array" if args.video else ("human" if args.show else None)
    env = make_env(render_mode=render_mode)
    if args.video:
        tag = args.model.replace("/", "_")
        env = RecordVideo(env, video_folder=f"videos/{tag}",
                          episode_trigger=lambda ep: ep < 3,
                          name_prefix=tag)

    model = (PPO if args.algo == "ppo" else SAC).load(args.model)

    scores, lengths, timeouts = [], [], 0
    for ep in range(args.episodes):
        obs, info = env.reset(seed=1000 + ep)
        done, total, n = False, 0.0, 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            n += 1
            done = terminated or truncated
        if truncated:
            timeouts += 1
        scores.append(total)
        lengths.append(n)
        print(f"episode {ep:2d}: score={total:7.1f}  frames={n}")

    env.close()
    scores = np.array(scores)
    print(f"\nmean score   : {scores.mean():.1f} +/- {scores.std():.1f}  (solved >= 200)")
    print(f"success rate : {(scores >= 200).mean() * 100:.0f}% of episodes scored >= 200")
    print(f"mean length  : {np.mean(lengths):.0f} frames")
    print(f"timeouts     : {timeouts}/{args.episodes} ran out the 1000-frame clock (hovering)")


if __name__ == "__main__":
    main()
