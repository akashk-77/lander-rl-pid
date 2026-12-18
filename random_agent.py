from common import make_env

env = make_env(render_mode="human")
print("action space:", env.action_space)
print("observation space:", env.observation_space)

obs, info = env.reset(seed=0)

for step in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if step % 20 == 0:
        print(f"step={step:4d}  action={[round(float(a), 2) for a in action]}  "
              f"obs={[round(float(x), 2) for x in obs]}  reward={reward:.2f}")
    if terminated or truncated:
        print("episode ended, resetting")
        obs, info = env.reset()

env.close()
