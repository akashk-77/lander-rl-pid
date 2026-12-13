import gymnasium as gym

ENV_ID = "LunarLander-v3"


def make_env(render_mode=None):
    """The continuous-action Lunar Lander used everywhere in this project."""
    return gym.make(ENV_ID, continuous=True, render_mode=render_mode)


class ShapedReward(gym.Wrapper):
    """Sits between the game and the learner and edits the reward.

    modes:
      baseline - built-in reward, untouched
      time     - small fee every frame
      hack     - +1 per frame while upright and slow (invites hovering)
      fixed    - pays for improvement between frames plus a per-frame fee
    """

    def __init__(self, env, mode="baseline"):
        super().__init__(env)
        self.mode = mode
        self.prev_phi = 0.0

    @staticmethod
    def _phi(obs):
        # obs: [x, y, vx, vy, angle, angular_vel, left_leg, right_leg]
        return -(abs(obs[2]) + abs(obs[3]) + abs(obs[4]))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_phi = self._phi(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if self.mode == "time":
            reward -= 0.05

        elif self.mode == "hack":
            if abs(obs[4]) < 0.2 and abs(obs[2]) < 0.2 and abs(obs[3]) < 0.2:
                reward += 1.0

        elif self.mode == "fixed":
            phi = self._phi(obs)
            reward += 10.0 * (phi - self.prev_phi) - 0.05
            self.prev_phi = phi

        return obs, reward, terminated, truncated, info
