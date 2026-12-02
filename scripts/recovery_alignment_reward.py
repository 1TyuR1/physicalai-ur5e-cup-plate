"""Reward the vertical approach once the open gripper is aligned over the cup."""

import numpy as np

from scripts.recovery_approach_reward import OpenApproachReward


class AlignedApproachReward(OpenApproachReward):
    def step(self, action):
        held, distance_to_plate, cup_height = self._cup_status()
        base = self.unwrapped
        cup = base.data.xpos[self.cup_id]
        hand = base.data.site("grasp").xpos
        xy_error = float(np.linalg.norm(hand[:2] - cup[:2]))
        above_cup = float(hand[2] - cup[2]) > 0.025
        penalty = 0.0
        if not held and distance_to_plate > 0.20 and cup_height < 0.49 and above_cup:
            alignment = float(np.exp(-xy_error / 0.025))
            lateral = float(np.linalg.norm(action[:2]))
            upward = max(0.0, float(action[2]))
            penalty = 0.6 * alignment * (lateral + upward)
        observation, reward, terminated, truncated, info = super().step(action)
        return observation, reward - penalty, terminated, truncated, info
