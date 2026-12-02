"""Additional PPO feedback for the open-finger approach to the source cup."""

import numpy as np

from scripts.recovery_pickup_reward import PickupTransportReward


class OpenApproachReward(PickupTransportReward):
    """Discourage closing before the fingers reach the cup."""

    def step(self, action):
        held, distance_to_plate, cup_height = self._cup_status()
        base = self.unwrapped
        cup = base.data.xpos[self.cup_id]
        hand = base.data.site("grasp").xpos
        height_error = float(hand[2] - cup[2])
        premature_close = 0.0
        if not held and distance_to_plate > 0.20 and cup_height < 0.49:
            distance_scale = float(np.clip((height_error - 0.025) / 0.04, 0, 1))
            premature_close = 0.6 * distance_scale * max(0.0, -float(action[3]))
        observation, reward, terminated, truncated, info = super().step(action)
        return observation, reward - premature_close, terminated, truncated, info
