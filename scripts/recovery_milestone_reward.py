"""One-time training rewards for reaching physical pickup milestones."""

import numpy as np

from scripts.recovery_alignment_reward import AlignedApproachReward


class PickupMilestoneReward(AlignedApproachReward):
    def _milestones(self):
        held, distance_to_plate, cup_height = self._cup_status()
        base = self.unwrapped
        cup = base.data.xpos[self.cup_id]
        hand = base.data.site("grasp").xpos
        offset = hand - cup
        near_source = distance_to_plate > 0.20
        ready = (
            near_source and np.min(base.data.qpos[base.jaw_q]) > 0.033
            and np.linalg.norm(offset[:2]) < 0.02 and 0 <= offset[2] < 0.035
        )
        return np.array([ready, near_source and held, near_source and held and cup_height > 0.49])

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.reached = self._milestones()
        return result

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        reached = self._milestones()
        reward += 12.0 * int(np.count_nonzero(reached & ~self.reached))
        self.reached |= reached
        return observation, reward, terminated, truncated, info
