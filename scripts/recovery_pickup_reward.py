"""Train UR5e PPO with feedback for approaching, grasping and lifting the cup."""

import argparse
import json

import numpy as np

from physical_ai.env import DISCOUNT
from physical_ai.rl import train
from scripts.recovery_reward import TransportReward


class PickupTransportReward(TransportReward):
    """Shape the source-side pickup while preserving the transport reward."""

    def _pickup_status(self):
        held, distance_to_plate, cup_height = self._cup_status()
        base = self.unwrapped
        cup = base.data.xpos[self.cup_id]
        hand = base.data.site("grasp").xpos
        xy_error = float(np.linalg.norm(hand[:2] - cup[:2]))
        z_error = abs(float(hand[2] - cup[2]) - 0.008)

        # Bank phases 30–80 align in XY before descending. The grasp site is
        # 5–9 mm above the cup center when both fingers take hold.
        alignment = np.exp(-xy_error / 0.075)
        descent = np.clip(1 - z_error / 0.24, 0, 1)
        lift = np.clip((cup_height - 0.432) / (0.49 - 0.432), 0, 1)
        potential = 4 * alignment + 3 * alignment**2 * descent + held * (4 + 6 * lift)
        return distance_to_plate, cup_height, float(potential)

    def step(self, action):
        distance, height, potential = self._pickup_status()
        observation, reward, terminated, truncated, info = super().step(action)
        next_distance, next_height, next_potential = self._pickup_status()
        # Use both heights so a cup that falls back at the source loses its lift credit.
        if min(distance, next_distance) > 0.20 and min(height, next_height) < 0.49:
            reward += DISCOUNT * next_potential - potential
        return observation, reward, terminated, truncated, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--curriculum-phase", type=int, required=True)
    parser.add_argument("--curriculum-window", type=int, default=12)
    parser.add_argument("--normal-fraction", type=float, default=0)
    parser.add_argument("--total-steps", type=int, default=80000)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = train(
        "ur5e",
        "cup_plate",
        **vars(args),
        ent_coef=1e-4,
        curriculum_bank="assets/reset_states/ur5e_cup_plate_source_df07fc965843",
        bounded_policy=True,
        checkpoint_every=max(1, args.total_steps // 4),
        env_wrapper=PickupTransportReward,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
