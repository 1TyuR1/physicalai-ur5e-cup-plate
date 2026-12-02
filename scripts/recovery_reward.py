"""Train a UR5e PPO recovery branch with feedback for carrying the cup."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from physical_ai.rl import train


class TransportReward(gym.Wrapper):
    """Reward carrying the cup toward the plate and penalize releasing it early."""

    def __init__(self, env):
        super().__init__(env)
        base = self.unwrapped
        if (base.robot, base.task) != ("ur5e", "cup_plate"):
            raise ValueError("TransportReward is calibrated for UR5e cup_plate")
        self.cup_id = base.model.body("cup0").id
        self.finger_ids = frozenset(
            base.model.body(name).id for name in ("left_finger", "right_finger")
        )

    def _cup_status(self):
        base = self.unwrapped
        touching = set()
        for contact in base.data.contact:
            if contact.efc_address < 0:
                continue
            first = base.model.geom_bodyid[contact.geom1]
            second = base.model.geom_bodyid[contact.geom2]
            if first == self.cup_id:
                touching.add(second)
            elif second == self.cup_id:
                touching.add(first)
        cup = base.data.xpos[self.cup_id]
        distance = float(np.linalg.norm(cup[:2] - base.goals[0, :2]))
        return self.finger_ids.issubset(touching), distance, float(cup[2])

    def step(self, action):
        held, distance, height = self._cup_status()
        observation, reward, terminated, truncated, info = self.env.step(action)
        if held and height > 0.49 and distance > 0.045:
            still_held, next_distance, _ = self._cup_status()
            if still_held:
                reward += 20.0 * (distance - next_distance)
            opening = float(np.clip(action[3], 0, 1))
            reward -= 0.75 * opening
            if opening > 0.05 and not still_held:
                reward -= 2.5
        return observation, reward, terminated, truncated, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--curriculum-phase", type=int, required=True)
    parser.add_argument("--curriculum-window", type=int, default=10)
    parser.add_argument("--normal-fraction", type=float, default=0)
    parser.add_argument("--total-steps", type=int, default=80000)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--checkpoint-every", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    bank = Path("assets/reset_states/ur5e_cup_plate_source_df07fc965843")
    result = train(
        "ur5e",
        "cup_plate",
        **vars(args),
        ent_coef=1e-4,
        curriculum_bank=str(bank),
        bounded_policy=True,
        env_wrapper=TransportReward,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
