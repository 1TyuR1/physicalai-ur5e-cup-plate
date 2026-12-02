"""Continue PPO from a stable checkpoint through a finer reset curriculum."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from physical_ai.curriculum import CurriculumEnv
from physical_ai.rl import load_rl, train


BANK = "assets/reset_states/ur5e_cup_plate_source_df07fc965843"
SEEDS = range(41000, 41006)
REQUIRED = 5


def probe_quality(checkpoint, phase):
    policy, _ = load_rl(checkpoint, "ur5e", "cup_plate")
    successes = lifts = 0
    cup_error = hand_error = 0.0
    with CurriculumEnv(
        robot="ur5e", task="cup_plate", state_bank=BANK, phase=phase,
        normal_fraction=0, max_steps=400,
    ) as env:
        hand_start = env.proprio_dim
        cup_start = hand_start + 6
        goal_start = cup_start + 7
        for seed in SEEDS:
            state, _ = env.reset(seed=seed)
            lifted = False
            nearest_cup = nearest_hand = float("inf")
            while True:
                action, _ = policy.predict(state, deterministic=True)
                state, _, done, truncated, info = env.step(action)
                hand = state[hand_start:hand_start + 3]
                cup = state[cup_start:cup_start + 3]
                goal = state[goal_start:goal_start + 3]
                lifted |= cup[2] > 0.49
                nearest_cup = min(nearest_cup, float(np.linalg.norm(cup[:2] - goal[:2])))
                nearest_hand = min(nearest_hand, float(np.linalg.norm(hand - cup)))
                if done or truncated:
                    successes += int(info["is_success"])
                    break
            lifts += int(lifted)
            cup_error += nearest_cup
            hand_error += nearest_hand
    return successes, lifts, -cup_error, -hand_error


def probe(checkpoint, phase):
    return probe_quality(checkpoint, phase)[0]


def advance(checkpoint, phase, target, args, attempt, wrapper):
    base_quality = probe_quality(checkpoint, target)
    base = base_quality[0]
    print(f"{checkpoint} at phase {target}: {base}/{len(SEEDS)}", flush=True)
    if base >= REQUIRED:
        return checkpoint, base

    stage = args.out / f"phase_{target:03d}_from_{phase:03d}_attempt_{attempt}"
    final = stage / "last.zip"
    if not final.is_file():
        steps = args.steps * 2 if attempt == 3 else args.steps
        lr = args.learning_rate / 2 if attempt == 3 else args.learning_rate
        window = args.window if args.window is not None else max(16, phase - target + 8)
        new_optimizer = args.initial_transfer and checkpoint == args.start
        train(
            "ur5e", "cup_plate", stage, total_steps=steps, n_steps=512,
            n_envs=args.n_envs, seed=0, learning_rate=lr, ent_coef=args.ent_coef,
            resume=None if new_optimizer else checkpoint,
            transfer=checkpoint if new_optimizer else None, use_sde=new_optimizer,
            curriculum_bank=BANK, curriculum_phase=target,
            curriculum_window=min(236 - target, window),
            normal_fraction=args.normal_fraction if target <= args.normal_from else 0,
            max_steps=args.training_horizon, checkpoint_every=steps // 3, env_wrapper=wrapper,
            sde_sample_freq=args.sde_sample_freq,
            actor_head_scale=args.initial_head_scale if checkpoint == args.start else 1.0,
            exploration_scale=1.75 if new_optimizer else 1.0,
        )
    candidates = [final, *sorted(stage.glob("step_*.zip"), reverse=True)]
    best, best_quality = checkpoint, base_quality
    for candidate in candidates:
        quality = probe_quality(candidate, target)
        score = quality[0]
        print(f"{candidate} at phase {target}: {score}/{len(SEEDS)}", flush=True)
        if quality > best_quality:
            best, best_quality = candidate, quality
        if score >= REQUIRED:
            break
    return best, best_quality[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop", type=int, default=1)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--jump", type=int, default=15)
    parser.add_argument("--window", type=int)
    parser.add_argument("--n-envs", type=int, default=6)
    parser.add_argument("--training-horizon", type=int, default=400)
    parser.add_argument("--normal-from", type=int, default=20)
    parser.add_argument("--normal-fraction", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--ent-coef", type=float, default=0.0001)
    parser.add_argument("--initial-head-scale", type=float, default=1.0)
    parser.add_argument("--initial-transfer", action="store_true")
    parser.add_argument("--sde-sample-freq", type=int, default=8)
    shaping = parser.add_mutually_exclusive_group()
    shaping.add_argument("--transport-reward", action="store_true")
    shaping.add_argument("--pickup-reward", action="store_true")
    shaping.add_argument("--open-approach-reward", action="store_true")
    shaping.add_argument("--alignment-reward", action="store_true")
    shaping.add_argument("--milestone-reward", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.stop <= args.phase <= 236 or args.jump < 3 or args.steps < 6000:
        parser.error("Require 1 <= stop <= phase <= 236, jump >= 3 and steps >= 6000")
    if args.window is not None and args.window < 0:
        parser.error("--window must be nonnegative")
    if not 0 <= args.normal_fraction <= 1:
        parser.error("--normal-fraction must be between zero and one")
    torch.set_num_threads(1)
    wrapper = None
    if args.transport_reward:
        from scripts.recovery_reward import TransportReward

        wrapper = TransportReward
    elif args.pickup_reward:
        from scripts.recovery_pickup_reward import PickupTransportReward

        wrapper = PickupTransportReward
    elif args.open_approach_reward:
        from scripts.recovery_approach_reward import OpenApproachReward

        wrapper = OpenApproachReward
    elif args.alignment_reward:
        from scripts.recovery_alignment_reward import AlignedApproachReward

        wrapper = AlignedApproachReward
    elif args.milestone_reward:
        from scripts.recovery_milestone_reward import PickupMilestoneReward

        wrapper = PickupMilestoneReward
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint, phase = args.start, args.phase
    while phase > args.stop:
        target = max(args.stop, phase - args.jump)
        choice, score = advance(checkpoint, phase, target, args, 1, wrapper)
        fallback = max(args.stop, phase - max(1, args.jump // 2))
        if score < REQUIRED and fallback > target:
            target = fallback
            choice, score = advance(choice, phase, target, args, 2, wrapper)
        if score < REQUIRED:
            choice, score = advance(choice, phase, target, args, 3, wrapper)
        if score < REQUIRED:
            raise SystemExit(f"PPO did not qualify on curriculum phase {target}; best {score}/{len(SEEDS)}: {choice}")
        checkpoint, phase = choice, target
        status = {"checkpoint": str(checkpoint), "phase": phase, "successes": score, "n": len(SEEDS)}
        (args.out / "frontier.json").write_text(json.dumps(status, indent=2) + "\n")
        print(f"Qualified phase {phase}: {checkpoint} ({score}/{len(SEEDS)})", flush=True)


if __name__ == "__main__":
    main()
