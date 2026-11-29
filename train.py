"""Adapted from CleanRL cleanrl/dqn_atari.py (MIT).
Upstream commit: fe8d8a03c41a7ef5b523e2e354bd01c363e786bb.
"""
import argparse
import csv
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from env.gym_wrapper import RobotAlienGarden, FrameSkip, FrameStack

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class ImpalaBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.MaxPool2d(3, stride=2, padding=1),
            ResidualBlock(out_channels),
            ResidualBlock(out_channels),
        )

    def forward(self, x):
        return self.net(x)

class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(12, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * 6 * 16, 512), nn.ReLU(), nn.Linear(512, 101),
        )
        # self.network = nn.Sequential(
        #     ImpalaBlock(12, 16),
        #     ImpalaBlock(16, 32),
        #     ImpalaBlock(32, 32),
        #     nn.ReLU(),
        #     nn.Flatten(),
        #     # nn.LazyLinear(512), # сам определит кол-во входов
        #     nn.Linear(32 * 10 * 20, 512),
        #     nn.ReLU(),
        #     nn.Linear(512, 101),
        # )

    def forward(self, observation):
        return self.network(observation.float() / 255.0)


def device(requested="auto"):
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "cuda":
        raise argparse.ArgumentTypeError(
            "CUDA is unavailable. Check that PyTorch has CUDA support and that "
            "the NVIDIA driver can access the GPU."
        )
    if requested in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "mps":
        raise argparse.ArgumentTypeError("MPS is unavailable.")
    if requested in ("auto", "cpu"):
        return torch.device("cpu")
    raise argparse.ArgumentTypeError("Choose auto, cuda, cpu or mps.")

def make_env():
    env = RobotAlienGarden()
    env = FrameSkip(env, skip=4)
    env = FrameStack(env, stack_size=4)
    return env

@torch.inference_mode()
def evaluate(model, seeds):
    env = make_env()
    model_device = next(model.parameters()).device
    scores = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        score = 0
        while True:
            action = model(torch.as_tensor(obs[None], device=model_device)).argmax().item()
            obs, reward, terminated, truncated, _ = env.step(action)
            score += reward
            if terminated or truncated:
                scores.append(score)
                break
    return np.array(scores)


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    training_device = getattr(args, "device", None) or device()
    print(f"Training device: {training_device}", flush=True)
    env = RobotAlienGarden()
    env.action_space.seed(args.seed)
    env = FrameSkip(env)
    env = FrameStack(env)
    q_network = QNetwork().to(training_device)
    target_network = QNetwork().to(training_device)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = torch.optim.Adam(q_network.parameters(), lr=1e-4)
    replay = deque(maxlen=5000)
    obs, _ = env.reset(seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("steps", "validation_mean_survival", "validation_win_rate"))
        for global_step in range(args.total_steps):
            epsilon = max(0.05, 1 - 0.95 * global_step / 50000)
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = q_network(torch.as_tensor(obs[None], device=training_device)).argmax().item()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            replay.append((obs, next_obs, action, np.float32(reward), terminated))
            obs = env.reset()[0] if terminated or truncated else next_obs
            steps = global_step + 1
            if steps > 1000 and steps % 4 == 0:
                states, next_states, actions, rewards, dones = [
                    torch.as_tensor(np.stack(column), device=training_device)
                    for column in zip(*random.sample(replay, 32))
                ]
                with torch.no_grad():
                    next_q = target_network(next_states).max(dim=1).values
                    td_target = rewards.float() + 0.99 * next_q * (~dones)
                old_value = q_network(states).gather(1, actions.long()[:, None]).squeeze(1)
                loss = F.mse_loss(old_value, td_target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if steps % 1000 == 0:
                target_network.load_state_dict(q_network.state_dict())
            if steps % 10000 == 0:
                scores = evaluate(q_network, range(100000, 100050))
                row = steps, scores.mean(), (scores == 100).mean()
                writer.writerow(row)
                file.flush()
                print(*row, flush=True)
    torch.save(q_network.state_dict(), args.output / "checkpoint.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=device, default="auto", metavar="{auto,cuda,cpu,mps}",
                        help="training device (default: auto, prefers CUDA)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--total-steps", type=int, choices=range(1, 100001),
                        metavar="1..100000", default=100000)
    parser.add_argument("--output", type=Path, default=Path("runs/baseline"))
    train(parser.parse_args())
