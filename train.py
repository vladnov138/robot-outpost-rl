import argparse
import csv
import json
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from env.gym_wrapper import RobotAlienGarden


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1),
                                    nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + self.layers(x)


def impala_frame(frame, previous=None, difference=False):
    compact = frame.reshape(3, 40, 2, 80, 2).sum(axis=(2, 4), dtype=np.uint16)
    compact = (compact // 4).astype(np.uint8)
    if not difference:
        return compact
    prior = compact if previous is None else previous[:3]
    delta = (compact.astype(np.int16) - prior + 256) // 2
    return np.concatenate((compact, delta.astype(np.uint8)))


def policy_frame(model, frame, previous=None):
    if model.algorithm == "impala":
        return impala_frame(frame, previous, model.network[0].in_channels == 6)
    return frame


class NoisyLinear(nn.Module):
    """Factorized Gaussian noise as used by Rainbow."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(outputs, inputs))
        self.bias = nn.Parameter(torch.empty(outputs))
        self.weight_sigma = nn.Parameter(torch.full((outputs, inputs), 0.5 / inputs ** 0.5))
        self.bias_sigma = nn.Parameter(torch.full((outputs,), 0.5 / outputs ** 0.5))
        self.register_buffer("input_noise", torch.zeros(inputs), persistent=False)
        self.register_buffer("output_noise", torch.zeros(outputs), persistent=False)
        bound = inputs ** -0.5
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def reset_noise(self):
        for noise in (self.input_noise, self.output_noise):
            noise.normal_()
            noise.copy_(noise.sign() * noise.abs().sqrt())

    def forward(self, x):
        if self.training:
            weight = self.weight + self.weight_sigma * torch.outer(self.output_noise, self.input_noise)
            bias = self.bias + self.bias_sigma * self.output_noise
            return F.linear(x, weight, bias)
        return F.linear(x, self.weight, self.bias)


class QNetwork(nn.Module):
    """All policies share the validator's checkpoint and action-score interface."""

    def __init__(self, channels=3, algorithm="nature"):
        super().__init__()
        self.algorithm = algorithm
        if algorithm in ("nature", "rainbow", "impala", "iqn"):
            if algorithm != "impala":
                self.network = nn.Sequential(
                    nn.Conv2d(channels, 32, 8, stride=4), nn.ReLU(),
                    nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
                    nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten(),
                )
            if algorithm == "nature":
                self.network.extend((nn.Linear(64 * 6 * 16, 512), nn.ReLU(), nn.Linear(512, 101)))
            elif algorithm == "iqn":
                self.network.extend((nn.Linear(64 * 6 * 16, 256), nn.ReLU()))
                self.quantile_embedding = nn.Linear(64, 256)
                self.register_buffer("frequencies", torch.arange(64) * torch.pi)
                self.register_buffer("policy_interval", torch.tensor([0., 1.]))
                self.value = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
                self.advantage = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 101))
            else:
                features = 64 * 6 * 16
                if algorithm == "impala":
                    layers = []
                    for width in (16, 32, 32):
                        layers.extend((nn.Conv2d(channels, width, 3, padding=1),
                                       nn.MaxPool2d(3, stride=2, padding=1),
                                       ResidualBlock(width), ResidualBlock(width)))
                        channels = width
                    self.network = nn.Sequential(*layers, nn.ReLU(), nn.Flatten())
                    features = 32 * 5 * 10
                self.register_buffer("rainbow_support", torch.linspace(0, 65, 51))
                self.value = nn.Sequential(NoisyLinear(features, 512), nn.ReLU(), NoisyLinear(512, 51))
                self.advantage = nn.Sequential(NoisyLinear(features, 512), nn.ReLU(), NoisyLinear(512, 101 * 51))
        else:
            raise ValueError(f"Unknown architecture: {algorithm}")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # validation.py constructs QNetwork before loading the checkpoint.
        algorithm = ("iqn" if "quantile_embedding.weight" in state_dict else
                     "impala" if "network.2.layers.1.weight" in state_dict else
                     "rainbow" if "rainbow_support" in state_dict else "nature")
        channels = state_dict["network.0.weight"].shape[1]
        if algorithm != self.algorithm or channels != self.network[0].in_channels:
            model_device = next(self.parameters()).device
            self.__init__(channels, algorithm)
            self.to(model_device)
        if algorithm == "iqn" and "policy_interval" not in state_dict:
            state_dict = {**state_dict, "policy_interval": torch.tensor([0., 1.])}
        if "categorical_interval" in state_dict:
            self.register_buffer("categorical_interval", self.rainbow_support.new_empty(2))
        elif hasattr(self, "categorical_interval"):
            del self.categorical_interval
        self.set_lane_views("view_rows" in state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def encode(self, observation):
        if self.algorithm == "impala" and observation.shape[-2:] == (80, 160):
            observation = F.avg_pool2d(observation.float(), 2).floor()
            if self.network[0].in_channels == 6:
                observation = torch.cat((observation, torch.full_like(observation, 128)), dim=1)
        pixels = observation.to(dtype=torch.float32, memory_format=torch.channels_last) / 255.0
        return self.network(pixels)

    def set_lane_views(self, enabled):
        if not enabled:
            if hasattr(self, "view_rows"):
                del self.view_rows, self.view_actions
            return
        model_device = next(self.parameters()).device
        shifts = torch.arange(5, device=model_device)[:, None]
        rows = torch.arange(80, device=model_device).expand(5, -1).clone()
        rows[:, 7:77] = 7 + (rows[:, 7:77] - 7 + shifts * 14) % 70
        cells = torch.arange(100, device=model_device)[None]
        actions = 1 + cells // 25 * 25 + (cells // 5 - shifts) % 5 * 5 + cells % 5
        self.register_buffer("view_rows", rows)
        self.register_buffer("view_actions", F.pad(actions, (1, 0)))

    def forward(self, observation):
        if not self.training and hasattr(self, "view_rows"):
            views = observation[:, :, self.view_rows, :].transpose(1, 2).flatten(0, 1)
            scores = self.action_values(views).reshape(len(observation), 5, 101)
            return scores.gather(2, self.view_actions.expand_as(scores)).mean(1)
        return self.action_values(observation)

    def action_values(self, observation):
        if self.algorithm == "iqn":
            # Fixed midpoints give reproducible risk-neutral evaluation.
            if self.training:
                fractions = torch.rand(len(observation), 32, device=observation.device)
            else:
                fractions = ((torch.arange(32, device=observation.device) + 0.5) / 32)[None]
                low, high = self.policy_interval.unbind()
                fractions = low + fractions * (high - low)
            return self.quantiles(observation, fractions).mean(1)
        if self.algorithm in ("rainbow", "impala"):
            probabilities = self.categorical_logits(observation).softmax(dim=-1)
            if not self.training and hasattr(self, "categorical_interval"):
                low, high = self.categorical_interval.unbind()
                upper = probabilities.cumsum(dim=-1)
                lower = upper - probabilities
                mass = (upper.clamp(max=high) - lower.clamp(min=low)).clamp_min(0)
                return (mass * self.rainbow_support).sum(dim=-1) / (high - low)
            return (probabilities * self.rainbow_support).sum(dim=-1)
        return self.network(observation.float() / 255.0)

    def quantiles(self, observation, fractions):
        embedding = self.quantile_embedding((fractions[..., None] * self.frequencies).cos()).relu()
        features = self.encode(observation)[:, None] * embedding
        advantage = self.advantage(features)
        return self.value(features) + advantage - advantage.mean(-1, keepdim=True)

    def categorical_logits(self, observation):
        features = self.encode(observation)
        advantage = self.advantage(features).reshape(-1, 101, 51)
        return self.value(features)[:, None] + advantage - advantage.mean(dim=1, keepdim=True)

    def reset_noise(self):
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()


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


@torch.inference_mode()
def evaluate(model, seeds):
    model_device = next(model.parameters()).device
    seeds = iter(enumerate(seeds))
    active = []
    for _, (index, seed) in zip(range(32), seeds):
        env = RobotAlienGarden()
        active.append((index, env, policy_frame(model, env.reset(seed=seed)[0]), 0))
    scores = {}
    while active:
        observations = np.stack([obs for _, _, obs, _ in active])
        observations = torch.as_tensor(observations, device=model_device)
        actions = model(observations).argmax(dim=1).tolist()
        remaining = []
        for (index, env, previous, score), action in zip(active, actions):
            obs, reward, terminated, truncated, _ = env.step(action)
            score += reward
            if terminated or truncated:
                scores[index] = score
                next_seed = next(seeds, None)
                if next_seed is None:
                    env.close()
                    continue
                index, seed = next_seed
                obs, _ = env.reset(seed=seed)
                previous = None
                score = 0
            remaining.append((index, env, policy_frame(model, obs, previous), score))
        active = remaining
    return np.array([scores[i] for i in range(len(scores))])


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    training_device = args.device
    if training_device.type == "cuda" and args.agent in ("rainbow", "iqn"):
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    print(f"Training device: {training_device}; agent: {args.agent}; seed: {args.seed}", flush=True)
    env = RobotAlienGarden()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "config.json").open("w") as file:
        json.dump({**vars(args), "device": str(training_device), "output": str(args.output),
                   "torch_version": torch.__version__}, file, indent=2)
    with (args.output / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("steps", "validation_mean_survival", "validation_win_rate"))

        def report(steps, model):
            was_training = model.training
            model.eval()
            scores = evaluate(model, range(100000, 100050))
            model.train(was_training)
            row = steps, scores.mean(), (scores == 100).mean()
            torch.save(model.state_dict(), args.output / "checkpoint.pt")
            writer.writerow(row)
            file.flush()
            print(*row, flush=True)

        train_agent = train_baseline if args.agent == "nature" else train_distributional
        model = train_agent(args, env, training_device, report)
    torch.save(model.state_dict(), args.output / "checkpoint.pt")
    env.close()


class NStep:
    """Flush episode tails without bootstrapping through true terminations."""

    def __init__(self, n=5, gamma=0.99):
        self.n = n
        self.gamma = gamma
        self.pending = deque()

    def append(self, obs, action, reward, next_obs, terminated, truncated):
        self.pending.append((obs, action, reward, next_obs, terminated))
        while self.pending and (len(self.pending) >= self.n or terminated or truncated):
            yield self._pop()

    def _pop(self):
        reward_sum, discount = 0.0, 1.0
        for _, _, reward, next_obs, terminated in self.pending:
            reward_sum += discount * reward
            discount *= self.gamma
            if terminated:
                discount = 0.0
                break
        obs, action, *_ = self.pending.popleft()
        return obs, action, np.float32(reward_sum), next_obs, np.float32(discount)


class PrioritizedReplay:
    """Proportional PER with sum/min trees and globally normalized IS weights.

    Transitions share immutable uint8 frame references rather than copying both
    endpoints. 20,000 frames take about 0.8 GB of host RAM, plus episode tails.
    """

    def __init__(self, capacity, rng, alpha=0.6):
        self.capacity, self.rng, self.alpha = capacity, rng, alpha
        self.leaves = 1 << (capacity - 1).bit_length()
        self.sums = np.zeros(2 * self.leaves, dtype=np.float64)
        self.mins = np.full(2 * self.leaves, np.inf, dtype=np.float64)
        self.data = []
        self.position = 0
        self.max_priority = 1.0

    def _set(self, index, priority):
        node = self.leaves + index
        self.sums[node] = self.mins[node] = priority
        while node > 1:
            node //= 2
            self.sums[node] = self.sums[2 * node] + self.sums[2 * node + 1]
            self.mins[node] = min(self.mins[2 * node], self.mins[2 * node + 1])

    def append(self, transition):
        if len(self.data) < self.capacity:
            self.data.append(transition)
        else:
            self.data[self.position] = transition
        self._set(self.position, self.max_priority)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size, beta, training_device):
        masses = (np.arange(batch_size) + self.rng.random(batch_size)) * self.sums[1] / batch_size
        nodes = np.ones(batch_size, dtype=np.int64)
        while nodes[0] < self.leaves:
            left = 2 * nodes
            right = masses >= self.sums[left]
            masses -= np.where(right, self.sums[left], 0.0)
            nodes = left + right
        indices = nodes - self.leaves
        weights = (self.sums[nodes] / self.mins[1]) ** -beta
        batch = (self.data[index] for index in indices)
        tensors = [torch.as_tensor(np.stack(column), device=training_device)
                   for column in zip(*batch)]
        return indices, torch.as_tensor(weights, dtype=torch.float32, device=training_device), tensors

    def update(self, indices, errors):
        # A transition may occur in multiple strata: keep its largest error.
        priorities = {}
        for index, error in zip(indices, errors):
            priority = (float(error) + 1e-3) ** self.alpha
            priorities[index] = max(priorities.get(index, 0.0), priority)
        for index, priority in priorities.items():
            self._set(index, priority)
            self.max_priority = max(self.max_priority, priority)


def categorical_projection(probabilities, rewards, discounts, support):
    lower_bound, upper_bound = support[0], support[-1]
    spacing = support[1] - support[0]
    points = (rewards[:, None] + discounts[:, None] * support).clamp(lower_bound, upper_bound)
    grid = ((points - lower_bound) / spacing).clamp(0, support.numel() - 1)
    lower = grid.floor().long()
    upper = (lower + 1).clamp_max(support.numel() - 1)
    fraction = grid - lower
    projection = torch.zeros_like(probabilities)
    projection.scatter_add_(1, lower, probabilities * (1 - fraction))
    projection.scatter_add_(1, upper, probabilities * fraction)
    return projection


def permute_lanes(states, actions, next_states, order):
    """Reorder the five 14-pixel lanes in both RGB frames of a transition."""
    offsets = torch.arange(14, device=states.device)
    lane_rows = (7 + order[:, :, None] * 14 + offsets).flatten(1)
    rows = torch.arange(80, device=states.device).expand(len(actions), -1).clone()
    rows[:, 7:77] = lane_rows
    pixels = rows[:, None, :, None].expand_as(states)
    cell = (actions - 1).clamp_min(0)
    old_lane = cell.remainder(25) // 5
    new_lane = order.argsort(1).gather(1, old_lane[:, None]).squeeze(1)
    actions = torch.where(actions == 0, actions, actions + 5 * (new_lane - old_lane))
    return states.gather(2, pixels), actions, next_states.gather(2, pixels)


def distributional_update(model, target, optimizer, replay, beta, args, training_device):
    indices, weights, batch = replay.sample(args.batch_size, beta, training_device)
    states, actions, rewards, next_states, discounts = batch
    rows = torch.arange(len(indices), device=training_device)
    if args.lane_augmentation:
        order = torch.rand(len(indices), 5, device=training_device).argsort(1)
        states, actions, next_states = permute_lanes(states, actions, next_states, order)
    if model.algorithm == "iqn":
        fractions = torch.rand(len(indices), 8, device=training_device)
        with torch.no_grad():
            next_actions = model(next_states).argmax(1)
            future = target.quantiles(next_states, torch.rand_like(fractions))[rows, :, next_actions]
            targets = rewards[:, None] + discounts[:, None] * future
        predictions = model.quantiles(states, fractions)[rows, :, actions]
        delta = targets[:, None, :] - predictions[:, :, None]
        huber = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none")
        divergence = ((fractions[:, :, None] - (delta.detach() < 0).float()).abs() * huber).mean(2).sum(1)
        priorities = (targets.mean(1) - predictions.detach().mean(1)).abs()
    else:
        model.reset_noise()
        target.reset_noise()
        with torch.no_grad():
            next_actions = model(next_states).argmax(dim=1)
            probabilities = target.categorical_logits(next_states)[rows, next_actions].softmax(dim=-1)
            projected = categorical_projection(probabilities, rewards, discounts, target.rainbow_support)
        log_probabilities = model.categorical_logits(states)[rows, actions].log_softmax(dim=-1)
        divergence = F.kl_div(log_probabilities, projected, reduction="none").sum(dim=-1)
        priorities = divergence.detach().clamp_min(0)
    loss = (weights * divergence).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite {model.algorithm} loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    replay.update(indices, priorities.cpu().numpy())
    return loss.item()


def train_distributional(args, env, training_device, report):
    rng = np.random.default_rng(args.seed)
    env.action_space.seed(args.seed)
    model = QNetwork(algorithm=args.agent).to(training_device, memory_format=torch.channels_last)
    target = QNetwork(algorithm=args.agent).to(training_device, memory_format=torch.channels_last)
    if args.agent != "iqn":
        upper_bound = sum(args.gamma ** step for step in range(100))
        model.rainbow_support.copy_(torch.linspace(0, upper_bound, 51, device=training_device))
    target.load_state_dict(model.state_dict())
    target.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, eps=1e-5,
                                 fused=training_device.type == "cuda")
    replay = PrioritizedReplay(args.replay_size, rng)
    n_step = NStep(args.n_step, args.gamma)
    obs, _ = env.reset(seed=args.seed)
    obs = policy_frame(model, obs)
    recent_returns = deque(maxlen=100)
    episode_return = 0.0
    last_loss = float("nan")
    for step in range(1, args.total_steps + 1):
        epsilon = max(.05, 1 - .95 * step / 40000) if args.agent == "iqn" else 0
        if step <= args.learning_starts or (epsilon and rng.random() < epsilon):
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                if args.agent != "iqn":
                    model.reset_noise()
                action = model(torch.as_tensor(obs[None], device=training_device)).argmax().item()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        episode_return += reward
        budget_end = step == args.total_steps
        next_obs = policy_frame(model, next_obs, obs)
        for transition in n_step.append(obs, action, reward, next_obs, terminated, truncated or budget_end):
            replay.append(transition)
        obs = next_obs
        if terminated or truncated:
            recent_returns.append(episode_return)
            episode_return = 0.0
            if not budget_end:
                obs = policy_frame(model, env.reset()[0])
        if (step > args.learning_starts and step % args.train_frequency == 0
                and len(replay.data) >= args.batch_size):
            beta = 0.4 + 0.6 * step / args.total_steps
            last_loss = distributional_update(model, target, optimizer, replay, beta, args, training_device)
        if step % 1000 == 0:
            target.load_state_dict(model.state_dict())
            recent_mean = np.mean(recent_returns) if recent_returns else float("nan")
            print(f"steps={step} loss={last_loss:.4f} train_return={recent_mean:.2f}", flush=True)
        if step % 10000 == 0 or budget_end:
            report(step, model)
    return model


def train_baseline(args, env, training_device, report):
    env.action_space.seed(args.seed)
    q_network = QNetwork().to(training_device)
    target_network = QNetwork().to(training_device)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = torch.optim.Adam(q_network.parameters(), lr=1e-4)
    replay = deque(maxlen=5000)
    obs, _ = env.reset(seed=args.seed)
    for steps in range(1, args.total_steps + 1):
        epsilon = max(0.05, 1 - 0.95 * (steps - 1) / 50000)
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = q_network(torch.as_tensor(obs[None], device=training_device)).argmax().item()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        replay.append((obs, next_obs, action, np.float32(reward), terminated))
        obs = env.reset()[0] if terminated or truncated else next_obs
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
        if steps % 10000 == 0 or steps == args.total_steps:
            report(steps, q_network)
    return q_network


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=device, default="auto", metavar="{auto,cuda,cpu,mps}",
                        help="training device (default: auto, prefers CUDA)")
    parser.add_argument("--agent", choices=("nature", "rainbow", "impala", "iqn"), default="rainbow")
    parser.add_argument("--lane-augmentation", action="store_true",
                        help="IQN/Rainbow: permute image lanes and matching replay actions")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--total-steps", type=int, choices=range(1, 100001),
                        metavar="1..100000", default=100000)
    parser.add_argument("--output", type=Path, help="Run directory (default: runs/<agent>, or runs/baseline for Nature)")
    parser.add_argument("--learning-rate", type=float, default=0.0000625, help="Rainbow and IQN")
    parser.add_argument("--gamma", type=float, default=0.99, help="Rainbow and IQN")
    parser.add_argument("--n-step", type=int, default=3, help="Rainbow and IQN return horizon")
    parser.add_argument("--batch-size", type=int, default=64, help="Rainbow and IQN replay batch size")
    parser.add_argument("--replay-size", type=int, default=20000, help="Rainbow and IQN, uint8 frames in RAM")
    parser.add_argument("--learning-starts", type=int, default=1000, help="Rainbow and IQN, included in budget")
    parser.add_argument("--train-frequency", type=int, default=4, help="Rainbow and IQN, environment steps/update")
    args = parser.parse_args()
    if args.lane_augmentation and args.agent not in ("iqn", "rainbow"):
        parser.error("--lane-augmentation is supported only by full-resolution Rainbow and IQN")
    if args.output is None:
        args.output = Path("runs") / ("baseline" if args.agent == "nature" else args.agent)
    train(args)
