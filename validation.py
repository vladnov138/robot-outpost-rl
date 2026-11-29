import argparse

import torch

from train import QNetwork, device, evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on 500 episodes.")
    parser.add_argument("checkpoint")
    parser.add_argument("--device", type=device, default="auto", metavar="{auto,cuda,cpu,mps}",
                        help="evaluation device (default: auto, prefers CUDA)")
    args = parser.parse_args()
    print(f"Evaluation device: {args.device}", flush=True)
    torch.set_num_threads(1)
    model = QNetwork()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.to(args.device).eval()
    scores = evaluate(model, range(200000, 200500))
    print(f"Episodes: {len(scores)}")
    print(f"Mean return: {scores.mean():.2f}/100")
    print(f"Wins: {(scores == 100).sum()}/{len(scores)}")
