"""Generate a reproducible evaluation set from a trained EMA checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch

from model import Denoiser, device_name, sample, schedule


def generate(checkpoint, count, output, seed, device):
    if count < 1:
        raise ValueError('The sample count must be positive')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = Denoiser().to(device).eval()
    model.load_state_dict(state['model'])
    abar = schedule(state['config']['diffusion_steps'], device)
    rng = torch.Generator().manual_seed(seed)
    batches = []
    for i in range(0, count, 32):
        batches.append(sample(model, min(32, count-i), abar, rng).numpy())
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, images=np.concatenate(batches), seed=seed, epoch=state['epoch'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('results/ema.pt'))
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results/generated.npz'))
    p.add_argument('--count', type=int)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--device', default=device_name())
    args = p.parse_args()
    count = args.count
    if count is None:
        count = len(np.load(args.data / 'heldout.npy', mmap_mode='r'))
    generate(args.checkpoint, count, args.out, args.seed, args.device)
