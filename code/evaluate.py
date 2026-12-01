"""Evaluate generated crops and a same-size real reference using Ignite.

Adapted from https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/
The tutorial's FID uses class probabilities. Also report a pooled-feature FID
from the same ImageNet network and the same input pixels.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from ignite.metrics import FID, InceptionScore
from ignite.metrics.gan.utils import InceptionModel

from model import device_name


@torch.inference_mode()
def extract(images, model):
    pooled, probs = [], []
    def capture_pool(module, inputs, output):
        pooled.append(output.flatten(1).cpu())
    hook = model.model.avgpool.register_forward_hook(capture_pool)
    try:
        for batch in range(0, len(images), 16):
            resized = [np.asarray(Image.fromarray(im).resize((299, 299), Image.Resampling.BILINEAR))
                       for im in images[batch:batch + 16]]
            rgb = torch.from_numpy(np.stack(resized)).permute(0, 3, 1, 2).float() / 255
            probs.append(model(rgb).cpu())
    finally:
        hook.remove()
    return torch.cat(probs), torch.cat(pooled).double().numpy()


def pooled_fid(x, y):
    # For centered sample factors A,B, the covariance cross term is the
    # nuclear norm of A B^T. This avoids a singular 2048 x 2048 square root.
    a = (x - x.mean(0)) / np.sqrt(len(x) - 1)
    b = (y - y.mean(0)) / np.sqrt(len(y) - 1)
    cross = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    return float(np.square(x.mean(0)-y.mean(0)).sum() +
                 np.square(a).sum() + np.square(b).sum() - 2*cross)


def scores(candidate, reference):
    probs, pool = candidate
    fid = FID(num_features=probs.shape[1])
    score = InceptionScore(num_features=probs.shape[1])
    fid.update((probs, reference[0]))
    score.update(probs)
    return dict(is_ignite=float(score.compute()), fid_ignite=float(fid.compute()),
                fid_pool=pooled_fid(pool, reference[1]))


def evaluate(data, out, device):
    generated = np.load(out / 'generated.npz')['images']
    heldout = np.load(data / 'heldout.npy', mmap_mode='r')
    n = min(len(heldout), len(generated))
    if n < 2:
        raise ValueError('FID needs at least two images in each set')
    real = np.load(data / 'train.npy', mmap_mode='r')[:n]
    torch.set_num_threads(4)
    model = InceptionModel(return_features=False, device=device).eval()
    reference = extract(heldout[:n], model)
    metrics = dict(n=n, generated=scores(extract(generated[:n], model), reference),
                   train_reference=scores(extract(real, model), reference))
    print(metrics, flush=True)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results'))
    p.add_argument('--device', default=device_name())
    args = p.parse_args()
    evaluate(args.data, args.out, args.device)
