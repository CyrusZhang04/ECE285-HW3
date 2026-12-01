"""Train the unconditional velocity-prediction DDPM on prepared crops."""
import argparse
import copy
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import Denoiser, device_name, schedule


def train(data, out, epochs, device):
    seed, batch, lr, decay, steps = 7, 32, .001, .99, 64
    torch.manual_seed(seed)
    images = torch.from_numpy(np.load(data / 'train.npy')).permute(0, 3, 1, 2)
    model = Denoiser().to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[40, 75], gamma=.5)
    abar = schedule(steps, device)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(seed=seed, batch=batch, lr=lr, ema=decay, diffusion_steps=steps,
                  epochs=epochs, lr_milestones=[40, 75], lr_gamma=.5, device=device,
                  width=64, torch=str(torch.__version__),
                  parameters=sum(p.numel() for p in model.parameters()))
    (out / 'train.json').write_text(json.dumps(config, indent=2) + '\n')
    print(config, flush=True)
    start = time.monotonic()
    update = 0
    with (out / 'loss.csv').open('w', newline='') as stream:
        log = csv.writer(stream)
        log.writerow(['epoch', 'update', 'images', 'velocity_mse'])
        for epoch in range(1, epochs + 1):
            total = 0.
            for idx in torch.randperm(len(images)).split(batch):
                x = images[idx].to(device).float() / 127.5 - 1
                if torch.rand(()).item() < .5:
                    x = x.flip((-1,))
                t = torch.randint(steps, (len(x),), device=device)
                noise = torch.randn_like(x)
                a = abar[t, None, None, None]
                xt = a.sqrt() * x + (1-a).sqrt() * noise
                target = a.sqrt() * noise - (1-a).sqrt() * x
                loss = F.mse_loss(model(xt, t), target)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1-decay)
                update += 1
                value = loss.item()
                if not np.isfinite(value):
                    raise RuntimeError('Non-finite training loss')
                total += value * len(x)
                log.writerow([epoch, update, len(x), value])
            scheduler.step()
            stream.flush()
            torch.save({'model': ema.state_dict(), 'config': config, 'epoch': epoch},
                       out / 'ema.tmp')
            (out / 'ema.tmp').replace(out / 'ema.pt')
            print(f'Epoch {epoch}/{epochs} | MSE {total/len(images):.5f} | '
                  f'{time.monotonic()-start:.1f} s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', default=device_name())
    args = parser.parse_args()
    train(args.data, args.out, args.epochs, args.device)
