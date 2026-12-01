"""Build the loss curve and a continuous, unselected strip from each split."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def figures(data, results, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = np.genfromtxt(results / 'loss.csv', delimiter=',', names=True)
    epochs = np.unique(rows['epoch']).astype(int)
    means = [np.average(rows['velocity_mse'][rows['epoch'] == e],
                        weights=rows['images'][rows['epoch'] == e]) for e in epochs]
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(5.45, 1.85), layout='constrained')
        ax.plot(rows['update'], rows['velocity_mse'], color='#b9c9d8', lw=.4, label='Minibatch')
        ends = [rows['update'][rows['epoch'] == e][-1] for e in epochs]
        ax.plot(ends, means, color='#594276', lw=1.7, label='Epoch mean')
        ax.ticklabel_format(axis='x', style='plain')
        ax.set(xlabel='Optimizer update', ylabel='Velocity MSE', xlim=(0, ends[-1]))
        ax.grid(axis='y', color='#ededed', lw=.6)
        ax.legend(frameon=False, ncol=2)
        fig.savefig(dest / 'loss.pdf')
        plt.close(fig)
    fake = np.load(results / 'generated.npz')['images']
    real = np.load(data / 'heldout.npy', mmap_mode='r')
    for name, images in [('generated', fake), ('heldout', real)]:
        tiles = Image.new('RGB', (8 * 64 + 7 * 3, 2 * 64 + 3), 'white')
        for i, pixels in enumerate(images[:16]):
            tiles.paste(Image.fromarray(pixels), ((i % 8) * 67, (i // 8) * 67))
        tiles.save(dest / f'{name}.png')

    counts = json.loads((results / 'data.json').read_text())
    metrics = json.loads((results / 'metrics.json').read_text())
    values = {'TrainCount': f"{counts['train']:,}", 'UniqueCount': f"{counts['unique']:,}",
              'EpochCount': str(epochs[-1]), 'EvalCount': str(metrics['n']),
              'FirstLoss': f'{means[0]:.3f}', 'LastLoss': f'{means[-1]:.3f}'}
    for prefix, key in [('Real', 'train_reference'), ('Fake', 'generated')]:
        stats = metrics[key]
        values[prefix + 'IS'] = f"{stats['is_ignite']:.3f}"
        values[prefix + 'FID'] = f"{stats['fid_ignite']:.4f}"
        values[prefix + 'Pool'] = f"{stats['fid_pool']:.2f}"
    pilot_file = results / 'epoch20' / 'metrics.json'
    if pilot_file.exists():
        pilot = json.loads(pilot_file.read_text())['generated']
        values.update(PilotIS=f"{pilot['is_ignite']:.3f}", PilotFID=f"{pilot['fid_ignite']:.4f}",
                      PilotPool=f"{pilot['fid_pool']:.2f}")
    lines = ['\\newcommand{\\' + key + '}{' + value + '}' for key, value in values.items()]
    (dest.parent / 'numbers.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--dest', type=Path, default=Path('report/figures'))
    args = p.parse_args()
    figures(args.data, args.results, args.dest)
