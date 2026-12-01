"""Build a deduplicated image-level split from the original Kaggle ZIP."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
from PIL import Image, ImageOps


def prepare(archive, dest, results):
    dest.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    pictures, rows, seen = [], [], {}
    with zipfile.ZipFile(archive) as source:
        members = sorted(n for n in source.namelist()
                         if 'Histopathology' in PurePosixPath(n).parts and not n.endswith('/'))
        if len(members) != 5179:
            raise ValueError(f'Expected 5179 histopathology files, found {len(members)}')
        for name in members:
            with Image.open(io.BytesIO(source.read(name))) as im:
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                view = ImageOps.fit(rgb, (64, 64), method=Image.Resampling.LANCZOS)
            pixels = np.asarray(view)
            digest = hashlib.sha256(pixels.tobytes()).hexdigest()
            if digest not in seen:
                seen[digest] = len(pictures)
                pictures.append(pixels)
            rows.append((name, digest, seen[digest]))
    order = np.random.default_rng(42).permutation(len(pictures))
    holdout = order[:round(len(order) * .1)]
    train = order[len(holdout):]
    split = {int(i): ('heldout', j) for j, i in enumerate(holdout)}
    split.update({int(i): ('train', j) for j, i in enumerate(train)})
    with (results / 'split.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['archive_path', 'rgb64_sha256', 'split', 'array_index'])
        writer.writerows((name, sha, *split[i]) for name, sha, i in rows)
    data = np.stack(pictures)
    np.save(dest / 'train.npy', data[train])
    np.save(dest / 'heldout.npy', data[holdout])
    stats = dict(files=len(rows), unique=len(pictures), train=len(train), heldout=len(holdout))
    (results / 'data.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--dest', type=Path, default=Path('data'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    args = parser.parse_args()
    prepare(args.archive, args.dest, args.results)
