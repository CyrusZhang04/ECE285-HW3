# Homework 3 · Histopathology image generation

Open **report/main.pdf** for the two-page report. The editable source is **report/main.tex**. The archive contains the NeurIPS style, the figures, the training log, the split manifest, the trained EMA weights and all generated evaluation samples.

## Reproduce the experiment

Run the commands below from the directory containing this README. Use Python 3.12 and a virtual environment. Training selects CUDA, Apple MPS or CPU depending on availability. Specify `--device cpu` to override the device. Random seeds fix the split and sampling setup. Floating-point results can vary across devices and library versions.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL --retry 3 'https://www.kaggle.com/api/v1/datasets/download/rushilprajapati/data-final?datasetVersionNumber=1' -o data/source.zip
python code/prepare.py data/source.zip
python code/train.py
python code/generate.py
python code/evaluate.py
python code/figures.py
```

The source ZIP contains several categories. Preparation reads only `data/Histopathology/`, validates the expected file count and records a SHA-256 hash for every resized crop in `results/split.csv`. Training uses each unique training crop once per epoch. To generate images directly from the bundled checkpoint without downloading the dataset, run:

```sh
python code/generate.py --count 16 --seed 2026 --out preview.npz
```

The `images` array in each output NPZ contains RGB images with shape `[N,64,64,3]` and dtype `uint8`. The evaluated samples are bundled in `results/generated.npz`. The exact settings, split counts and scores are in `results/train.json`, `results/data.json` and `results/metrics.json`. The evaluation script downloads torchvision's Inception-v3 weights on first use. Its probability-space FID and IS use PyTorch-Ignite. The pooled-feature FID uses the same network and inputs. The training reference is the first N crops of the seeded, shuffled training split.

The 20-epoch pilot used the same training setup and sampling seed. To regenerate the pilot comparison in the table, run the following before rebuilding the figures.

```sh
python code/generate.py --checkpoint results/epoch20/ema.pt --out results/epoch20/generated.npz
python code/evaluate.py --out results/epoch20
python code/figures.py
```

## Compile the report

From `report/`, run `pdflatex main.tex` twice. All inputs needed to rebuild the PDF are bundled. The dataset and Python environment are needed only to rerun the experiment.
