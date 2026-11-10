# RangeIR

PyTorch code for image restoration with attention-range mixing, spatial prompts
and task-specific low-rank adapters. Supports denoising, deraining, dehazing,
motion deblurring and low-light enhancement in three-task and five-task settings.

## Structure

- `train_range.py`: training and validation.
- `eval_range.py`: evaluation with optional geometric self-ensembling.
- `compose_ckpt.py`: task-specific checkpoint composition.
- `setup_local_data.py`: dataset links and training manifests.
- `local_config.py`: project-relative data defaults.
- `net/`: restoration network and adaptation modules.
- `utils/`: dataset loaders, image operations and PSNR/SSIM metrics.

## Setup

Use Python 3.11, Linux and a CUDA GPU. Install dependencies with a PyTorch build
compatible with your CUDA environment:

```bash
python -m pip install -r requirements.txt
```

CLIP uses `ViT-B/32`; its weights are downloaded on first use unless cached.

## Data

Organize the dataset root as follows:

```text
denoise/train/{BSD400,WED}/
denoise/test/{CBSD68,Urban100}/
derain/{train,test}/Rain100L/{input,target}/
dehaze/train/OTS/{hazy,clear}/
dehaze/test/SOTS/{indoor,outdoor}/{hazy,gt}/
deblur/GoPro/{train,test}/{blur,sharp}/
lowlight/LOL-v1/{train,test}/{low,high}/
```

Prepare local links and manifests from the repository root:

```bash
python setup_local_data.py --data-root /path/to/datasets
```

Data preparation and the training pool expect all five datasets, including for
the three-task setting. Rain100L uses its `rain-`/`norain-` filename convention.
Original dataset images remain in their supplied location.

## Usage

Datasets and restoration checkpoints are not included. Supply compatible base
checkpoints containing a `state_dict` mapping at
`pretrained/restoration_3d.pth.tar` and `pretrained/restoration_5d.pth.tar` for the
corresponding setting.

Example first-stage training:

```bash
python train_range.py --setting 5d \
  --pretrained pretrained/restoration_5d.pth.tar \
  --save_dir runs/stage1 --spatial 1 --prompt 1 --iters 2000
```

For second-stage adapter training, use a new `--save_dir`, set `--init` to the
first-stage checkpoint, and enable adapters with `--lora_rank 8 --lora_lr 2e-4`.
Use `--setting 3d` with the corresponding base checkpoint for three-task training.

Evaluate a trained checkpoint:

```bash
mkdir -p runs/eval
python eval_range.py --setting 5d \
  --ckpt runs/stage1/step_02000.pth.tar \
  --spatial 1 --prompt 1 --blur_stride 1 --out runs/eval/results.json
```

Match `--spatial`, `--prompt`, `--lora_rank` and `--full_tasks` to the trained
configuration. Evaluation also requires the setting-specific base checkpoint in
`pretrained/`. `--blur_stride 1` evaluates all GoPro test images; `--x8 1` enables
self-ensembling. See each script's `--help` for additional options.

## Third-party licenses

Third-party attribution, distribution terms and applicable license text are
provided in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[licenses/](licenses/).
