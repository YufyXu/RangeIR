# RangeIR

PyTorch implementation of attention-range mixing, spatial prompts and
per-task low-rank adapters for image denoising, deraining, dehazing, motion
deblurring and low-light enhancement. The entry points support three-task
and five-task settings.

## Environment

Use Python 3.11 and a CUDA GPU. Install the PyTorch build appropriate for the
CUDA environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The CLIP encoder uses ViT-B/32 and downloads its weights on first use unless
already cached. Datasets and restoration checkpoints must be supplied separately.
Run the following commands from the repository root on Linux. The data helper
creates symbolic links; Windows requires symbolic-link support/permission.

## Data

The data root must contain the following layout. Rain100L input and target
filenames must follow its rain-/norain- pairing convention.

```text
denoise/train/BSD400/
denoise/train/WED/
denoise/test/CBSD68/
denoise/test/Urban100/
derain/train/Rain100L/{input,target}/
derain/test/Rain100L/{input,target}/
dehaze/train/OTS/{hazy,clear}/
dehaze/test/SOTS/{indoor,outdoor}/{hazy,gt}/
deblur/GoPro/{train,test}/{blur,sharp}/
lowlight/LOL-v1/{train,test}/{low,high}/
```

```bash
python setup_local_data.py --data-root /path/to/datasets
```

This creates local links in datasets/ and local_data/, and training manifests in
local_manifests/. It does not copy or alter source images. The helper and the
training-pool constructor currently expect all five datasets/manifests, including
when selecting the three-task setting. Re-running the helper with the same data
root is supported; conflicting existing links or manifests cause an error.

## Checkpoints

Supply compatible base checkpoints as pretrained/restoration_3d.pth.tar and
pretrained/restoration_5d.pth.tar. These names are local conventions; no weights
are included or automatically downloaded by the restoration scripts. Files must
contain a state_dict mapping. Training accepts --pretrained to override its base
checkpoint; evaluation reads the setting-specific base checkpoint from pretrained/.

## Training

The commands below illustrate first-stage training. Set the options to match
the configuration of the experiment being reproduced:

```bash
python train_range.py \
  --setting 5d \
  --pretrained pretrained/restoration_5d.pth.tar \
  --save_dir runs/stage1 \
  --spatial 1 \
  --prompt 1 \
  --iters 2000
```

A second stage can initialize the range heads and enable low-rank adapters:

```bash
python train_range.py \
  --setting 5d \
  --pretrained pretrained/restoration_5d.pth.tar \
  --init runs/stage1/step_02000.pth.tar \
  --save_dir runs/stage2 \
  --spatial 1 \
  --prompt 1 \
  --lora_rank 8 \
  --lora_lr 2e-4 \
  --iters 3000
```

Use --setting 3d with the three-task base checkpoint for denoising at sigma
15/25/50, deraining and dehazing. Five-task evaluation uses sigma 25 plus
deraining, dehazing, deblurring and low-light enhancement. All training options
are available through python train_range.py --help after installing dependencies.

## Evaluation

```bash
mkdir -p runs/eval
python eval_range.py \
  --setting 5d \
  --ckpt runs/stage1/step_02000.pth.tar \
  --spatial 1 \
  --prompt 1 \
  --blur_stride 1 \
  --out runs/eval/stage1.json
```

Match --spatial, --prompt, --lora_rank and --full_tasks to the trained model.
For a second-stage checkpoint trained with rank 8, add --lora_rank 8 and supply
its checkpoint path. --blur_stride 1 evaluates every GoPro image; the default 5
uses a subset. --x8 1 enables geometric self-ensembling. --tasks can select tasks
such as denoise25, derain, dehaze, deblur and lowlight.

Evaluate the base checkpoint without range mixing using --released 1, with the
base checkpoint supplied as --ckpt. Both base and adapted evaluation require the
setting-specific pretrained/ file. Evaluation writes mean PSNR and SSIM per task
to --out. Create the output parent directory first.

## Checkpoint composition

If a configuration restores selected task slices from a reference checkpoint,
the included helper applies that operation without retraining:

```bash
python compose_ckpt.py \
  --lora runs/stage2/step_03000.pth.tar \
  --ref runs/stage1/step_02000.pth.tar \
  --off_tasks denoise \
  --out runs/composed.pth.tar
```

This zeros the selected task's adapter B tensors and restores its range tables
from --ref. --shared_from_ref 1 also restores shared estimator/prompt parameters.
Use compatible architecture options and ranks when loading the composed model.

## Files

- train_range.py: training, validation and resume handling.
- eval_range.py: base/adapted evaluation and optional geometric ensembling.
- compose_ckpt.py: task-specific checkpoint composition.
- setup_local_data.py and local_config.py: data preparation and relative defaults.
- net/: base network and range/prompt/adapter modules.
- utils/: datasets, crop/augmentation helpers and PSNR/SSIM metrics.
- THIRD_PARTY_NOTICES.md and licenses/: upstream attribution and license text.

Dataset images and checkpoints are supplied separately. Generated data links,
manifests and experiment outputs are excluded by .gitignore.
See THIRD_PARTY_NOTICES.md for source attribution and upstream distribution terms.
