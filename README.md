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

## Third-party notices and licenses

<details>
<summary>Third-party attribution and license terms</summary>

- This implementation builds on DFPIR, "Degradation-Aware Feature Perturbation
  for All-in-One Image Restoration" (CVPR 2025):
  https://github.com/TxpHome/DFPIR.
- The base network includes code attributed to PromptIR, "Prompting for
  All-in-One Blind Image Restoration", by Vaishnav Potlapalli, Syed Waqas Zamir,
  Salman Khan and Fahad Shahbaz Khan: https://arxiv.org/abs/2306.13090.
  The Academic Public License for inherited PromptIR code and modifications
  is reproduced below.
- The image utility source attributes its code to Boyun Li.
- Window statistics reference TLC (Chu et al., ECCV 2022); the matching and
  load-balancing objectives reference QuReC, equations 7 and 5, respectively.
- CLIP is an external dependency from https://github.com/openai/CLIP
  and is distributed under its own license.

No DFPIR license text is included in the supplied source. Distribution rights
for inherited DFPIR code require confirmation from its rights holders.
The PromptIR license does not establish a license for the entire repository.

## ACADEMIC PUBLIC LICENSE

### Permissions
:heavy_check_mark: Non-Commercial use
:heavy_check_mark: Modification
:heavy_check_mark: Distribution
:heavy_check_mark: Private use

### Limitations
:x: Commercial Use
:x: Liability
:x: Warranty

### Conditions
:information_source: License and copyright notice
:information_source: Same License

PromptIR is free for use in noncommercial settings: at academic institutions for teaching and research use, and at non-profit research organizations.
You can use PromptIR in your research, academic work, non-commercial work, projects and personal work. We only ask you to credit us appropriately. 

You have the right to use the software, to distribute copies, to receive source code, to change the software and distribute your modifications or the modified software.
If you distribute verbatim or modified copies of this software, they must be distributed under this license.
This license guarantees that you're safe when using PromptIR in your work, for teaching or research.
This license guarantees that PromptIR will remain available free of charge for nonprofit use.
You can modify PromptIR to your purposes, and you can also share your modifications.

If you would like to use PromptIR in commercial settings, contact us so we can discuss options. Send an email to vaishnav.potlapalli@mbzuai.ac.ae




</details>
