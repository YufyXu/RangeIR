"""Full-test-set evaluation of a train_range.py checkpoint (x1), optionally with some tasks fixed at full-map
statistics (net/range_adapt.FULL_TASKS). Same sets and BSD68 noise seed as train_range.py; GoPro uses every
--blur_stride-th image (1 = all 1111)."""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import clip
import net.model as M
import net.range_adapt as R
from local_config import configure_parser
from utils.dataset_utils import DenoiseTestDataset, DerainDehazeDataset, DeblurTestDataset, LOLTestDataset
from utils.val_utils import compute_psnr_ssim

PROMPTS = ["Gaussian noise with a standard deviation of 15", "Gaussian noise with a standard deviation of 25",
           "Gaussian noise with a standard deviation of 50", "Rain degradation with rain lines",
           "Hazy degradation with normal haze", "Blur degradation with motion blur", "Lowlight degradation"]
TASKS = {'denoise15': 0, 'denoise25': 1, 'denoise50': 2, 'derain': 3, 'dehaze': 4, 'deblur': 5, 'lowlight': 6}
TASKS_5D = ['denoise25', 'derain', 'dehaze', 'deblur', 'lowlight']
TASKS_3D = ['denoise15', 'denoise25', 'denoise50', 'derain', 'dehaze']

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True)
p.add_argument('--spatial', type=int, default=0)
p.add_argument('--prompt', type=int, default=0)
p.add_argument('--full_tasks', nargs='*', default=[], help='tasks fixed at full-map statistics')
p.add_argument('--setting', choices=['5d', '3d'], default='5d')
p.add_argument('--lora_rank', type=int, default=0)
p.add_argument('--tasks', nargs='+', default=None)
p.add_argument('--blur_stride', type=int, default=5)
p.add_argument('--x8', type=int, default=0, help='x8 self-ensemble (flips / transpose)')
p.add_argument('--released', type=int, default=0, help='evaluate the released model (no range state)')
p.add_argument('--grids', type=int, default=2, choices=[2, 4], help='shifted window grids per range')
p.add_argument('--out', required=True)
for n in ['data_file_dir', 'denoise_path', 'derain_path', 'dehaze_path', 'deblur_path', 'lowlight_path']:
    p.add_argument('--' + n, type=str)
p.add_argument('--gpu', type=str, default='0')
p.add_argument('--cuda', type=int, default=0)
configure_parser(p)
a = p.parse_args()
a.tasks = a.tasks or (TASKS_3D if a.setting == '3d' else TASKS_5D)

R.STATE['grids'] = a.grids
R.FULL_TASKS.update(R.DE_TO_PROTO[TASKS[t]] for t in a.full_tasks)
cm, _ = clip.load("ViT-B/32", device='cuda')
with torch.no_grad():
    codes = torch.cat([cm.encode_text(clip.tokenize(t).cuda()).float() for t in PROMPTS])
    protos = torch.cat([cm.encode_text(clip.tokenize(t).cuda()).float() for t in R.PROTO_TEXT])
del cm
torch.cuda.empty_cache()

sd = torch.load(f'pretrained/restoration_{a.setting}.pth.tar', map_location='cpu')['state_dict']
model = M.RestorationNet(device=0).cuda().eval()
model.load_state_dict({k: v for k, v in sd.items() if k in model.state_dict()})
R.attach(model, spatial=bool(a.spatial), prompt=bool(a.prompt), protos=protos)
if a.lora_rank:
    R.add_task_lora(model, a.lora_rank)
if not a.released:
    print(model.load_state_dict(torch.load(a.ckpt, map_location='cpu')['state_dict'], strict=False))

ns = argparse.Namespace(**vars(a))
ns.denoise_path = os.path.join(a.denoise_path, 'bsd68/')
ns.derain_path = a.derain_path + 'Rain100L/'


def dataset(t):
    if t.startswith('denoise'):
        d = DenoiseTestDataset(ns)
        d.set_sigma(int(t[-2:]))
        return d
    if t in ('derain', 'dehaze'):
        return DerainDehazeDataset(ns, task=t)
    if t == 'deblur':
        d = DeblurTestDataset(ns)
        d.ids = sorted(d.ids)
        return Subset(d, list(range(0, len(d), a.blur_stride)))
    return LOLTestDataset(ns)


def views(x):
    out = []
    for t in (0, 1):
        y = x.transpose(-1, -2) if t else x
        for v in (0, 1):
            yv = y.flip(-1) if v else y
            for h in (0, 1):
                out.append((yv.flip(-2) if h else yv, (t, v, h)))
    return out


def undo(y, op):
    t, v, h = op
    y = y.flip(-2) if h else y
    y = y.flip(-1) if v else y
    return y.transpose(-1, -2) if t else y


def restore(x, code, task):
    f = (lambda z: model(z, code)) if a.released else (lambda z: R.run(model, z, code, task))
    if not a.x8:
        return f(x)
    return torch.stack([undo(f(v), op) for v, op in views(x)]).mean(0)


res, ssim = {}, {}
with torch.no_grad():
    for t in a.tasks:
        de = TASKS[t]
        np.random.seed(0)  # Fixed BSD68 noise realization for reproducible evaluation.
        loader = DataLoader(dataset(t), batch_size=1, shuffle=False, num_workers=0 if t.startswith('denoise') else 2)
        task = torch.tensor([R.DE_TO_PROTO[de]], device='cuda')
        m = [compute_psnr_ssim(restore(x.cuda(), codes[de:de + 1], task), y.cuda())[:2] for _, x, y in loader]
        res[t] = float(np.mean([q[0] for q in m]))
        ssim[t] = float(np.mean([q[1] for q in m]))
        print(f'{t}: {res[t]:.3f} / {ssim[t]:.4f} ({len(m)} images)', flush=True)
print(f'avg {np.mean(list(res.values())):.3f}', flush=True)
json.dump({'grids': a.grids, 'setting': a.setting, 'ckpt': a.ckpt, 'released': a.released, 'x8': a.x8, 'full_tasks': a.full_tasks, 'blur_stride': a.blur_stride, 'psnr': res, 'ssim': ssim},
          open(a.out, 'w'), indent=1)
