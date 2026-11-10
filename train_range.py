'Train attention-range mixing, spatial prompt heads and optional task-specific low-rank adapters.'
import argparse
import json
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, Subset

import clip
import net.model as M
import net.range_adapt as R
from local_config import configure_parser
from utils.dataset_utils import DenoiseTestDataset, DerainDehazeDataset, DeblurTestDataset, LOLTestDataset
from utils.image_utils import crop_img, data_augmentation
from utils.val_utils import compute_psnr_ssim

PROMPTS = ["Gaussian noise with a standard deviation of 15", "Gaussian noise with a standard deviation of 25",
           "Gaussian noise with a standard deviation of 50", "Rain degradation with rain lines",
           "Hazy degradation with normal haze", "Blur degradation with motion blur", "Lowlight degradation"]
POOL = ['denoise25', 'derain', 'dehaze', 'deblur', 'lowlight']  # training pool task index -> name
PROTO_NAMES = ['noise', 'rain', 'haze', 'blur', 'lowlight']
SIGMAS = [15, 25, 50]

p = argparse.ArgumentParser()
p.add_argument('--setting', choices=['5d', '3d'], default='5d',
               help='3d: denoise (sigma 15/25/50) + derain + dehaze, three-task setting')
p.add_argument('--pretrained', default='')
p.add_argument('--init', default='', help='stage-1 checkpoint (range heads, optionally backbone)')
p.add_argument('--save_dir', required=True)
p.add_argument('--iters', type=int, default=3000)
p.add_argument('--warmup', type=int, default=100)
p.add_argument('--lr', type=float, default=1e-3, help='range heads')
p.add_argument('--backbone_lr', type=float, default=0.0)
p.add_argument('--spatial', type=int, default=0)
p.add_argument('--prompt', type=int, default=0)
p.add_argument('--prompt_lr', type=float, default=1e-4, help='PromptFusion prompt projections')
p.add_argument('--fft', type=float, default=0.0)
p.add_argument('--lora_rank', type=int, default=0, help='per-degradation low-rank adapters on Transformer 1x1 convs')
p.add_argument('--lora_lr', type=float, default=2e-4)
p.add_argument('--train_tasks', nargs='*', default=[], help='train only on these pool tasks (validation still covers all)')
p.add_argument('--full_tasks', nargs='*', default=[], help='tasks fixed at full-map statistics (e.g. dehaze)')
p.add_argument('--keep_tasks', nargs='*', default=[], help='tasks also pulled towards the released model output (L1)')
p.add_argument('--keep_weight', type=float, default=1.0)
p.add_argument('--keep_x8_tasks', nargs='*', default=[], help='keep tasks whose target is the released x8 self-ensemble')
p.add_argument('--probe_sizes', type=int, nargs=5, default=None, help='images per validation set in the probe')
p.add_argument('--w_match', type=float, default=0.05)
p.add_argument('--w_bal', type=float, default=0.01)
p.add_argument('--clip', type=float, default=1.0)
p.add_argument('--patch_size', type=int, default=256)
p.add_argument('--mb', type=int, default=2, help='images per task microbatch (patch tasks)')
p.add_argument('--ema', type=float, default=0.999)
p.add_argument('--val_every', type=int, default=1000)
p.add_argument('--stop_drop', type=float, default=0.10, help='stop after 2 full validations with a task below released - this')
p.add_argument('--probe_every', type=int, default=250)
p.add_argument('--val_blur_stride', type=int, default=5)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--num_workers', type=int, default=8)
for n in ['data_file_dir', 'denoise_dir', 'derain_dir', 'dehaze_dir', 'deblur_dir', 'lowlight_dir',
          'denoise_path', 'derain_path', 'dehaze_path', 'deblur_path', 'lowlight_path']:
    p.add_argument('--' + n, type=str)
p.add_argument('--gpu', type=str, default='0')
p.add_argument('--cuda', type=int, default=0)
configure_parser(p)
p.set_defaults(num_workers=8)
args = p.parse_args()
args.pretrained = args.pretrained or f'pretrained/restoration_{args.setting}.pth.tar'
if args.setting == '5d':
    TASK_IDS = [0, 1, 2, 3, 4]  # pool tasks in every step
    TASKS = ['denoise25', 'derain', 'dehaze', 'deblur', 'lowlight']  # validation sets
    PROBE_DEFAULT = [20, 30, 50, 30, 15]
else:
    TASK_IDS = [0, 1, 2]
    TASKS = ['denoise15', 'denoise25', 'denoise50', 'derain', 'dehaze']
    PROBE_DEFAULT = [68, 68, 68, 100, 200]
args.probe_sizes = args.probe_sizes or PROBE_DEFAULT
if args.train_tasks:
    TASK_IDS = [t for t in TASK_IDS if POOL[t] in args.train_tasks]
NT = len(TASK_IDS)

##########################################################################
## gradient checkpointing per Transformer block / PromptFusion (R.STATE stays set until backward is done)

def install_checkpointing():
    """Wrap the current (possibly range_adapt-patched) forwards; call after the models are built."""
    tb, dg = M.TransformerBlock.forward, M.PromptFusionBlock.forward
    M.TransformerBlock.forward = lambda self, x: (checkpoint(tb, self, x, use_reentrant=False)
                                                  if self.training and torch.is_grad_enabled() else tb(self, x))
    M.PromptFusionBlock.forward = lambda self, x, t: (checkpoint(dg, self, x, t, use_reentrant=False)
                                                         if self.training and torch.is_grad_enabled()
                                                         else dg(self, x, t))


def build_model(device, protos):
    m = M.RestorationNet(device=device).cuda()
    sd = torch.load(args.pretrained, map_location='cpu')['state_dict']
    m.load_state_dict({k: v for k, v in sd.items() if k in m.state_dict()})
    R.attach(m, spatial=bool(args.spatial), prompt=bool(args.prompt), protos=protos)
    if args.lora_rank:
        R.add_task_lora(m, args.lora_rank)
    return m


def fft_loss(out, gt):
    return (torch.fft.rfft2(out).abs() - torch.fft.rfft2(gt).abs()).abs().mean()


##########################################################################
## Task-balanced training data

def _read(path):
    return crop_img(np.array(Image.open(path).convert('RGB')), base=16)


class FiveTaskPool(Dataset):
    """Index i -> task TASK_IDS[i % NT]; content drawn from an RNG seeded by (seed, i), so runs are resumable."""

    def __init__(self, a, length):
        self.a, self.length, self.ps = a, length, a.patch_size
        d = a.data_file_dir
        lines = lambda f: [l.strip() for l in open(d + f) if l.strip()]
        self.noise = [a.denoise_dir + n for n in lines('noisy/denoise.txt')]
        self.rain = [a.derain_dir + n for n in lines('rainy/rainTrain.txt')]
        haze = defaultdict(list)
        for n in lines('hazy/hazy_outside.txt'):
            haze[n.split('/')[-1].split('_')[0]].append(a.dehaze_dir + n)
        self.haze = [haze[k] for k in sorted(haze)]
        blur = defaultdict(list)
        for n in lines('gopro/train_gopro.txt'):
            blur[n.rsplit('-', 1)[0]].append(a.deblur_dir + 'blur/' + n)
        self.blur = [blur[k] for k in sorted(blur)]
        self.lol = [a.lowlight_dir + 'low/' + n for n in lines('lol/train_lol.txt')]

    def __len__(self):
        return self.length

    def _crop(self, rng, *imgs):
        h, w = imgs[0].shape[:2]
        if h < self.ps or w < self.ps:
            ph, pw = max(0, self.ps - h), max(0, self.ps - w)
            imgs = [np.pad(im, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode='reflect') for im in imgs]
            h, w = imgs[0].shape[:2]
        i, j = rng.randint(0, h - self.ps), rng.randint(0, w - self.ps)
        return [im[i:i + self.ps, j:j + self.ps] for im in imgs]

    @staticmethod
    def _aug(rng, *imgs):
        mode = rng.randint(0, 7)
        return [np.ascontiguousarray(im if mode == 0 else data_augmentation(im, mode)) for im in imgs]

    def _pair(self, task, rng):
        if task == 0:
            sigma_i = rng.randint(0, 2)
            clean, = self._aug(rng, *self._crop(rng, _read(rng.choice(self.noise))))
            nrng = np.random.default_rng(rng.getrandbits(63))
            noisy = np.clip(clean + nrng.standard_normal(clean.shape) * SIGMAS[sigma_i], 0, 255).astype(np.uint8)
            return noisy, clean, sigma_i
        if task == 1:
            p_ = rng.choice(self.rain)
            lq, gt = _read(p_), _read(p_.split('rainy')[0] + 'gt/norain-' + p_.split('rain-')[-1])
            return (*self._aug(rng, *self._crop(rng, lq, gt)), 3)
        if task == 2:
            p_ = rng.choice(rng.choice(self.haze))
            name = p_.split('/')[-1]
            gt_path = p_.split('synthetic')[0] + 'original/' + name.split('_')[0] + '.' + name.split('.')[-1]
            return (*self._aug(rng, *self._crop(rng, _read(p_), _read(gt_path))), 4)
        if task == 3:
            p_ = rng.choice(rng.choice(self.blur))
            gt_path = p_.split('blur/')[0] + 'sharp/' + p_.split('/')[-1]
            return (*self._aug(rng, *self._crop(rng, _read(p_), _read(gt_path))), 5)
        p_ = rng.choice(self.lol)
        gt_path = p_.split('low/')[0] + 'high/' + p_.split('/')[-1]
        return (*self._aug(rng, _read(p_), _read(gt_path)), 6)

    def __getitem__(self, i):
        task = TASK_IDS[i % NT]
        rng = random.Random(self.a.seed * 1_000_003 + i)
        n = 1 if task == 4 else self.a.mb
        pairs = [self._pair(task, rng) for _ in range(n)]
        lq = torch.stack([torch.from_numpy(q[0]).permute(2, 0, 1).float() / 255 for q in pairs])
        gt = torch.stack([torch.from_numpy(q[1]).permute(2, 0, 1).float() / 255 for q in pairs])
        return task, torch.tensor([q[2] for q in pairs]), lq, gt


def build_val(a):
    ns = argparse.Namespace(**vars(a))
    ns.denoise_path = os.path.join(a.denoise_path, 'bsd68/')
    ns.derain_path = a.derain_path + 'Rain100L/'
    def noise(sigma):
        d = DenoiseTestDataset(ns)
        d.set_sigma(sigma)
        return d
    if args.setting == '3d':
        return [(noise(15), 0), (noise(25), 1), (noise(50), 2), (DerainDehazeDataset(ns, task='derain'), 3),
                (DerainDehazeDataset(ns, task='dehaze'), 4)]
    blur = DeblurTestDataset(ns)
    blur.ids = sorted(blur.ids)
    return [(noise(25), 1), (DerainDehazeDataset(ns, task='derain'), 3), (DerainDehazeDataset(ns, task='dehaze'), 4),
            (Subset(blur, list(range(0, len(blur), a.val_blur_stride))), 5), (LOLTestDataset(ns), 6)]


def build_probe(val_sets):
    sizes = args.probe_sizes
    return [(Subset(ds, np.linspace(0, len(ds) - 1, min(n, len(ds))).round().astype(int).tolist()), i)
            for (ds, i), n in zip(val_sets, sizes)]


@torch.no_grad()
def validate(model, sets, codes, adapt=True):
    model.eval()
    res = []
    for ds, de_id in sets:
        np.random.seed(0)  # Fixed BSD68 noise realization for reproducible evaluation.
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0 if de_id == 1 else 4)
        ps = []
        for _, x, y in loader:
            c = codes[de_id:de_id + 1]
            t = torch.full((x.shape[0],), R.DE_TO_PROTO[de_id], dtype=torch.long, device='cuda')
            out = R.run(model, x.cuda(), c, t) if adapt else model(x.cuda(), c)
            ps.append(compute_psnr_ssim(out, y.cuda())[0])
        res.append(float(np.mean(ps)))
    model.train()
    return res


def range_summary(model, codes):
    """Mean weight on each range, per task, averaged over all attention layers and heads."""
    with torch.no_grad():
        task = torch.arange(R.K_PROTO, device='cuda')
        ws = torch.stack([m.range_head(task).mean(1)
                          for m in model.modules() if hasattr(m, 'range_head')]).mean(0)  # (5, R)
    names = [str(r) if r else 'full' for r in R.RANGES]
    return ' | '.join(f'{t}: ' + ' '.join(f'{n}={v:.2f}' for n, v in zip(names, w.tolist()))
                      for t, w in zip(PROTO_NAMES, ws) if t in [PROTO_NAMES[i] for i in TASK_IDS])


def main():
    os.makedirs(args.save_dir, exist_ok=True)
    R.FULL_TASKS.update(R.DE_TO_PROTO[{'denoise25': 1, 'derain': 3, 'dehaze': 4, 'deblur': 5, 'lowlight': 6}[t]]
                        for t in args.full_tasks)
    print('setting', args.setting, 'pretrained', args.pretrained, 'pool tasks', [POOL[t] for t in TASK_IDS], flush=True)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(args.cuda)
    json.dump(vars(args), open(os.path.join(args.save_dir, 'args.json'), 'w'), indent=1)
    logf = open(os.path.join(args.save_dir, 'log.jsonl'), 'a')
    log = lambda d: (logf.write(json.dumps(d) + '\n'), logf.flush())

    cm, _ = clip.load("ViT-B/32", device='cuda')
    with torch.no_grad():  # Encode each prompt separately to keep CLIP output deterministic.
        codes = torch.cat([cm.encode_text(clip.tokenize(t).cuda()).float() for t in PROMPTS])
        protos = torch.cat([cm.encode_text(clip.tokenize(t).cuda()).float() for t in R.PROTO_TEXT])
    del cm
    torch.cuda.empty_cache()

    model = build_model(args.cuda, protos)
    if args.init:
        sd, own = torch.load(args.init, map_location='cpu')['state_dict'], model.state_dict()
        sd = {(k[:-len('weight')] + 'base.weight' if k not in own and k[:-len('weight')] + 'base.weight' in own
               else k): v for k, v in sd.items()}  # checkpoints saved before the 1x1 convs were wrapped by TaskLoRA
        print('init from', args.init, model.load_state_dict(sd, strict=False))
    new = lambda n: any(t in n for t in ('range_head', 'range_sp', 'estimator'))
    head_p = [q for n, q in model.named_parameters() if new(n)]
    lora_p = [q for n, q in model.named_parameters() if n.endswith('.A') or n.endswith('.B')]
    prompt_p = [q for n, q in model.named_parameters() if 'prompt_proj' in n]
    # PromptFusion prompt MLPs only feed topk indices and never receive gradients
    body_p = [q for n, q in model.named_parameters() if not new(n) and 'prompt_proj' not in n
              and not (n.endswith('.A') or n.endswith('.B'))
              and not ('shuffle_channel' in n and 'linear_layer' in n)]
    for q in model.parameters():
        q.requires_grad_(False)
    groups = [{'params': head_p, 'lr': args.lr, 'base': args.lr}]
    if prompt_p:
        groups.append({'params': prompt_p, 'lr': args.prompt_lr, 'base': args.prompt_lr})
    if lora_p:
        groups.append({'params': lora_p, 'lr': args.lora_lr, 'base': args.lora_lr})
    if args.backbone_lr > 0:
        groups.append({'params': body_p, 'lr': args.backbone_lr, 'base': args.backbone_lr})
    params = [q for g in groups for q in g['params']]
    for q in params:
        q.requires_grad_(True)
    opt = torch.optim.Adam(groups, betas=(0.9, 0.999))
    print(f'trainable {sum(q.numel() for q in params) / 1e6:.3f}M (new modules {sum(q.numel() for q in head_p)}, '
          f'prompt {sum(q.numel() for q in prompt_p)}, task adapters {sum(q.numel() for q in lora_p)})')

    ema = build_model(args.cuda, protos)
    ema.load_state_dict(model.state_dict())
    ema.eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    teacher = None
    if args.keep_tasks:  # frozen released Restoration (no range heads); its forward runs with R.STATE cleared
        teacher = M.RestorationNet(device=args.cuda).cuda().eval()
        sd = torch.load(args.pretrained, map_location='cpu')['state_dict']
        teacher.load_state_dict({k: v for k, v in sd.items() if k in teacher.state_dict()})
        for q in teacher.parameters():
            q.requires_grad_(False)
        print('keep (distil to released) on', args.keep_tasks, 'weight', args.keep_weight)
    install_checkpointing()
    proto_of = torch.tensor(R.DE_TO_PROTO, device='cuda')

    start, hist = 0, {'init': None, 'probe_init': None, 'best_min': 0.0, 'best': -1.0}
    last = os.path.join(args.save_dir, 'last.pth')
    if os.path.isfile(last):
        ck = torch.load(last, map_location='cpu')
        model.load_state_dict(ck['state_dict']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt'])
        start, hist = ck['iter'], ck['hist']
        print(f'resumed at iter {start}')

    val_sets = build_val(args)
    probe_sets = build_probe(val_sets)
    if hist['probe_init'] is None:  # reference = released Restoration (no range mixing)
        hist['probe_init'] = validate(model, probe_sets, codes, adapt=False)
        print('[probe] released ' + ' '.join(f'{n}:{v:.3f}' for n, v in zip(TASKS, hist['probe_init'])), flush=True)
        r = validate(model, probe_sets, codes)
        print('[probe] it 0 (init) ' + ' '.join(f'{n}:{v - b:+.3f}' for n, v, b in zip(TASKS, r, hist['probe_init'])),
              flush=True)
    if hist['init'] is None:
        r = validate(model, val_sets, codes, adapt=False)
        hist['init'] = r
        print('[val] released ' + ' '.join(f'{n}:{v:.3f}' for n, v in zip(TASKS, r)) + f' avg {np.mean(r):.3f}',
              flush=True)
        log({'iter': 0, 'val_released': r})

    pool = FiveTaskPool(args, args.iters * NT)
    loader = DataLoader(Subset(pool, range(start * NT, args.iters * NT)), batch_size=NT, shuffle=False,
                        num_workers=args.num_workers, collate_fn=lambda b: b, pin_memory=True,
                        prefetch_factor=4, persistent_workers=True)
    l1 = nn.L1Loss()
    model.train()
    it, t0, run, aux = start, time.time(), np.zeros(5), np.zeros(3)  # aux: match, bal, image-level acc
    for batch in loader:
        it += 1
        for g in opt.param_groups:
            g['lr'] = g['base'] * min(1.0, it / args.warmup)
        opt.zero_grad(set_to_none=True)
        for task, de_ids, lq, gt in batch:
            lq, gt = lq.cuda(non_blocking=True), gt.cuda(non_blocking=True)
            de_ids = de_ids.cuda()
            c = codes[de_ids]
            tgt = None
            if teacher is not None and POOL[task] in args.keep_tasks:
                with torch.no_grad():
                    R.clear_state()
                    if POOL[task] in args.keep_x8_tasks:  # square crops: the 8 views batch together
                        vs = []
                        for tr in (0, 1):
                            y0 = lq.transpose(-1, -2) if tr else lq
                            for v in (0, 1):
                                y1 = y0.flip(-1) if v else y0
                                for h in (0, 1):
                                    vs.append(((y1.flip(-2) if h else y1), (tr, v, h)))
                        outs = teacher(torch.cat([v for v, _ in vs]), c.repeat(8, 1)).split(lq.shape[0])
                        und = []
                        for o, (_, (tr, v, h)) in zip(outs, vs):
                            o = o.flip(-2) if h else o
                            o = o.flip(-1) if v else o
                            und.append(o.transpose(-1, -2) if tr else o)
                        tgt = torch.stack(und).mean(0)
                    else:
                        tgt = teacher(lq, c)
            pi, logits = R.set_state(model, lq, c, proto_of[de_ids])
            out = model(lq, c)
            l_gt = l1(out, gt)
            loss = l_gt + (args.fft * fft_loss(out, gt) if args.fft else 0)
            if tgt is not None:
                loss = loss + args.keep_weight * l1(out, tgt)
            if pi is not None:
                l_match, l_bal = R.matching_loss(pi, logits, proto_of[de_ids])
                loss = loss + args.w_match * l_match + args.w_bal * l_bal
                aux += [l_match.item() / NT, l_bal.item() / NT,
                        (pi.mean((2, 3)).argmax(1) == proto_of[de_ids]).float().mean().item() / NT]
            (loss / NT).backward()  # equal task weights; checkpoint recomputation needs R.STATE until here
            R.clear_state()
            run[task] += l_gt.item()
        gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        with torch.no_grad():
            dcy = min(args.ema, (it - 1) / it)
            for pe, pm in zip(ema.parameters(), model.parameters()):
                if pm.requires_grad:
                    pe.mul_(dcy).add_(pm.detach(), alpha=1 - dcy)
        if it % 50 == 0:
            print(f'it {it}/{args.iters} loss ' + ' '.join(f'{run[t] / 50:.4f}' for t in TASK_IDS) +
                  (f' | match {aux[0] / 50:.3f} bal {aux[1] / 50:.3f} acc {aux[2] / 50:.2f}' if args.spatial or args.prompt else '') +
                  f' | gnorm {gn.item():.3f} {(time.time() - t0) / 50:.2f}s/it', flush=True)
            log({'iter': it, 'loss': (run / 50).tolist(), 'gnorm': gn.item(), 'aux': (aux / 50).tolist()})
            run, aux, t0 = np.zeros(5), np.zeros(3), time.time()
        if it % args.probe_every == 0 and it % args.val_every != 0 and it != args.iters:
            r = validate(ema, probe_sets, codes)
            delta = [v - b for v, b in zip(r, hist['probe_init'])]
            print(f'[probe] it {it} EMA ' + ' '.join(f'{n}:{d:+.3f}' for n, d in zip(TASKS, delta)) +
                  f' avg {np.mean(delta):+.3f}', flush=True)
            print('  range ' + range_summary(ema, codes), flush=True)
            log({'iter': it, 'probe': r, 'probe_delta': delta})
            t0 = time.time()
        if it % args.val_every == 0 or it == args.iters:
            r = validate(ema, val_sets, codes)
            delta = [v - b for v, b in zip(r, hist['init'])]
            avg = float(np.mean(r))
            print(f'[val] it {it} EMA ' + ' '.join(f'{n}:{v:.3f}({d:+.3f})' for n, v, d in zip(TASKS, r, delta)) +
                  f' avg {avg:.3f}({avg - np.mean(hist["init"]):+.3f})', flush=True)
            print('  range ' + range_summary(ema, codes), flush=True)
            log({'iter': it, 'val': r, 'delta': delta, 'avg': avg})
            ck = {'state_dict': ema.state_dict(), 'iter': it, 'val': r, 'args': vars(args)}
            torch.save(ck, os.path.join(args.save_dir, f'step_{it:05d}.pth.tar'))
            if avg > hist['best']:
                hist['best'] = avg
                torch.save(ck, os.path.join(args.save_dir, 'best.pth.tar'))
            if min(delta) > hist['best_min']:
                hist['best_min'] = min(delta)
                torch.save(ck, os.path.join(args.save_dir, 'best_min.pth.tar'))
                print(f'  saved best_min (smallest per-task gain {min(delta):+.3f})', flush=True)
            torch.save({'state_dict': model.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(),
                        'iter': it, 'hist': hist}, last + '.tmp')
            os.replace(last + '.tmp', last)
            hist['guard'] = hist.get('guard', 0) + 1 if min(delta) < -args.stop_drop else 0
            if hist['guard'] >= 2:
                print(f'early stop at {it}: {[n for n, d in zip(TASKS, delta) if d < -args.stop_drop]} below released '
                      f'by more than {args.stop_drop} twice', flush=True)
                break
            t0 = time.time()
        if it >= args.iters:
            break
    print('done', flush=True)


if __name__ == '__main__':
    main()
