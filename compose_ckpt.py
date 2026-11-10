"""Compose a checkpoint: per-task LoRA run with the adapters of --off_tasks switched off (B = 0) and their
range tables taken from a reference (stage-1) checkpoint (default: denoise, as in 3D). Optionally the shared estimator / range_sp / prompt_proj
from the reference too (--shared_from_ref)."""
import argparse
import torch
import net.range_adapt as R

p = argparse.ArgumentParser()
p.add_argument('--lora', required=True)
p.add_argument('--ref', required=True)
p.add_argument('--out', required=True)
p.add_argument('--shared_from_ref', type=int, default=0)
p.add_argument('--off_tasks', nargs='*', default=['denoise'], help='denoise derain dehaze deblur lowlight')
a = p.parse_args()
sd = torch.load(a.lora, map_location='cpu')
ref = torch.load(a.ref, map_location='cpu')['state_dict']
s = sd['state_dict']
PROTO = {'denoise': R.DE_TO_PROTO[1], 'derain': R.DE_TO_PROTO[3], 'dehaze': R.DE_TO_PROTO[4], 'deblur': R.DE_TO_PROTO[5],
         'lowlight': R.DE_TO_PROTO[6]}  # sigma 15/25/50 share the noise prototype
ks = [PROTO[t] for t in a.off_tasks]
print('adapters off for', a.off_tasks)
n = 0
for name, v in s.items():
    if name.endswith('.B'):
        v[ks] = 0.; n += 1
    elif name.endswith('range_head.logits'):
        v[ks] = ref[name][ks]; n += 1
    elif a.shared_from_ref and any(t in name for t in ('estimator', 'range_sp', 'prompt_proj')):
        s[name] = ref[name].clone(); n += 1
print('modified', n, 'tensors')
sd['composed'] = vars(a)
torch.save(sd, a.out)
