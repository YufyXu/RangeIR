#!/usr/bin/env python3
"""Create compatibility links and manifests without changing canonical images."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = None
VIEW = ROOT / 'local_data'
MANIFESTS = ROOT / 'local_manifests'


def link(source, target):
    source = Path(source)
    assert source.exists(), source
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.readlink() == source:
        return
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.symlink_to(source, target_is_directory=source.is_dir())


def manifest(relative, names):
    path = MANIFESTS / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ''.join(name + '\n' for name in sorted(names))
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(f'Manifest conflict: {path}')
    else:
        path.write_text(text)


def main():
    global DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=os.environ.get('RESTORATION_DATA_ROOT'),
                        help='Root of the prepared restoration datasets')
    args = parser.parse_args()
    if not args.data_root:
        parser.error('Supply --data-root or set RESTORATION_DATA_ROOT')
    DATA = Path(args.data_root).expanduser().resolve()
    if not DATA.is_dir():
        parser.error(f'Dataset directory does not exist: {DATA}')
    link(DATA, ROOT / 'datasets')
    for dataset in ('BSD400', 'WED'):
        for p in sorted((DATA / 'denoise/train' / dataset).iterdir()):
            link(p, VIEW / 'train/denoise' / p.name)
    mappings = {
        'train/rain/rainy': 'derain/train/Rain100L/input',
        'train/rain/gt': 'derain/train/Rain100L/target',
        'train/haze/synthetic': 'dehaze/train/OTS/hazy',
        'train/haze/original': 'dehaze/train/OTS/clear',
        'train/gopro/blur': 'deblur/GoPro/train/blur',
        'train/gopro/sharp': 'deblur/GoPro/train/sharp',
        'train/lol/low': 'lowlight/LOL-v1/train/low',
        'train/lol/high': 'lowlight/LOL-v1/train/high',
        'test/denoise/bsd68': 'denoise/test/CBSD68',
        'test/denoise/urban100': 'denoise/test/Urban100',
        'test/rain/Rain100L/input': 'derain/test/Rain100L/input',
        'test/rain/Rain100L/target': 'derain/test/Rain100L/target',
        'test/gopro/blur': 'deblur/GoPro/test/blur',
        'test/gopro/sharp': 'deblur/GoPro/test/sharp',
        'test/lol/low': 'lowlight/LOL-v1/test/low',
        'test/lol/high': 'lowlight/LOL-v1/test/high',
    }
    for split in ('indoor', 'outdoor'):
        mappings[f'test/sots/{split}/input'] = f'dehaze/test/SOTS/{split}/hazy'
        mappings[f'test/sots/{split}/target'] = f'dehaze/test/SOTS/{split}/gt'
    for target, source in mappings.items():
        link(DATA / source, VIEW / target)
    manifest('noisy/denoise.txt', (p.name for p in (VIEW / 'train/denoise').iterdir()))
    manifest('rainy/rainTrain.txt', ('rainy/' + p.name for p in (VIEW / 'train/rain/rainy').iterdir()))
    manifest('hazy/hazy_outside.txt', ('synthetic/' + p.name for p in (VIEW / 'train/haze/synthetic').iterdir()))
    manifest('gopro/train_gopro.txt', (p.name for p in (VIEW / 'train/gopro/blur').iterdir()))
    manifest('lol/train_lol.txt', (p.name for p in (VIEW / 'train/lol/low').iterdir()))
    print(json.dumps({'data_root': str(DATA), 'view': str(VIEW),
                      'manifest_counts': {p.relative_to(MANIFESTS).as_posix(): len(p.read_text().splitlines())
                                          for p in MANIFESTS.rglob('*.txt')}}, indent=2))


if __name__ == '__main__':
    main()
