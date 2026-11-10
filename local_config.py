"""Project-relative data defaults; CLI arguments take precedence."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def configure_parser(parser):
    data = ROOT / 'local_data'
    defaults = dict(
        gpu='0', cuda=0, batch_size=1, num_workers=2,
        data_file_dir=str(ROOT / 'local_manifests') + '/',
        denoise_dir=str(data / 'train/denoise') + '/',
        derain_dir=str(data / 'train/rain') + '/',
        dehaze_dir=str(data / 'train/haze') + '/',
        deblur_dir=str(data / 'train/gopro') + '/',
        lowlight_dir=str(data / 'train/lol') + '/',
        denoise_path=str(data / 'test/denoise') + '/',
        derain_path=str(data / 'test/rain') + '/',
        dehaze_path=str(data / 'test/sots/outdoor') + '/',
        deblur_path=str(data / 'test/gopro') + '/',
        lowlight_path=str(data / 'test/lol') + '/',
    )
    supported = {action.dest for action in parser._actions}
    parser.set_defaults(**{k: v for k, v in defaults.items() if k in supported})

