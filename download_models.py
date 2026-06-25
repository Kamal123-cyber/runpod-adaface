"""
Pre-download AdaFace models before handler.py starts.

Supports INSIGHTFACE_HOME env var: set it to a RunPod network volume path
(e.g. /runpod-volume) so models persist across pod restarts and cold starts
drop from ~90s to ~5s.
"""
import os
import sys
import tempfile
import zipfile
from urllib.request import urlretrieve

import gdown

MODEL_PACK = 'adaface'
FP32_ONNX = 'adaface_ir101_webface12m.onnx'
RECOG_GDRIVE_ID = '1dgMFOASKnaujQcCL4sSYkKOkBrmXUUU1'
DET_ONNX = 'det_10g.onnx'
LANDMARK_ONNX = '2d106det.onnx'
AUX_ZIP_URL = (
    'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip'
)


def _pack_dir() -> str:
    home = os.environ.get('INSIGHTFACE_HOME', os.path.expanduser('~/.insightface'))
    d = os.path.join(home, 'models', MODEL_PACK)
    os.makedirs(d, exist_ok=True)
    return d


def _ready(path: str, min_bytes: int = 100_000) -> bool:
    return os.path.exists(path) and os.path.getsize(path) >= min_bytes


def main() -> None:
    d = _pack_dir()
    print(f'Model directory: {d}', flush=True)

    missing_aux = [
        name for name in (DET_ONNX, LANDMARK_ONNX)
        if not _ready(os.path.join(d, name))
    ]
    if missing_aux:
        print(f'Downloading auxiliary models: {missing_aux}', flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = os.path.join(tmp, 'aux.zip')
            urlretrieve(AUX_ZIP_URL, zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                for name in missing_aux:
                    zf.extract(name, d)
        print('Auxiliary models ready.', flush=True)
    else:
        print('Auxiliary models already present.', flush=True)

    fp32_path = os.path.join(d, FP32_ONNX)
    if not _ready(fp32_path, min_bytes=1_000_000):
        print(f'Downloading AdaFace IR101 ({FP32_ONNX})...', flush=True)
        gdown.download(
            f'https://drive.google.com/uc?id={RECOG_GDRIVE_ID}',
            fp32_path,
            quiet=False,
        )
        print('AdaFace model ready.', flush=True)
    else:
        print('AdaFace model already present.', flush=True)

    print('All models ready.', flush=True)


if __name__ == '__main__':
    main()
