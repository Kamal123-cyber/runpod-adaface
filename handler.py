"""
RunPod serverless GPU handler for AdaFace face embedding extraction.

Mirrors event/face_utils.py but runs on GPU (CUDAExecutionProvider).
Models are loaded once at module level per warm worker pod.

Input payload:
  {"images": [{"url": "https://..."} | {"b64": "<base64>"}, ...]}

Output:
  {"embeddings": [[[f, f, ...512], ...], ...]}
  One outer list per input image; each inner list is one 512-d embedding
  per detected face. Empty inner list = no face found.
"""
import base64
import logging
import os
import tempfile
import zipfile
from urllib.request import urlretrieve

import cv2
import gdown
import insightface
import numpy as np
import requests
import runpod
from insightface.model_zoo.arcface_onnx import ArcFaceONNX
from insightface.utils import face_align as _face_align

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('runpod_handler')

MODEL_PACK = 'adaface'
FP32_ONNX = 'adaface_ir101_webface12m.onnx'
RECOG_GDRIVE_ID = '1dgMFOASKnaujQcCL4sSYkKOkBrmXUUU1'
DET_ONNX = 'det_10g.onnx'
LANDMARK_ONNX = '2d106det.onnx'
AUX_ZIP_URL = (
    'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip'
)

MIN_FACE_PX = 40
CTX_ID = 0  # GPU device 0


def _pack_dir() -> str:
    home = os.environ.get('INSIGHTFACE_HOME', os.path.expanduser('~/.insightface'))
    d = os.path.join(home, 'models', MODEL_PACK)
    os.makedirs(d, exist_ok=True)
    return d


def _ready(path: str, min_bytes: int = 100_000) -> bool:
    return os.path.exists(path) and os.path.getsize(path) >= min_bytes


def _ensure_models(pack_dir: str) -> None:
    missing_aux = [
        name for name in (DET_ONNX, LANDMARK_ONNX)
        if not _ready(os.path.join(pack_dir, name))
    ]
    if missing_aux:
        logger.info('Downloading auxiliary models: %s', missing_aux)
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = os.path.join(tmp, 'aux.zip')
            urlretrieve(AUX_ZIP_URL, zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                for name in missing_aux:
                    zf.extract(name, pack_dir)

    fp32_path = os.path.join(pack_dir, FP32_ONNX)
    if not _ready(fp32_path, min_bytes=1_000_000):
        logger.info('Downloading AdaFace IR101...')
        gdown.download(
            f'https://drive.google.com/uc?id={RECOG_GDRIVE_ID}',
            fp32_path,
            quiet=False,
        )


def _patch_adaface(recog_model: ArcFaceONNX) -> None:
    """AdaFace expects BGR; InsightFace ArcFaceONNX defaults to RGB (swapRB=True)."""
    def get_feat(imgs):
        if not isinstance(imgs, list):
            imgs = [imgs]
        blob = cv2.dnn.blobFromImages(
            imgs,
            1.0 / recog_model.input_std,
            recog_model.input_size,
            (recog_model.input_mean,) * 3,
            swapRB=False,
        )
        return recog_model.session.run(
            recog_model.output_names, {recog_model.input_name: blob}
        )[0]

    recog_model.get_feat = get_feat


def _build_pipeline():
    pack_dir = _pack_dir()
    _ensure_models(pack_dir)

    face_app = insightface.app.FaceAnalysis(
        name=MODEL_PACK,
        allowed_modules=['detection', 'landmark_2d_106'],
    )
    face_app.prepare(ctx_id=CTX_ID)

    recog_path = os.path.join(pack_dir, FP32_ONNX)
    recog_model = ArcFaceONNX(recog_path)
    _patch_adaface(recog_model)
    recog_model.prepare(CTX_ID)
    face_app.models['recognition'] = recog_model

    try:
        face_app.det_model.detect(np.zeros((640, 640, 3), dtype=np.uint8))
        recog_model.get_feat([np.zeros((112, 112, 3), dtype=np.uint8)])
        logger.info('GPU warm-up complete')
    except Exception as exc:
        logger.warning('Warm-up failed (non-fatal): %s', exc)

    return face_app


logger.info('Loading AdaFace pipeline on GPU...')
FACE_APP = _build_pipeline()
logger.info('Pipeline ready')


def _decode_image(item: dict):
    if 'url' in item:
        resp = requests.get(item['url'], timeout=30)
        resp.raise_for_status()
        arr = np.frombuffer(resp.content, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if 'b64' in item:
        raw = base64.b64decode(item['b64'])
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return None


def handler(job):
    job_input = job.get('input', {})
    image_items = job_input.get('images', [])

    if not image_items:
        return {'error': 'no images provided', 'embeddings': []}

    rec_model = FACE_APP.models.get('recognition')
    image_size = rec_model.input_size[0]
    batch_size = int(os.environ.get('REC_BATCH_SIZE', '32'))

    all_crops = []
    image_face_spans = []

    for item in image_items:
        span_start = len(all_crops)
        try:
            img = _decode_image(item)
            if img is not None:
                bboxes, kpss = FACE_APP.det_model.detect(img, max_num=0, metric='default')
                if bboxes.shape[0] > 0 and kpss is not None:
                    for i in range(bboxes.shape[0]):
                        x1, y1, x2, y2 = bboxes[i, :4].astype(int)
                        if (x2 - x1) < MIN_FACE_PX or (y2 - y1) < MIN_FACE_PX:
                            continue
                        crop = _face_align.norm_crop(
                            img, landmark=kpss[i], image_size=image_size
                        )
                        all_crops.append(crop)
        except Exception as exc:
            logger.warning('Failed to process image item: %s', exc)
        image_face_spans.append((span_start, len(all_crops)))

    if not all_crops:
        return {'embeddings': [[] for _ in image_items]}

    all_embeddings = []
    for i in range(0, len(all_crops), batch_size):
        batch = all_crops[i:i + batch_size]
        embs = rec_model.get_feat(batch)
        all_embeddings.extend(embs)

    result_embeddings = [
        [e.tolist() for e in all_embeddings[start:end]]
        for start, end in image_face_spans
    ]

    return {'embeddings': result_embeddings}


runpod.serverless.start({'handler': handler})
