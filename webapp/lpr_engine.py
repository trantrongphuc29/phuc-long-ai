"""
Tái sử dụng logic nhận dạng biển (tương đương lp_image.py / webcam) cho API web.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch

import function.helper as helper
import function.utils_rotate as utils_rotate

ROOT = Path(__file__).resolve().parents[1]

_yolo_lp: Any = None
_yolo_ocr: Any = None


def model_paths() -> tuple[str, str]:
    det = os.environ.get("LPR_DETECTOR", str(ROOT / "model" / "LP_detector_nano_61.pt"))
    ocr = os.environ.get("LPR_OCR", str(ROOT / "model" / "LP_ocr_nano_62.pt"))
    return det, ocr


def load_models() -> None:
    global _yolo_lp, _yolo_ocr
    if _yolo_lp is not None:
        return
    det, ocr = model_paths()
    if not Path(det).is_file() or not Path(ocr).is_file():
        raise FileNotFoundError(f"Thiếu weight: {det} hoặc {ocr}")
    _yolo_lp = torch.hub.load("yolov5", "custom", path=det, force_reload=False, source="local")
    _yolo_ocr = torch.hub.load("yolov5", "custom", path=ocr, force_reload=False, source="local")
    _yolo_ocr.conf = 0.60


def get_models() -> tuple[Any, Any]:
    load_models()
    assert _yolo_lp is not None and _yolo_ocr is not None
    return _yolo_lp, _yolo_ocr


def bgr_image_from_upload(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Không đọc được ảnh (định dạng không hợp lệ).")
    return img


def _lp_box_confidence(plate_row: list[Any]) -> Optional[float]:
    """Confidence bbox biển từ model phát hiện LP (cột thứ 5 trong xyxy)."""
    if len(plate_row) < 5:
        return None
    try:
        v = float(plate_row[4])
        if math.isnan(v):
            return None
        return max(0.0, min(1.0, v))
    except (TypeError, ValueError):
        return None


def _ocr_char_mean_confidence(yolo_ocr: Any, im: np.ndarray) -> Optional[float]:
    """Trung bình confidence các box ký tự từ model OCR."""
    results = yolo_ocr(im)
    df = results.pandas().xyxy[0]
    if df is None or len(df) == 0:
        return None
    if hasattr(df, "columns") and "confidence" in df.columns:
        m = float(df["confidence"].mean())
    else:
        arr = df.values
        if arr.size == 0 or arr.shape[1] < 5:
            return None
        m = float(np.mean(arr[:, 4].astype(np.float64)))
    if math.isnan(m):
        return None
    return max(0.0, min(1.0, m))


def _combined_confidence(lp_conf: Optional[float], ocr_conf: Optional[float]) -> Optional[float]:
    """Gộp điểm tin cậy (0–1): ưu tiên cả hai bằng sqrt(tích), không thì dùng cái có."""
    if lp_conf is not None and ocr_conf is not None:
        return max(0.0, min(1.0, math.sqrt(lp_conf * ocr_conf)))
    if lp_conf is not None:
        return lp_conf
    if ocr_conf is not None:
        return ocr_conf
    return None


def recognize_bgr(img: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """
    Trả về (danh_sách_plates, ảnh_đã_vẽ).
    Mỗi phần tử: text, bbox, confidence (gộp), confidence_lp, confidence_ocr
    """
    yolo_lp, yolo_ocr = get_models()
    out: list[dict] = []
    seen: set[str] = set()
    annotated = img.copy()

    plates = yolo_lp(img, size=640)
    list_plates = plates.pandas().xyxy[0].values.tolist()

    if len(list_plates) == 0:
        lp = helper.read_plate(yolo_ocr, img)
        if lp != "unknown" and lp not in seen:
            seen.add(lp)
            ocr_m = _ocr_char_mean_confidence(yolo_ocr, img)
            conf = _combined_confidence(None, ocr_m)
            out.append(
                {
                    "text": lp,
                    "bbox": None,
                    "confidence": conf,
                    "confidence_lp": None,
                    "confidence_ocr": ocr_m,
                }
            )
            label = lp if conf is None else f"{lp} ({conf:.0%})"
            cv2.putText(annotated, label, (7, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
    else:
        for plate in list_plates:
            x1, y1, x2, y2 = int(plate[0]), int(plate[1]), int(plate[2]), int(plate[3])
            w, h = x2 - x1, y2 - y1
            crop = img[y1 : y1 + h, x1 : x1 + w]
            lp_conf = _lp_box_confidence(list(plate))
            # #22c55e (RGB) → BGR for OpenCV
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (94, 197, 34), 2)
            lp = ""
            found = False
            for cc in range(0, 2):
                for ct in range(0, 2):
                    ocr_im = utils_rotate.deskew(crop, cc, ct)
                    lp = helper.read_plate(yolo_ocr, ocr_im)
                    if lp != "unknown":
                        ocr_m = _ocr_char_mean_confidence(yolo_ocr, ocr_im)
                        comb = _combined_confidence(lp_conf, ocr_m)
                        if lp not in seen:
                            seen.add(lp)
                            out.append(
                                {
                                    "text": lp,
                                    "bbox": [x1, y1, x2, y2],
                                    "confidence": comb,
                                    "confidence_lp": lp_conf,
                                    "confidence_ocr": ocr_m,
                                }
                            )
                        label = lp if comb is None else f"{lp} ({comb:.0%})"
                        cv2.putText(
                            annotated,
                            label,
                            (x1, max(y1 - 10, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (36, 255, 12),
                            2,
                        )
                        found = True
                        break
                if found:
                    break

    return out, annotated


def encode_jpeg(bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Không encode được JPEG.")
    return buf.tobytes()
