"""
Chạy từ thư mục gốc project:
  uvicorn webapp.main:app --host 0.0.0.0 --port 8000

Trình duyệt: http://127.0.0.1:8000/
"""
from __future__ import annotations

import base64
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from webapp import lpr_engine
from webapp import mysql_store

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="LPR Web", description="Nhận dạng biển số (bọc module có sẵn)")


@app.on_event("startup")
def _startup() -> None:
    try:
        lpr_engine.load_models()
    except Exception as e:
        print(f"[LPR] Cảnh báo khởi tạo model: {e}")
    try:
        mysql_store.ensure_database_exists()
        mysql_store.init_schema()
    except Exception as e:
        print(f"[LPR] Cảnh báo khởi tạo MySQL: {e}")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    p = STATIC / "index.html"
    if not p.is_file():
        return "<p>Thiếu static/index.html</p>"
    return p.read_text(encoding="utf-8")


def _clean_q(v: str | None) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


@app.get("/api/history")
def get_history(
    limit: int = 30,
    date_from: str | None = Query(None, description="yyyy-MM-dd"),
    date_to: str | None = Query(None, description="yyyy-MM-dd"),
) -> JSONResponse:
    try:
        items = mysql_store.get_recent_history(
            limit=limit,
            date_from=_clean_q(date_from),
            date_to=_clean_q(date_to),
        )
        return JSONResponse({"ok": True, "items": items})
    except ValueError as e:
        return JSONResponse({"ok": False, "items": [], "error": str(e)}, status_code=400)
    except Exception as e:
        return JSONResponse({"ok": False, "items": [], "error": str(e)}, status_code=500)


@app.post("/api/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    source_mode: str = Form("image_upload"),
    detection_mode: str = Form("manual_upload"),
) -> JSONResponse:
    ct = file.content_type or ""
    if ct and not (ct.startswith("image/") or ct == "application/octet-stream"):
        raise HTTPException(400, "Chỉ chấp nhận file ảnh (image/*).")
    data = await file.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "Ảnh quá lớn (tối đa 20MB).")
    t0 = time.perf_counter()
    try:
        img = lpr_engine.bgr_image_from_upload(data)
        plates, ann = lpr_engine.recognize_bgr(img)
        jpeg = lpr_engine.encode_jpeg(ann)
        b64 = base64.standard_b64encode(jpeg).decode("ascii")
        processing_ms = int((time.perf_counter() - t0) * 1000.0)
        event_id = None
        db_error = None
        try:
            event_id = mysql_store.save_detection_event(
                source_mode=source_mode,
                detection_mode=detection_mode,
                request_filename=file.filename,
                request_mime_type=ct,
                image_size_bytes=len(data),
                processing_ms=processing_ms,
                status="success",
                plates=plates,
            )
        except Exception as e:
            db_error = str(e)
            print(f"[LPR] Cảnh báo ghi MySQL: {e}")
        return JSONResponse(
            {
                "ok": True,
                "plates": plates,
                "image_base64": b64,
                "event_id": event_id,
                "db_saved": event_id is not None,
                "db_error": db_error,
                "processing_ms": processing_ms,
            }
        )
    except ValueError as e:
        processing_ms = int((time.perf_counter() - t0) * 1000.0)
        try:
            mysql_store.save_detection_event(
                source_mode=source_mode,
                detection_mode=detection_mode,
                request_filename=file.filename,
                request_mime_type=ct,
                image_size_bytes=len(data),
                processing_ms=processing_ms,
                status="failure",
                plates=[],
                error_message=str(e),
            )
        except Exception as log_err:
            print(f"[LPR] Cảnh báo ghi MySQL: {log_err}")
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        processing_ms = int((time.perf_counter() - t0) * 1000.0)
        try:
            mysql_store.save_detection_event(
                source_mode=source_mode,
                detection_mode=detection_mode,
                request_filename=file.filename,
                request_mime_type=ct,
                image_size_bytes=len(data),
                processing_ms=processing_ms,
                status="failure",
                plates=[],
                error_message=str(e),
            )
        except Exception as log_err:
            print(f"[LPR] Cảnh báo ghi MySQL: {log_err}")
        raise HTTPException(500, str(e)) from e


if STATIC.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
