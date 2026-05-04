from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any

import mysql.connector
from mysql.connector.pooling import MySQLConnectionPool

_pool: MySQLConnectionPool | None = None


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def is_enabled() -> bool:
    return _env_bool("LPR_DB_ENABLED", True)


def _db_config() -> dict[str, Any]:
    return {
        "host": os.getenv("LPR_DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("LPR_DB_PORT", "3306")),
        "user": os.getenv("LPR_DB_USER", "root"),
        "password": os.getenv("LPR_DB_PASSWORD", ""),
        "database": os.getenv("LPR_DB_NAME", "lpr_db"),
        "charset": "utf8mb4",
        "use_unicode": True,
        "autocommit": False,
    }


def _server_config() -> dict[str, Any]:
    return {
        "host": os.getenv("LPR_DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("LPR_DB_PORT", "3306")),
        "user": os.getenv("LPR_DB_USER", "root"),
        "password": os.getenv("LPR_DB_PASSWORD", ""),
        "charset": "utf8mb4",
        "use_unicode": True,
        "autocommit": True,
    }


def ensure_database_exists() -> None:
    if not is_enabled():
        return
    server_cfg = _server_config()
    db_name = os.getenv("LPR_DB_NAME", "lpr_db")
    conn = mysql.connector.connect(**server_cfg)
    cur = conn.cursor()
    try:
        cur.execute(
            f"CREATE DATABASE IF NOT EXISTS `{db_name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
    finally:
        cur.close()
        conn.close()


def init_pool() -> None:
    global _pool
    if not is_enabled() or _pool is not None:
        return
    ensure_database_exists()
    cfg = _db_config()
    _pool = MySQLConnectionPool(
        pool_name="lpr_pool",
        pool_size=int(os.getenv("LPR_DB_POOL_SIZE", "5")),
        pool_reset_session=True,
        **cfg,
    )


@contextmanager
def _conn_cursor():
    if _pool is None:
        raise RuntimeError("MySQL pool chưa khởi tạo.")
    conn = _pool.get_connection()
    cur = conn.cursor()
    try:
        yield conn, cur
    finally:
        cur.close()
        conn.close()


def init_schema() -> None:
    if not is_enabled():
        return
    init_pool()
    with _conn_cursor() as (conn, cur):
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_events (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
              detected_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
              source_mode ENUM('image_upload', 'camera_capture', 'video_frame', 'unknown') NOT NULL DEFAULT 'unknown',
              detection_mode ENUM('manual_upload', 'manual_capture', 'auto_stream', 'batch_process', 'unknown') NOT NULL DEFAULT 'unknown',
              recognition_method VARCHAR(120) NOT NULL DEFAULT 'yolov5_detector+yolov5_ocr',
              confidence_method VARCHAR(120) NOT NULL DEFAULT 'sqrt(lp_conf*ocr_conf)',
              request_filename VARCHAR(255) NULL,
              request_mime_type VARCHAR(120) NULL,
              image_size_bytes INT UNSIGNED NULL,
              processing_ms INT UNSIGNED NULL,
              status ENUM('success', 'failure') NOT NULL DEFAULT 'success',
              plates_count INT UNSIGNED NOT NULL DEFAULT 0,
              error_message TEXT NULL,
              created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
              updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
              PRIMARY KEY (id),
              KEY idx_detection_events_detected_at (detected_at),
              KEY idx_detection_events_source_mode (source_mode),
              KEY idx_detection_events_detection_mode (detection_mode)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS detected_plates (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
              event_id BIGINT UNSIGNED NOT NULL,
              plate_text VARCHAR(32) NOT NULL,
              confidence_combined DECIMAL(6,5) NULL,
              confidence_lp DECIMAL(6,5) NULL,
              confidence_ocr DECIMAL(6,5) NULL,
              bbox_x1 INT NULL,
              bbox_y1 INT NULL,
              bbox_x2 INT NULL,
              bbox_y2 INT NULL,
              created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
              PRIMARY KEY (id),
              KEY idx_detected_plates_event_id (event_id),
              KEY idx_detected_plates_plate_text (plate_text),
              CONSTRAINT fk_detected_plates_event
                FOREIGN KEY (event_id) REFERENCES detection_events (id)
                ON DELETE CASCADE
                ON UPDATE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )
        conn.commit()


def _normalize_source_mode(v: str | None) -> str:
    allowed = {"image_upload", "camera_capture", "video_frame"}
    if not v:
        return "unknown"
    x = v.strip().lower()
    return x if x in allowed else "unknown"


def _normalize_detection_mode(v: str | None) -> str:
    allowed = {"manual_upload", "manual_capture", "auto_stream", "batch_process"}
    if not v:
        return "unknown"
    x = v.strip().lower()
    return x if x in allowed else "unknown"


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def save_detection_event(
    *,
    source_mode: str | None,
    detection_mode: str | None,
    request_filename: str | None,
    request_mime_type: str | None,
    image_size_bytes: int | None,
    processing_ms: int | None,
    status: str,
    plates: list[dict[str, Any]],
    error_message: str | None = None,
) -> int | None:
    if not is_enabled():
        return None
    init_pool()
    with _conn_cursor() as (conn, cur):
        cur.execute(
            """
            INSERT INTO detection_events (
              source_mode, detection_mode, recognition_method, confidence_method,
              request_filename, request_mime_type, image_size_bytes, processing_ms,
              status, plates_count, error_message
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                _normalize_source_mode(source_mode),
                _normalize_detection_mode(detection_mode),
                "yolov5_detector+yolov5_ocr",
                "sqrt(lp_conf*ocr_conf)",
                request_filename,
                request_mime_type,
                image_size_bytes,
                processing_ms,
                status,
                len(plates),
                error_message,
            ),
        )
        event_id = cur.lastrowid

        if plates:
            for p in plates:
                bbox = p.get("bbox")
                x1 = y1 = x2 = y2 = None
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    try:
                        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    except (TypeError, ValueError):
                        x1 = y1 = x2 = y2 = None

                cur.execute(
                    """
                    INSERT INTO detected_plates (
                      event_id, plate_text,
                      confidence_combined, confidence_lp, confidence_ocr,
                      bbox_x1, bbox_y1, bbox_x2, bbox_y2
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        event_id,
                        str(p.get("text") or ""),
                        _to_float(p.get("confidence")),
                        _to_float(p.get("confidence_lp")),
                        _to_float(p.get("confidence_ocr")),
                        x1,
                        y1,
                        x2,
                        y2,
                    ),
                )

        conn.commit()
        return int(event_id)


def _normalize_history_date(v: str | None) -> str | None:
    """Chuẩn hóa về YYYY-MM-DD cho SQL. Chấp nhận dd-MM-yyyy, dd/MM/yyyy hoặc yyyy-MM-dd; None nếu rỗng."""
    if v is None:
        return None
    raw = str(v).strip()
    if not raw:
        return None
    s = raw[:10].replace("/", "-")
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    raise ValueError("Định dạng ngày không hợp lệ (dùng dd-MM-yyyy hoặc yyyy-MM-dd).")


def get_recent_history(
    limit: int = 50,
    *,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    if not is_enabled():
        return []
    df = _normalize_history_date(date_from)
    dt = _normalize_history_date(date_to)
    if df and dt and df > dt:
        df, dt = dt, df
    init_pool()
    lim = max(1, min(int(limit), 500))

    # Chọn đúng `lim` sự kiện (theo bộ lọc), rồi mới JOIN biển — tránh LIMIT trên JOIN
    # làm mất bản ghi / cắt giữa nhiều biển trên cùng một event.
    sub_parts: list[str] = ["1=1"]
    sub_params: list[Any] = []
    if df:
        sub_parts.append("e2.detected_at >= %s")
        sub_params.append(f"{df} 00:00:00")
    if dt:
        end_exc = datetime.strptime(dt, "%Y-%m-%d") + timedelta(days=1)
        sub_parts.append("e2.detected_at < %s")
        sub_params.append(end_exc.strftime("%Y-%m-%d %H:%M:%S"))
    sub_where = " AND ".join(sub_parts)
    sub_params.append(lim)

    sql = (
        """
            SELECT
              e.id,
              e.detected_at,
              e.source_mode,
              e.detection_mode,
              e.status,
              e.plates_count,
              e.processing_ms,
              p.plate_text,
              p.confidence_combined
            FROM detection_events e
            INNER JOIN (
              SELECT e2.id
              FROM detection_events e2
              WHERE """
        + sub_where
        + """
              ORDER BY e2.id DESC
              LIMIT %s
            ) ev ON e.id = ev.id
            LEFT JOIN detected_plates p ON p.event_id = e.id
            ORDER BY e.id DESC, p.id ASC
        """
    )

    with _conn_cursor() as (_conn, cur):
        cur.execute(sql, tuple(sub_params))
        rows = cur.fetchall()

    events: dict[int, dict[str, Any]] = {}
    order: list[int] = []

    def _to_iso_dt(v: Any) -> str | None:
        if v is None:
            return None
        if hasattr(v, "isoformat"):
            try:
                return v.isoformat()
            except Exception:
                pass
        if isinstance(v, str):
            s = v.strip()
            if not s:
                return None
            try:
                return datetime.fromisoformat(s.replace("Z", "+00:00")).isoformat()
            except Exception:
                return s
        return str(v)

    for row in rows:
        (
            event_id,
            detected_at,
            source_mode,
            detection_mode,
            status,
            plates_count,
            processing_ms,
            plate_text,
            conf_combined,
        ) = row
        if event_id not in events:
            events[event_id] = {
                "event_id": int(event_id),
                "detected_at": _to_iso_dt(detected_at),
                "source_mode": source_mode,
                "detection_mode": detection_mode,
                "status": status,
                "plates_count": int(plates_count or 0),
                "processing_ms": int(processing_ms) if processing_ms is not None else None,
                "plates": [],
            }
            order.append(event_id)
        if plate_text:
            events[event_id]["plates"].append(
                {
                    "text": plate_text,
                    "confidence": float(conf_combined) if conf_combined is not None else None,
                }
            )

    result: list[dict[str, Any]] = []
    for event_id in order[:lim]:
        result.append(events[event_id])
    return result
