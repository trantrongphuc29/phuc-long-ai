CREATE DATABASE IF NOT EXISTS lpr_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE lpr_db;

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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
