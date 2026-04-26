import argparse
import os
import sys
from typing import Optional

# Giúp OpenCV trên Windows chọn backend ổn định hơn (nên đặt trước khi import cv2)
if sys.platform == "win32":
    os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_MSMF", "1")

import cv2
import torch

import function.helper as helper
import function.utils_rotate as utils_rotate


def _warmup_read(cap: cv2.VideoCapture, n: int = 15) -> bool:
    """Một số webcam báo isOpened() nhưng vài frame đầu trống — đọc thử vài khung."""
    for _ in range(n):
        ret, frame = cap.read()
        if ret and frame is not None and getattr(frame, "size", 0) > 0:
            return True
    return False


def open_camera(device_index: int) -> Optional[cv2.VideoCapture]:
    """
    Thử lần lượt các backend phổ biến trên Windows cho cùng một chỉ số camera.
    """
    if sys.platform == "win32":
        caps_to_try = [
            (cv2.CAP_MSMF, "MSMF (Media Foundation)"),
            (cv2.CAP_DSHOW, "DirectShow"),
            (0, "mặc định OpenCV"),
        ]

        for api, label in caps_to_try:
            cap = cv2.VideoCapture(device_index, api) if api else cv2.VideoCapture(device_index)
            if not cap.isOpened():
                cap.release()
                continue
            if _warmup_read(cap):
                print(f"Đã mở camera index={device_index} ({label}).")
                return cap
            cap.release()
        return None

    cap = cv2.VideoCapture(device_index)
    if cap.isOpened() and _warmup_read(cap):
        print(f"Đã mở camera index={device_index}.")
        return cap
    if cap.isOpened():
        cap.release()
    return None


ap = argparse.ArgumentParser(description="Nhận dạng biển số từ webcam hoặc file video.")
ap.add_argument(
    "-c",
    "--camera",
    type=int,
    default=0,
    help="Chỉ số camera (0, 1, 2...). Mặc định 0.",
)
ap.add_argument(
    "-i",
    "--input",
    type=str,
    default="",
    help="Đường dẫn file video (nếu có thì bỏ qua --camera).",
)
args = ap.parse_args()

vid: Optional[cv2.VideoCapture] = None

if args.input:
    vid = cv2.VideoCapture(args.input)
    if not vid.isOpened() or not _warmup_read(vid):
        print(f"Không mở được hoặc không đọc được file: {args.input}")
        sys.exit(1)
    print("Đã mở file video.")
else:
    vid = open_camera(args.camera)
    if vid is None:
        print(f"Không mở được camera index={args.camera}.")
        print("Gợi ý:")
        print("  1) python webcam.py -c 1            # thử camera khác")
        print("  2) Windows: Cài đặt > Camera > bật quyền cho Python/Terminal")
        print("  3) Đóng Zoom/Teams/Camera đang chiếm thiết bị")
        sys.exit(1)

# load model (sau khi camera OK — tránh chờ model rồi mới biết cam lỗi)
print("Đang tải YOLOv5 (có thể mất vài chục giây lần đầu)...")
yolo_LP_detect = torch.hub.load(
    "yolov5", "custom", path="model/LP_detector_nano_61.pt", force_reload=True, source="local"
)
yolo_license_plate = torch.hub.load(
    "yolov5", "custom", path="model/LP_ocr_nano_62.pt", force_reload=True, source="local"
)
yolo_license_plate.conf = 0.60

print("Nhấn 'c' để chụp và nhận dạng, nhấn 'q' để thoát.")

last_result_frame = None


def recognize_on_frame(src):
    frame = src.copy()
    plates = yolo_LP_detect(frame, size=640)
    list_plates = plates.pandas().xyxy[0].values.tolist()
    list_read_plates = set()
    for plate in list_plates:
        flag = 0
        x = int(plate[0])  # xmin
        y = int(plate[1])  # ymin
        w = int(plate[2] - plate[0])  # xmax - xmin
        h = int(plate[3] - plate[1])  # ymax - ymin
        crop_img = frame[y : y + h, x : x + w]
        cv2.rectangle(
            frame,
            (int(plate[0]), int(plate[1])),
            (int(plate[2]), int(plate[3])),
            color=(0, 0, 225),
            thickness=2,
        )
        lp = ""
        for cc in range(0, 2):
            for ct in range(0, 2):
                lp = helper.read_plate(
                    yolo_license_plate, utils_rotate.deskew(crop_img, cc, ct)
                )
                if lp != "unknown":
                    list_read_plates.add(lp)
                    cv2.putText(
                        frame,
                        lp,
                        (int(plate[0]), int(plate[1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (36, 255, 12),
                        2,
                    )
                    flag = 1
                    break
            if flag == 1:
                break
    return frame, list_read_plates


while True:
    ret, frame = vid.read()
    if not ret or frame is None:
        print("Không đọc được khung hình (hết video hoặc camera ngắt).")
        break

    display = frame.copy()
    cv2.putText(
        display,
        "Nhan 'c' de chup & nhan dang | 'q' de thoat",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    if last_result_frame is not None:
        h = min(last_result_frame.shape[0], display.shape[0])
        w = min(last_result_frame.shape[1], display.shape[1])
        display[:h, :w] = last_result_frame[:h, :w]

    cv2.imshow("frame", display)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        result_frame, read_plates = recognize_on_frame(frame)
        last_result_frame = result_frame
        if read_plates:
            print("Biển số đọc được:", ", ".join(sorted(read_plates)))
        else:
            print("Không đọc được biển số từ ảnh vừa chụp.")

vid.release()
cv2.destroyAllWindows()
