"""
object_detection_3_places.py — Object Detection 3 สถานที่ : เลือกรูป → สแกนหา Object (YOLO11n + OpenCV)

เวอร์ชัน .py ของ object_detection_3_places.ipynb
  - 3 สถานที่ : ห้องเรียน / ห้องครัว / ห้องนั่งเล่น (แต่ละห้องมี Object เฉพาะตัวอย่างน้อย 5 ประเภท)
  - กรอง 2 ชั้น : Scene profile (ห้องไหน) + ROI (บริเวณไหนของภาพ)

วิธีใช้
  python object_detection_3_places.py                          # เปิดหน้าต่างเลือกรูป แล้วสแกน
  python object_detection_3_places.py kitchen.jpg --scene 2    # สแกนรูปที่ระบุ เริ่มที่ห้องครัว
  python object_detection_3_places.py --three                  # สรุปผลรวม 3 สถานที่ (ภาพจาก images/)
  python object_detection_3_places.py --camera                 # ใช้กล้องแบบ real-time

คีย์ลัด (ในหน้าต่างผล)
  1 ห้องเรียน | 2 ห้องครัว | 3 ห้องนั่งเล่น | 0 ทั้งหมด
  + / - ปรับ Confidence | r เปิด/ปิด ROI | a สลับจุดอ้างอิง | d วาด ROI ด้วยเมาส์
  o เปิดรูปใหม่ | s บันทึกผล (และเก็บเป็นภาพของสถานที่นั้น) | q ปิด
"""

import argparse
import os
import sys
import time
import urllib.request
from collections import Counter

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # ให้ models/ scans/ images/ อยู่ข้างไฟล์นี้เสมอ


# ============================================================ 1) ดาวน์โหลดโมเดล (ถ้ามีในโฟลเดอร์ models แล้วจะข้าม)

MODEL_DIR  = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "yolo11n.onnx")
MODEL_URL  = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx"


def download_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        print(f"✔ มีแล้ว : {MODEL_PATH}")
        return
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("⬇ กำลังดาวน์โหลด yolo11n.onnx ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH + ".part")
    os.replace(MODEL_PATH + ".part", MODEL_PATH)
    print(f"✔ เสร็จ   : yolo11n.onnx ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB)")


# ============================================================ 2) โหลดโมเดลด้วย OpenCV DNN

CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

IMGSZ          = 640
CONF_THRESHOLD = 0.40
NMS_THRESHOLD  = 0.40

net = None


def load_model():
    global net
    net = cv2.dnn.readNetFromONNX(MODEL_PATH)
    net.setInput(np.zeros((1, 3, IMGSZ, IMGSZ), np.float32))
    net.forward()                                   
    print(f"จำนวนคลาส: {len(CLASSES)} | โหลดโมเดลเรียบร้อย ✔")


def letterbox(frame, size=IMGSZ):
    """ย่อภาพโดยคงอัตราส่วน แล้วเติมขอบสีเทา — วัตถุไม่เบี้ยวตอนเข้าโมเดล"""
    h, w = frame.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((size, size, 3), 114, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, r, dx, dy


def run_model(frame):
    padded, r, dx, dy = letterbox(frame)
    blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, (IMGSZ, IMGSZ), swapRB=True, crop=False)
    net.setInput(blob)
    pred = net.forward()[0].T                       # (8400, 4 + 80)

    scores = pred[:, 4:]
    class_ids = scores.argmax(1)
    confidences = scores[np.arange(len(scores)), class_ids]
    keep = confidences >= CONF_THRESHOLD
    if not keep.any():
        return []

    cx, cy, bw, bh = pred[keep, :4].T
    confidences, class_ids = confidences[keep], class_ids[keep]
    rects = np.stack([(cx - bw / 2 - dx) / r, (cy - bh / 2 - dy) / r, bw / r, bh / r], axis=1)

    indices = cv2.dnn.NMSBoxesBatched(rects.tolist(), confidences.tolist(), class_ids.tolist(),
                                      float(CONF_THRESHOLD), float(NMS_THRESHOLD))
    fh, fw = frame.shape[:2]
    detections = []
    for i in np.array(indices).flatten():
        x, y, w, h = rects[i]
        x1, y1 = int(np.clip(x, 0, fw - 1)), int(np.clip(y, 0, fh - 1))
        x2, y2 = int(np.clip(x + w, 0, fw - 1)), int(np.clip(y + h, 0, fh - 1))
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            detections.append((int(class_ids[i]), float(confidences[i]), (x1, y1, x2 - x1, y2 - y1)))
    return detections



SCENE_PROFILES = {
    "ทั้งหมด (ไม่กรอง)": None,
    "ห้องเรียน": {
        "laptop", "mouse", "keyboard", "book", "backpack", "handbag", "scissors",   
        "person", "chair", "dining table", "bottle", "cup", "cell phone",
    },
    "ห้องครัว": {
        "refrigerator", "microwave", "oven", "toaster", "sink",                     
        "bowl", "fork", "knife", "spoon", "wine glass",
        "banana", "apple", "orange", "broccoli", "carrot",
        "sandwich", "hot dog", "pizza", "donut", "cake",
        "person", "chair", "dining table", "bottle", "cup",
    },
    "ห้องนั่งเล่น": {
        "couch", "tv", "remote", "potted plant", "vase", "clock",                  
        "teddy bear", "cat", "dog",
        "person", "chair", "bottle", "cup", "cell phone",
    },
}

SCENE_EN = {
    "ทั้งหมด (ไม่กรอง)": "All (no filter)",
    "ห้องเรียน": "Classroom",
    "ห้องครัว": "Kitchen",
    "ห้องนั่งเล่น": "Living room",
}

PLACES = [s for s, cls_set in SCENE_PROFILES.items() if cls_set]   # 3 สถานที่
KEY_SCENES = {ord("0"): "ทั้งหมด (ไม่กรอง)", ord("1"): "ห้องเรียน",
              ord("2"): "ห้องครัว", ord("3"): "ห้องนั่งเล่น"}

PLACE_IMAGES = {
    "ห้องเรียน":    os.path.join("images", "classroom.jpg"),
    "ห้องครัว":     os.path.join("images", "kitchen.jpg"),
    "ห้องนั่งเล่น": os.path.join("images", "living_room.jpg"),
}

CURRENT_SCENE = "ห้องเรียน"


def check_scene_profiles():
    """ตรวจว่าชื่อคลาสสะกดถูก และแต่ละห้องมีคลาสเฉพาะตัว (ไม่ซ้ำห้องอื่น) ≥ 5 ประเภท"""
    all_ok = True
    for scene in PLACES:
        cls_set = SCENE_PROFILES[scene]
        wrong = cls_set - set(CLASSES)
        others = set().union(*(SCENE_PROFILES[s] for s in PLACES if s != scene))
        unique = sorted(cls_set - others)
        ok = not wrong and len(unique) >= 5
        all_ok &= ok
        print(f"{scene:<12}: {len(cls_set):>2} คลาส | เฉพาะห้องนี้ {len(unique):>2} ประเภท "
              f"{'✔' if ok else '❌'}" + (f" สะกดผิด: {wrong}" if wrong else ""))
    return all_ok


# ============================================================ ROI — "นับเฉพาะวัตถุในบริเวณนี้ของภาพ"

ROI_ENABLED = False         
ROI_ANCHOR  = "bottom"      

# ค่าเริ่มต้น: สี่เหลี่ยมคางหมูครึ่งล่างของภาพ — พิกัดเป็นสัดส่วน 0–1
ROI_POINTS = [(0.10, 0.45), (0.90, 0.45), (1.00, 1.00), (0.00, 1.00)]

ROI_COLOR = (0, 200, 255)   # BGR : ส้ม-เหลือง


def roi_to_pixels(points, w, h):
    return np.array([[int(px * w), int(py * h)] for px, py in points], dtype=np.int32)


def anchor_point(box):
    x, y, w, h = box
    return (x + w / 2, y + h) if ROI_ANCHOR == "bottom" else (x + w / 2, y + h / 2)


def in_roi(box, roi_px):
    # pointPolygonTest คืนค่า >= 0 เมื่อจุดอยู่ในหรือบนขอบรูปหลายเหลี่ยม
    return cv2.pointPolygonTest(roi_px, tuple(float(v) for v in anchor_point(box)), False) >= 0


def draw_roi(frame, roi_px, alpha=0.20):
    overlay = frame.copy()
    cv2.fillPoly(overlay, [roi_px], ROI_COLOR)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.polylines(frame, [roi_px], True, ROI_COLOR, 2)



BOX_COLOR  = (255, 0, 255)    
TEXT_COLOR = (0, 255, 0)     
OUT_COLOR  = (160, 160, 160)  
FONT       = cv2.FONT_HERSHEY_SIMPLEX
HUD_HEIGHT = 12 + 24 * 3      
MIN_TYPES  = 5                


def put_label(frame, text, x, y, colour=TEXT_COLOR, scale=0.55):
    """ตัวอักษรบนพื้นดำ ให้อ่านออกทั้งบนพื้นสว่างและพื้นมืด"""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    y = max(y, th + 4)
    cv2.rectangle(frame, (x, y - th - 4), (x + tw + 4, y + base - 2), (0, 0, 0), -1)
    cv2.putText(frame, text, (x + 2, y - 2), FONT, scale, colour, 1, cv2.LINE_AA)


def detect_and_draw(frame, scene=None, use_roi=None, detections=None):
    """YOLO ตรวจทั้ง 80 คลาส → กรองตาม Scene → กรองตาม ROI → วาดกรอบ + นับจำนวนต่อคลาส"""
    scene = CURRENT_SCENE if scene is None else scene
    use_roi = ROI_ENABLED if use_roi is None else use_roi
    allowed = SCENE_PROFILES.get(scene)          # None = ไม่กรองคลาส

    if detections is None:
        detections = run_model(frame)

    h, w = frame.shape[:2]
    roi_px = roi_to_pixels(ROI_POINTS, w, h)
    if use_roi:
        draw_roi(frame, roi_px)

    counter = Counter()
    for cid, score, box in detections:
        name = CLASSES[cid]
        x, y, bw, bh = box

        # ชั้นที่ 1 : Scene filter
        if allowed is not None and name not in allowed:
            continue
        # ชั้นที่ 2 : ROI filter — มองเห็นแต่ไม่นับ วาดเป็นกรอบสีเทาบาง
        if use_roi and not in_roi(box, roi_px):
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), OUT_COLOR, 1)
            continue

        counter[name] += 1
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), BOX_COLOR, 2)
        label_y = y - 4 if y - 4 >= HUD_HEIGHT + 20 else HUD_HEIGHT + 22   
        put_label(frame, f"{name} {score * 100:.1f}%", x, label_y)
        if use_roi:
            ax, ay = map(int, anchor_point(box))
            cv2.circle(frame, (ax, ay), 4, TEXT_COLOR, -1)   

    return frame, counter


def summary_text(counter, times="×"):
    if not counter:
        return "ไม่พบวัตถุในพื้นที่" if times == "×" else "no objects in area"
    return ", ".join(f"{k} {times}{v}" for k, v in counter.most_common())


def draw_hud(frame, counter, scene=None, use_roi=None, fps=None, help_text=None):
    """แถบสรุปมุมบนซ้าย: สถานที่, จำนวนประเภท (เขียวเมื่อ ≥ 5), รายการวัตถุ"""
    scene = CURRENT_SCENE if scene is None else scene
    use_roi = ROI_ENABLED if use_roi is None else use_roi
    types = len(counter)
    lines = [
        f"Scene: {SCENE_EN[scene]}    ROI: {f'on ({ROI_ANCHOR})' if use_roi else 'off'}"
        f"    conf: {CONF_THRESHOLD:.2f}",
        f"objects: {sum(counter.values())}   types: {types} "
        f"{'(>=5 OK)' if types >= MIN_TYPES else f'(need {MIN_TYPES})'}"
        + (f"   FPS: {fps:.1f}" if fps else ""),
        summary_text(counter, times="x"),
    ]
    panel_w = min(frame.shape[1], 12 + max(cv2.getTextSize(t, FONT, 0.6, 1)[0][0] for t in lines))
    region = frame[0:HUD_HEIGHT, 0:panel_w]
    cv2.addWeighted(region, 0.35, np.zeros_like(region), 0.65, 0, region)
    colours = [(0, 255, 255), (0, 255, 0) if types >= MIN_TYPES else (0, 0, 255), (240, 240, 240)]
    for i, (text, colour) in enumerate(zip(lines, colours)):
        cv2.putText(frame, text, (8, 26 + 24 * i), FONT, 0.6, colour, 1, cv2.LINE_AA)
    if help_text:
        put_label(frame, help_text, 6, frame.shape[0] - 6, (200, 200, 200), 0.45)
    return frame


def save_screenshot(frame, scene=None):
    """บันทึกภาพผลลงโฟลเดอร์ scans/ ชื่อไฟล์มีชื่อสถานที่ — เอาไปใส่ PDF ส่งงาน"""
    scene = CURRENT_SCENE if scene is None else scene
    os.makedirs("scans", exist_ok=True)
    name = SCENE_EN[scene].split(" (")[0].replace(" ", "_")
    stem = os.path.join("scans", f"Project_{name}_{time.strftime('%Y%m%d_%H%M%S')}")
    path, n = f"{stem}.jpg", 2
    while os.path.exists(path):                 
        path, n = f"{stem}_{n}.jpg", n + 1
    cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("📷 บันทึกภาพ :", path)
    return path


# ============================================================ เลือกรูป / วาด ROI ด้วยเมาส์

def fit(image, max_side=1280):
    """ย่อภาพถ่ายจากมือถือ (เช่น 4000 px) ให้ด้านยาวสุด 1280 px — ตัวหนังสือบนภาพจะอ่านออก"""
    s = max_side / max(image.shape[:2])
    return cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else image


def read_image(path):
    """อ่านรูปได้แม้ path มีภาษาไทย (cv2.imread บน Windows อ่าน path ภาษาไทยไม่ได้)"""
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return None if image is None else fit(image)


def write_image(path, image):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if ok:
        buf.tofile(path)


def pick_image():
    """เปิดหน้าต่างเลือกไฟล์รูป คืน path หรือ None ถ้ากดยกเลิก"""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)          
    path = filedialog.askopenfilename(
        title="เลือกรูปที่จะสแกน",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
    )
    root.destroy()
    return path or None


def select_roi_with_mouse(base):
    """คลิกซ้าย = เพิ่มจุด, คลิกขวา = ลบจุดล่าสุด, Enter = บันทึก, Esc = ยกเลิก (ต้องมีอย่างน้อย 3 จุด)"""
    global ROI_POINTS, ROI_ENABLED
    h, w = base.shape[:2]
    pts = []
    win = "Draw ROI: L-click add | R-click undo | Enter save | Esc cancel"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            view = base.copy()
            for p in pts:
                cv2.circle(view, p, 5, ROI_COLOR, -1)
            if len(pts) >= 2:
                cv2.polylines(view, [np.array(pts, np.int32)], len(pts) >= 3, ROI_COLOR, 2)
            cv2.imshow(win, view)
            key = cv2.waitKey(20) & 0xFF
            if key == 13 and len(pts) >= 3:     # Enter
                ROI_POINTS = [(round(x / w, 3), round(y / h, 3)) for x, y in pts]
                ROI_ENABLED = True
                print("✔ บันทึก ROI แล้ว — คัดลอกไปใส่ในโค้ดเพื่อใช้ครั้งหน้า:\nROI_POINTS =", ROI_POINTS)
                break
            if key == 27:                       # Esc
                print("ยกเลิก — ใช้ ROI เดิม")
                break
    finally:
        cv2.destroyWindow(win)
        cv2.waitKey(1)


# ============================================================ โหมดหลัก : เลือกรูป → สแกน

WINDOW = "Object Detection 3 places (1/2/3 scene, 0 all, o open, s save, q quit)"
HELP = "1 class | 2 kitchen | 3 living | 0 all | +/- conf | r ROI | a anchor | d draw ROI | o open | s save | q quit"


def handle_common_key(key, raw):
    """คีย์ที่ใช้ร่วมกันทั้งโหมดรูปและกล้อง"""
    global CURRENT_SCENE, ROI_ENABLED, ROI_ANCHOR, CONF_THRESHOLD
    if key in KEY_SCENES:
        CURRENT_SCENE = KEY_SCENES[key]
        print("Scene ->", CURRENT_SCENE)
    elif key in (ord("+"), ord("=")):
        CONF_THRESHOLD = round(min(0.95, CONF_THRESHOLD + 0.05), 2)
        print(f"Confidence -> {CONF_THRESHOLD:.2f}")
    elif key in (ord("-"), ord("_")):
        CONF_THRESHOLD = round(max(0.05, CONF_THRESHOLD - 0.05), 2)
        print(f"Confidence -> {CONF_THRESHOLD:.2f}")
    elif key == ord("r"):
        ROI_ENABLED = not ROI_ENABLED
        print("ROI ->", "เปิด" if ROI_ENABLED else "ปิด")
    elif key == ord("a"):
        ROI_ANCHOR = "center" if ROI_ANCHOR == "bottom" else "bottom"
        print("จุดอ้างอิง ->", ROI_ANCHOR)
    elif key == ord("d"):
        select_roi_with_mouse(raw)


def window_closed():
    return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def run_picture(path=None):
    """เลือกรูป → สแกน แล้วสลับห้อง/ROI/Confidence ได้ทันทีโดยไม่ต้องเลือกรูปใหม่"""
    path = path or pick_image()
    if not path:
        print("ไม่ได้เลือกรูป — ปิดโปรแกรม")
        return 0
    image = read_image(path)
    if image is None:
        print("❌ อ่านรูปไม่ได้ :", path)
        return 1

    print(f"\n🔍 สแกน : {os.path.basename(path)}")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, image.shape[1], image.shape[0])
    cache_key, detections, last = None, [], None
    try:
        while True:
            if cache_key != (CONF_THRESHOLD, NMS_THRESHOLD):     
                cache_key = (CONF_THRESHOLD, NMS_THRESHOLD)
                detections = run_model(image)
            view, counter = detect_and_draw(image.copy(), detections=detections)
            draw_hud(view, counter, help_text=HELP)

            state = (CURRENT_SCENE, ROI_ENABLED, ROI_ANCHOR, cache_key, tuple(ROI_POINTS))
            if state != last:                                  
                last = state
                ok = len(counter) >= MIN_TYPES
                print(f"{'✔' if ok else '❌'} {CURRENT_SCENE}: {len(counter)} ประเภท —", summary_text(counter))

            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27) or window_closed():
                break
            if key == ord("o"):                             
                new_path = pick_image()
                new_image = read_image(new_path) if new_path else None
                if new_image is not None:
                    path, image, cache_key, last = new_path, new_image, None, None
                    print(f"\n🔍 สแกน : {os.path.basename(path)}")
                elif new_path:
                    print("❌ อ่านรูปไม่ได้ :", new_path)
            elif key == ord("s"):                               
                save_screenshot(view)
                if CURRENT_SCENE in PLACE_IMAGES:
                    write_image(PLACE_IMAGES[CURRENT_SCENE], image)
                    print(f"   เก็บเป็นภาพ{CURRENT_SCENE} : {PLACE_IMAGES[CURRENT_SCENE]}")
            else:
                handle_common_key(key, image)
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    return 0


# ============================================================ สรุปผลรวม 3 สถานที่ (สำหรับแคปหน้าจอส่งงาน)

def run_three_places(show=True):
    """สแกนภาพทั้ง 3 สถานที่จาก images/ → บันทึกแยกรายห้อง + ภาพรวม 3 ห้องต่อกัน"""
    results = []
    for scene in PLACES:
        image = read_image(PLACE_IMAGES[scene])
        if image is None:
            print(f"❌ {scene}: ไม่พบภาพ {PLACE_IMAGES[scene]} — เปิดรูปแล้วเลือกห้อง {scene} แล้วกด s ก่อน")
            continue
        out, counter = detect_and_draw(image.copy(), scene=scene, use_roi=False)
        draw_hud(out, counter, scene=scene, use_roi=False)
        save_screenshot(out, scene)
        ok = len(counter) >= MIN_TYPES
        print(f"{'✔' if ok else '❌'} {scene} ({SCENE_EN[scene]}): {len(counter)} ประเภท —", summary_text(counter))
        results.append(out)

    if not results:
        return 1
    height = 720                                
    row = np.hstack([cv2.resize(r, (int(r.shape[1] * height / r.shape[0]), height)) for r in results])
    os.makedirs("scans", exist_ok=True)
    path = os.path.join("scans", "Project_3_places.jpg")
    cv2.imwrite(path, row, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("🖼 ภาพรวม 3 สถานที่ :", path)

    if show:
        win = "3 places summary (any key = close)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, min(row.shape[1], 1600), int(row.shape[0] * min(row.shape[1], 1600) / row.shape[1]))
        cv2.imshow(win, row)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


# ============================================================ Real-time จากกล้อง

def open_camera(index=0):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def run_camera(index=0):
    cap = open_camera(index)
    if not cap.isOpened():
        print("❌ เปิดกล้องไม่ได้ — ตรวจสอบเลขกล้องหรือสิทธิ์การใช้กล้อง")
        return 1
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    prev, fps = time.time(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("❌ อ่านภาพจากกล้องไม่ได้")
                break
            raw = frame.copy()
            view, counter = detect_and_draw(frame)
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6) if fps else 1 / max(now - prev, 1e-6)
            prev = now
            draw_hud(view, counter, fps=fps, help_text=HELP.replace(" | o open", ""))
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or window_closed():
                break
            if key == ord("s"):
                save_screenshot(view)
                if CURRENT_SCENE in PLACE_IMAGES:
                    write_image(PLACE_IMAGES[CURRENT_SCENE], raw)
            else:
                handle_common_key(key, raw)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    return 0


# ============================================================ main

def main():
    global CURRENT_SCENE, ROI_ENABLED, CONF_THRESHOLD

    parser = argparse.ArgumentParser(description="Object Detection 3 สถานที่ — เลือกรูปแล้วสแกน (Scene + ROI)")
    parser.add_argument("image", nargs="?", help="path ของรูป (ถ้าไม่ใส่จะเปิดหน้าต่างให้เลือก)")
    parser.add_argument("--scene", type=int, default=1, choices=[0, 1, 2, 3],
                        help="0 ทั้งหมด, 1 ห้องเรียน, 2 ห้องครัว, 3 ห้องนั่งเล่น")
    parser.add_argument("--roi", action="store_true", help="เปิดการกรองด้วย ROI ตั้งแต่เริ่ม")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    parser.add_argument("--three", action="store_true", help="สรุปผลรวม 3 สถานที่จากภาพใน images/")
    parser.add_argument("--camera", nargs="?", type=int, const=0, default=None, metavar="INDEX",
                        help="ใช้กล้องแบบ real-time (ค่าเริ่มต้นกล้อง 0)")
    args = parser.parse_args()

    CURRENT_SCENE = KEY_SCENES[ord(str(args.scene))]
    ROI_ENABLED = args.roi
    CONF_THRESHOLD = args.conf

    print("Python :", sys.version.split()[0], "| OpenCV :", cv2.__version__)
    download_model()
    load_model()
    if not check_scene_profiles():
        return 1

    if args.three:
        return run_three_places()
    if args.camera is not None:
        return run_camera(args.camera)
    return run_picture(args.image)


if __name__ == "__main__":
    sys.exit(main())
