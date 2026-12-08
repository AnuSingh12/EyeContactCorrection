import atexit
from threading import Lock
import time

import cv2
from flask import Flask, jsonify, render_template, request, Response
import numpy as np

from inference_engine import EyeContactEngine, InferenceConfig


app = Flask(__name__)

CAMERA_INDEX = 0
state_lock = Lock()
config = InferenceConfig()
engine = EyeContactEngine()
camera = None


def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera = cap
        else:
            return None
    return camera


def release_resources():
    global camera
    if camera is not None and camera.isOpened():
        camera.release()
        camera = None
    engine.close()


atexit.register(release_resources)


def encode_jpeg(bgr_img: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(
        ".jpg",
        bgr_img,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    if not ok:
        raise RuntimeError("Failed to encode JPEG frame.")
    return buf.tobytes()


@app.route("/")
def index():
    return render_template("index.html", model_info=engine.checkpoint_info)


@app.route("/health")
def health():
    cam = get_camera()
    return jsonify({
        "status": "ok",
        "camera_available": cam is not None and cam.isOpened(),
        "model": engine.checkpoint_info,
    })


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    global config
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        with state_lock:
            if "enabled" in data:
                config.enabled = bool(data["enabled"])
            if "strength" in data:
                config.strength = float(np.clip(float(data["strength"]), 0.0, 1.5))
            if "control_gating" in data:
                config.control_gating = bool(data["control_gating"])
            if "temporal_smoothing" in data:
                config.temporal_smoothing = bool(data["temporal_smoothing"])
            if "show_boxes" in data:
                config.show_boxes = bool(data["show_boxes"])
    return jsonify({
        "enabled": config.enabled,
        "strength": config.strength,
        "control_gating": config.control_gating,
        "temporal_smoothing": config.temporal_smoothing,
        "show_boxes": config.show_boxes,
    })


@app.route("/api/process-image", methods=["POST"])
def process_uploaded_image():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]
    raw_bytes = np.frombuffer(file.read(), dtype=np.uint8)
    frame = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid image format"}), 400

    with state_lock:
        cfg_copy = InferenceConfig(**vars(config))

    raw_out, corr_out, status = engine.process_frame(frame, cfg_copy)

    # Combine side-by-side (left: original, right: corrected)
    combined = np.hstack([raw_out, corr_out])
    jpeg_bytes = encode_jpeg(combined, quality=88)

    import base64
    b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
    return jsonify({
        "image_base64": f"data:image/jpeg;base64,{b64_img}",
        "status": status,
    })


def generate_split_stream():
    while True:
        cam = get_camera()
        if cam is None or not cam.isOpened():
            placeholder = np.zeros((480, 1280, 3), dtype=np.uint8)
            cv2.putText(
                placeholder,
                "Webcam not detected — use Image Test below",
                (40, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (200, 200, 200),
                2,
            )
            frame_bytes = encode_jpeg(placeholder, quality=75)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
            time.sleep(0.5)
            continue

        ok, frame = cam.read()
        if not ok or frame is None:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        with state_lock:
            cfg_copy = InferenceConfig(**vars(config))

        raw_out, corr_out, _ = engine.process_frame(frame, cfg_copy)
        split_view = np.hstack([raw_out, corr_out])
        frame_bytes = encode_jpeg(split_view, quality=80)

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_split_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)




#Ye stateless Flask backend hai jo split-screen UI serve karta hai, live webcam se frames stream karta hai (MJPEG), settings update leta hai, aur jab physical webcam na ho tab image/frame upload ka option bhi deta hai.