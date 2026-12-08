from pathlib import Path
import time

import torch
from src.ecc_net import ECCNet
from src.warping import correct_eye

import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

def load_eccnet():
    device = torch.device("cpu")
    model = ECCNet().to(device)

    checkpoint_path = PROJECT_DIR / "models" / "eccnet_phase3_best.pth"
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("ECC-Net loaded successfully.")
    print("Best Epoch:", checkpoint["epoch"])
    print("Validation Loss:", checkpoint["best_validation_loss"])

    return model, device

def predict_corrected_eye(model, device, eye_crop):
    if eye_crop is None:
        return None

    image = eye_crop.astype(np.float32) / 255.0

    image_tensor = torch.from_numpy(image)
    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0).to(device)

    target_angle = torch.zeros((1, 2), device=device)

    with torch.inference_mode():
        vector_field, brightness_map = model(image_tensor, target_angle)
        corrected = correct_eye(image_tensor, vector_field, brightness_map)

    corrected = corrected.squeeze().cpu().numpy()
    corrected = np.clip(corrected * 255, 0, 255).astype(np.uint8)

    return corrected

FACE_MODEL = PROJECT_DIR / "models" / "face_landmarker.task"

CAMERA_INDEX = 0

# MediaPipe eye contour landmark indices
LEFT_EYE = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398
]

RIGHT_EYE = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246
]


# ==========================================
# 2. EYE CROPPING
# ==========================================

def crop_eye(frame, landmarks, indices):

    height, width = frame.shape[:2]

    points = np.array([
        [
            int(landmarks[i].x * width),
            int(landmarks[i].y * height)
        ]
        for i in indices
    ])

    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)

    eye_width = x_max - x_min
    eye_height = y_max - y_min

    # Add margin around eye
    margin_x = int(eye_width * 0.25)
    margin_y = int(eye_height * 0.65)

    x1 = max(0, x_min - margin_x)
    y1 = max(0, y_min - margin_y)
    x2 = min(width, x_max + margin_x)
    y2 = min(height, y_max + margin_y)

    if x2 <= x1 or y2 <= y1:
        return None, None

    eye_crop = frame[y1:y2, x1:x2]

    if eye_crop.size == 0:
        return None, None

    # Grayscale preprocessing
    gray_eye = cv2.cvtColor(
        eye_crop,
        cv2.COLOR_BGR2GRAY
    )

    # ECC-Net expected spatial dimensions:
    # Height = 32, Width = 64
    resized_eye = cv2.resize(
        gray_eye,
        (64, 32),
        interpolation=cv2.INTER_AREA
    )

    return resized_eye, (x1, y1, x2, y2)


# ==========================================
# 3. DISPLAY HELPER
# ==========================================

def make_display(image, label):

    if image is None:
        image = np.zeros((32, 64), dtype=np.uint8)

    display = cv2.resize(
        image,
        (256, 128),
        interpolation=cv2.INTER_NEAREST
    )

    display = cv2.cvtColor(
        display,
        cv2.COLOR_GRAY2BGR
    )

    cv2.putText(
        display,
        label,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1
    )

    return display


# ==========================================
# 4. MAIN WEBCAM PIPELINE
# ==========================================

def main():

    model, device = load_eccnet()

    if not FACE_MODEL.exists():
        raise FileNotFoundError(
            f"Face Landmarker model not found: {FACE_MODEL}"
        )

    base_options = python.BaseOptions(
        model_asset_path=str(FACE_MODEL)
    )

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1
    )

    landmarker = vision.FaceLandmarker.create_from_options(
        options
    )

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        landmarker.close()
        raise RuntimeError("Could not open webcam.")

    print("Webcam started.")
    print("Press Q to exit.")

    start_time = time.perf_counter()

    try:
        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            # Mirror webcam display
            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            rgb_frame = np.ascontiguousarray(rgb_frame)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            left_crop = None
            right_crop = None

            left_corrected = None
            right_corrected = None

            if result.face_landmarks:

                face = result.face_landmarks[0]

                # Extract left eye
                left_crop, left_box = crop_eye(
                    frame, face, LEFT_EYE
                )

                # Extract right eye
                right_crop, right_box = crop_eye(
                    frame, face, RIGHT_EYE
                )

                # Apply ECC-Net correction
                left_corrected = predict_corrected_eye(
                    model, device, left_crop
                )

                right_corrected = predict_corrected_eye(
                    model, device, right_crop
                )

                # Draw eye bounding boxes
                for box in (left_box, right_box):

                    if box is not None:
                        x1, y1, x2, y2 = box

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                cv2.putText(
                    frame,
                    "Face Detected",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "No Face Detected",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            # Display webcam
            cv2.imshow(
                "ECC-Net - Webcam Eye Detection",
                frame
            )

            # Display ECC-Net corrected eyes
            left_corrected_display = make_display(
                left_corrected, "Left Corrected"
            )

            right_corrected_display = make_display(
                right_corrected, "Right Corrected"
            )

            corrected_display = np.hstack([
                left_corrected_display,
                right_corrected_display
            ])

            cv2.imshow(
                "ECC-Net - Corrected Eye Crops",
                corrected_display
            )

            # Display extracted eyes
            left_display = make_display(
                left_crop, "Left Eye"
            )

            right_display = make_display(
                right_crop, "Right Eye"
            )

            eye_display = np.hstack([
                left_display,
                right_display
            ])

            cv2.imshow(
                "ECC-Net - Extracted Eye Crops",
                eye_display
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break



    finally:

        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()

        print("Webcam closed.")


if __name__ == "__main__":
    main()
