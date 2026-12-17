from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import torch

from src.ecc_net import ECCNet


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_DIR / "models" / "eccnet_phase3_best.pth"
FACE_LANDMARKER_MODEL = PROJECT_DIR / "models" / "face_landmarker.task"

LEFT_EYE_CONTOUR = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
]

RIGHT_EYE_CONTOUR = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
]

LEFT_IRIS_INDICES = [474, 475, 476, 477]
RIGHT_IRIS_INDICES = [469, 470, 471, 472]


@dataclass
class InferenceConfig:
    enabled: bool = True
    strength: float = 1.00          # 0.0 to 1.5 gaze correction strength
    control_gating: bool = True     # Gate on blinks / wide head yaw
    temporal_smoothing: bool = True
    show_boxes: bool = False
    alpha: float = 0.75
    beta: float = 0.06


class AlphaBetaFlowFilter:
    """Smooths 2D vector fields across consecutive frames."""

    def __init__(self, alpha: float = 0.75, beta: float = 0.06):
        self.alpha = alpha
        self.beta = beta
        self.pos: np.ndarray | None = None
        self.vel: np.ndarray | None = None

    def reset(self):
        self.pos = None
        self.vel = None

    def update(self, flow: np.ndarray) -> np.ndarray:
        if self.pos is None or self.pos.shape != flow.shape:
            self.pos = flow.copy()
            self.vel = np.zeros_like(flow)
            return flow

        pred_pos = self.pos + self.vel
        residual = flow - pred_pos
        self.pos = pred_pos + self.alpha * residual
        self.vel = self.vel + self.beta * residual
        return self.pos.copy()


class EyeContactEngine:
    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        face_model_path: Path = FACE_LANDMARKER_MODEL,
    ):
        self.device = torch.device("cpu")
        self.checkpoint_path = Path(checkpoint_path)
        self.face_model_path = Path(face_model_path)

        self.model, self.checkpoint_info = self._load_model()
        self.landmarker = self._load_landmarker()

        self.flow_filters = {
            "left": AlphaBetaFlowFilter(),
            "right": AlphaBetaFlowFilter(),
        }

    # def _load_model(self):
    #     if not self.checkpoint_path.exists():
    #         raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

    #     model = ECCNet().to(self.device)
    #     checkpoint = torch.load(
    #         self.checkpoint_path,
    #         map_location=self.device,
    #         weights_only=False,
    #     )
    #     state_dict = checkpoint.get("model_state_dict", checkpoint)
    #     model.load_state_dict(state_dict)
    #     model.eval()

    #     return model, {"checkpoint": self.checkpoint_path.name}

    def _load_model(self):
        if not self.checkpoint_path.exists():
            print(f"Warning: Checkpoint not found at {self.checkpoint_path}. Running in bypass mode.")
            return None, {"checkpoint": "bypass (no checkpoint)"}

        model = ECCNet().to(self.device)
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        model.eval()

        return model, {"checkpoint": self.checkpoint_path.name}

    # def _load_landmarker(self):
    #     if not self.face_model_path.exists():
    #         raise FileNotFoundError(
    #             f"Face Landmarker model not found: {self.face_model_path}"
    #         )

    #     base_options = python.BaseOptions(
    #         model_asset_path=str(self.face_model_path)
    #     )
    #     options = vision.FaceLandmarkerOptions(
    #         base_options=base_options,
    #         running_mode=vision.RunningMode.IMAGE,
    #         num_faces=1,
    #     )
    #     return vision.FaceLandmarker.create_from_options(options)


    def _load_landmarker(self):
        if not self.face_model_path.exists():
            print(f"Warning: Face Landmarker model not found at {self.face_model_path}. Running without landmarks.")
            return None

        try:
            base_options = python.BaseOptions(
                model_asset_path=str(self.face_model_path)
            )
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
            )
            return vision.FaceLandmarker.create_from_options(options)
        except OSError as exc:
            print(f"Warning: MediaPipe library load failed ({exc}). Running in landmarker bypass mode.")
            return None
    
    def close(self):
        if getattr(self, "landmarker", None) is not None:
            self.landmarker.close()

    @staticmethod
    def _eye_geometry(landmarks, contour_indices, iris_indices, width: int, height: int):
        pts = np.array(
            [
                [landmarks[i].x * width, landmarks[i].y * height]
                for i in contour_indices
            ],
            dtype=np.float32,
        )
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)

        eye_w = max(1.0, float(x_max - x_min))
        eye_h = max(1.0, float(y_max - y_min))

        margin_x = int(eye_w * 0.28)
        margin_y = int(eye_h * 0.65)

        x1 = max(0, int(x_min) - margin_x)
        y1 = max(0, int(y_min) - margin_y)
        x2 = min(width, int(x_max) + margin_x)
        y2 = min(height, int(y_max) + margin_y)

        if x2 <= x1 + 4 or y2 <= y1 + 4:
            return None

        eye_center = pts.mean(axis=0)
        if len(landmarks) > max(iris_indices):
            iris_pts = np.array(
                [
                    [landmarks[i].x * width, landmarks[i].y * height]
                    for i in iris_indices
                ],
                dtype=np.float32,
            )
            iris_center = iris_pts.mean(axis=0)
            iris_radius = float(np.linalg.norm(iris_pts - iris_center, axis=1).mean())
        else:
            iris_center = eye_center.copy()
            iris_radius = eye_w * 0.22

        open_ratio = eye_h / eye_w
        return {
            "box": (x1, y1, x2, y2),
            "contour": pts,
            "eye_center": eye_center,
            "iris_center": iris_center,
            "iris_radius": max(2.0, iris_radius),
            "open_ratio": open_ratio,
        }

    @staticmethod
    def _estimate_yaw_proxy(landmarks) -> float:
        nose_x = landmarks[1].x
        left_x = landmarks[33].x
        right_x = landmarks[263].x
        span = max(1e-5, abs(left_x - right_x))
        center_x = 0.5 * (left_x + right_x)
        return abs(nose_x - center_x) / span

    def _should_gate(self, landmarks, left_geom, right_geom, cfg: InferenceConfig) -> tuple[bool, str]:
        if not cfg.enabled:
            return True, "Bypassed (Off)"

        if not cfg.control_gating:
            return False, "Active"

        if self._estimate_yaw_proxy(landmarks) > 0.38:
            return True, "Gated (Head Pose)"

        ratios = [g["open_ratio"] for g in (left_geom, right_geom) if g is not None]
        if ratios and min(ratios) < 0.14:
            return True, "Gated (Blink)"

        return False, "Active"

    def _correct_eye_patch(
        self,
        bgr_frame: np.ndarray,
        geom: dict,
        eye_key: str,
        cfg: InferenceConfig,
    ) -> np.ndarray | None:
        x1, y1, x2, y2 = geom["box"]
        patch_bgr = bgr_frame[y1:y2, x1:x2]
        if patch_bgr.size == 0:
            return None

        ph, pw = patch_bgr.shape[:2]
        gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
        resized_32x64 = cv2.resize(gray, (64, 32), interpolation=cv2.INTER_AREA)

        is_left = eye_key == "left"
        model_input_u8 = np.fliplr(resized_32x64) if is_left else resized_32x64

        tensor_in = (
            torch.from_numpy(model_input_u8.astype(np.float32) / 255.0)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )
        zero_target = torch.zeros((1, 2), dtype=torch.float32, device=self.device)

        if self.model is None:
            return patch_bgr

        with torch.inference_mode():
            flow, brightness = self.model(tensor_in, zero_target)
            ecc_flow = flow.squeeze(0).cpu().numpy()
            if is_left:
                ecc_flow = ecc_flow[:, :, ::-1].copy()
                ecc_flow[0] = -ecc_flow[0]

            scale_x = 64.0 / max(1.0, float(pw))
            scale_y = 32.0 / max(1.0, float(ph))

            iris_local = np.array([
                (geom["iris_center"][0] - x1) * scale_x,
                (geom["iris_center"][1] - y1) * scale_y,
            ], dtype=np.float32)

            target_local = np.array([
                (geom["eye_center"][0] - x1) * scale_x,
                (geom["eye_center"][1] - y1) * scale_y,
            ], dtype=np.float32)

            eff_strength = float(cfg.strength) if cfg.enabled else 0.0
            delta_local = target_local - iris_local

            # Clear visible horizontal pull toward eye center (similar to earlier visible shift)
            shift_vec = delta_local * eff_strength * 3.2
            if eff_strength > 0 and abs(shift_vec[0]) < 4.5:
                direction = 1.0 if delta_local[0] >= 0 else -1.0
                shift_vec[0] = direction * min(10.0, 5.5 * eff_strength)

            shift_vec[0] = float(np.clip(shift_vec[0], -10.5, 10.5))
            shift_vec[1] = float(np.clip(shift_vec[1], -4.5, 4.5))

            yy32, xx32 = np.mgrid[0:32, 0:64].astype(np.float32)
            sigma_x = max(9.5, geom["iris_radius"] * scale_x * 2.0)
            sigma_y = max(6.5, geom["iris_radius"] * scale_y * 1.75)
            gauss_weight = np.exp(
                -(
                    ((xx32 - iris_local[0]) ** 2) / (2.0 * sigma_x ** 2)
                    + ((yy32 - iris_local[1]) ** 2) / (2.0 * sigma_y ** 2)
                )
            )

            guided_flow = np.zeros((2, 32, 64), dtype=np.float32)
            guided_flow[0] = -shift_vec[0] * gauss_weight
            guided_flow[1] = -shift_vec[1] * gauss_weight

            combined_flow = 0.25 * ecc_flow * eff_strength + guided_flow

            if cfg.temporal_smoothing:
                combined_flow = self.flow_filters[eye_key].update(combined_flow)

            flow_hr_x = cv2.resize(combined_flow[0], (pw, ph), interpolation=cv2.INTER_CUBIC) * (pw / 64.0)
            flow_hr_y = cv2.resize(combined_flow[1], (pw, ph), interpolation=cv2.INTER_CUBIC) * (ph / 32.0)

            bright_np = brightness.squeeze(0).squeeze(0).cpu().numpy()
            if is_left:
                bright_np = np.fliplr(bright_np)
            bright_hr = cv2.resize(bright_np, (pw, ph), interpolation=cv2.INTER_LINEAR)

        grid_y, grid_x = np.mgrid[0:ph, 0:pw].astype(np.float32)
        map_x = np.clip(grid_x + flow_hr_x, 0, pw - 1).astype(np.float32)
        map_y = np.clip(grid_y + flow_hr_y, 0, ph - 1).astype(np.float32)

        warped_bgr = cv2.remap(
            patch_bgr,
            map_x,
            map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

        eye_poly = (geom["contour"] - np.array([x1, y1], dtype=np.float32)).astype(np.int32)
        poly_mask = np.zeros((ph, pw), dtype=np.float32)
        cv2.fillConvexPoly(poly_mask, cv2.convexHull(eye_poly), 0.80)
        poly_mask = cv2.dilate(poly_mask, np.ones((5, 5), np.uint8), iterations=1)
        poly_mask = cv2.GaussianBlur(poly_mask, (7, 7), 1.8)

        clarity_delta = np.clip((bright_hr - 0.5) * 10.0, -4.0, 5.0) * poly_mask
        warped_f = np.clip(warped_bgr.astype(np.float32) + clarity_delta[..., None], 0.0, 255.0)

        alpha_3 = poly_mask[..., None]
        blended = (
            warped_f * alpha_3 + patch_bgr.astype(np.float32) * (1.0 - alpha_3)
        ).astype(np.uint8)
        return blended

    def process_frame(self, bgr_frame: np.ndarray, cfg: InferenceConfig):
        raw_frame = bgr_frame.copy()
        out_frame = bgr_frame.copy()
        if self.landmarker is None:
            status = {
                "face_detected": False,
                "mode_status": "Landmarker Unavailable (Bypass)",
                "fps": 0.0,
                "model": self.checkpoint_info,
            }
            return raw_frame, out_frame, status
        
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detection = self.landmarker.detect(mp_image)

        status = {
            "face_detected": False,
            "mode_status": "Idle" if not cfg.enabled else "Searching",
            "fps": 0.0,
            "model": self.checkpoint_info,
        }

        if detection.face_landmarks:
            status["face_detected"] = True
            landmarks = detection.face_landmarks[0]
            h, w = bgr_frame.shape[:2]

            left_geom = self._eye_geometry(landmarks, LEFT_EYE_CONTOUR, LEFT_IRIS_INDICES, w, h)
            right_geom = self._eye_geometry(landmarks, RIGHT_EYE_CONTOUR, RIGHT_IRIS_INDICES, w, h)

            gated, reason = self._should_gate(landmarks, left_geom, right_geom, cfg)
            status["mode_status"] = reason

            if not gated:
                for key, geom in (("left", left_geom), ("right", right_geom)):
                    if geom is not None:
                        blended_patch = self._correct_eye_patch(bgr_frame, geom, key, cfg)
                        if blended_patch is not None:
                            x1, y1, x2, y2 = geom["box"]
                            out_frame[y1:y2, x1:x2] = blended_patch
            else:
                self.flow_filters["left"].reset()
                self.flow_filters["right"].reset()

            if cfg.show_boxes:
                for geom in (left_geom, right_geom):
                    if geom is not None:
                        x1, y1, x2, y2 = geom["box"]
                        cv2.rectangle(raw_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.rectangle(out_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        else:
            self.flow_filters["left"].reset()
            self.flow_filters["right"].reset()
            status["mode_status"] = "No Face Detected"

        return raw_frame, out_frame, status