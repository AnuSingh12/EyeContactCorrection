from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.ecc_net import ECCNet
from src.warping import warp_image, apply_brightness_map

PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_FILE = PROJECT_DIR / "dataset" / "synthetic" / "dataset_x_img.npy"
GAZE_FILE = PROJECT_DIR / "dataset" / "synthetic" / "dataset_y_gaze_angles.npy"
PAIR_FILE = PROJECT_DIR / "dataset" / "processed" / "center_pairs.npy"
CKPT_FILE = PROJECT_DIR / "models" / "eccnet_phase3_best.pth"
OUT_IMG = PROJECT_DIR / "outputs" / "evaluation" / "gaze_shift_diagnostic.png"


def to_32x64(img_hw1: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(img_hw1.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    return F.interpolate(t, size=(32, 64), mode="bilinear", align_corners=False)


def main():
    OUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    images = np.load(IMAGE_FILE, mmap_mode="r")
    gazes = np.load(GAZE_FILE, mmap_mode="r")
    pairs = np.load(PAIR_FILE)

    model = ECCNet()
    ckpt = torch.load(CKPT_FILE, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    # Pick 6 pairs with large non-center gaze angles so shift is easiest to spot
    angles_deg = np.degrees(gazes[pairs[:, 0]])
    magnitudes = np.linalg.norm(angles_deg, axis=1)
    top_indices = np.argsort(-magnitudes)[:6]

    rows = []
    orig_mses, warp_mses, corr_mses = [], [], []
    flow_mags = []

    with torch.inference_mode():
        for idx in top_indices:
            in_i, tgt_i = map(int, pairs[idx])
            orig = to_32x64(np.array(images[in_i], copy=True))
            tgt = to_32x64(np.array(images[tgt_i], copy=True))
            zero_angle = torch.zeros((1, 2), dtype=torch.float32)

            flow, bright = model(orig, zero_angle)
            warped = warp_image(orig, flow)
            corr = apply_brightness_map(warped, bright)

            m_orig = F.mse_loss(orig, tgt).item()
            m_warp = F.mse_loss(warped, tgt).item()
            m_corr = F.mse_loss(corr, tgt).item()
            f_mag = torch.sqrt(flow[:, 0] ** 2 + flow[:, 1] ** 2).mean().item()

            orig_mses.append(m_orig)
            warp_mses.append(m_warp)
            corr_mses.append(m_corr)
            flow_mags.append(f_mag)

            g_deg = np.round(np.degrees(gazes[in_i]), 1)
            dx_mean = flow[:, 0].mean().item()
            dy_mean = flow[:, 1].mean().item()
            print(
                f"Pair ({in_i}->{tgt_i}) | Gaze={g_deg} deg | "
                f"FlowMag={f_mag:.4f} (dx={dx_mean:+.4f}, dy={dy_mean:+.4f}) | "
                f"MSE: orig={m_orig:.5f} -> warp={m_warp:.5f} -> corr={m_corr:.5f}"
            )

            def to_u8_panel(t, label):
                arr = np.clip(t.squeeze().numpy() * 255.0, 0, 255).astype(np.uint8)
                up = cv2.resize(arr, (256, 128), interpolation=cv2.INTER_NEAREST)
                bgr = cv2.cvtColor(up, cv2.COLOR_GRAY2BGR)
                cv2.putText(bgr, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                return bgr

            row_img = np.hstack([
                to_u8_panel(orig, f"Orig ({g_deg[0]},{g_deg[1]})"),
                to_u8_panel(warped, "Warped Only"),
                to_u8_panel(corr, "Warped+Bright"),
                to_u8_panel(tgt, "Center Target"),
            ])
            rows.append(row_img)

    grid = np.vstack(rows)
    cv2.imwrite(str(OUT_IMG), grid)

    print("\n--- Summary ---")
    print(f"Avg Flow Magnitude : {np.mean(flow_mags):.4f}")
    print(f"Avg MSE Original   : {np.mean(orig_mses):.6f}")
    print(f"Avg MSE Warped Only: {np.mean(warp_mses):.6f}")
    print(f"Avg MSE Corrected  : {np.mean(corr_mses):.6f}")
    print(f"Saved diagnostic grid: {OUT_IMG}")


if __name__ == "__main__":
    main()