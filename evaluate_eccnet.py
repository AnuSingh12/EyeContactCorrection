
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.ecc_net import ECCNet
from src.warping import warp_image, apply_brightness_map


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_FILE = PROJECT_DIR / "dataset" / "synthetic" / "dataset_x_img.npy"
PAIR_FILE = PROJECT_DIR / "dataset" / "processed" / "center_pairs.npy"
BEST_MODEL = PROJECT_DIR / "models" / "eccnet_phase3_best.pth"

OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")
SEED = 42
NUM_IMAGES = 8


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

def prepare_images(images):
    return F.interpolate(
        images.float(),
        size=(32, 64),
        mode="bilinear",
        align_corners=False,
    )


def tensor_to_image(tensor):
    image = tensor.detach().cpu().squeeze().numpy()
    image = np.clip(image, 0, 1)
    image = (image * 255).astype(np.uint8)
    return cv2.resize(
        image,
        (256, 128),
        interpolation=cv2.INTER_CUBIC,
    )


# ==========================================
# 3. VALIDATION DATA SPLIT
# ==========================================

def get_validation_pairs(pairs):

    group_ids = np.unique(pairs[:, 1])

    rng = np.random.default_rng(SEED)
    rng.shuffle(group_ids)

    validation_count = max(
        1, int(len(group_ids) * 0.10)
    )

    validation_groups = group_ids[:validation_count]

    validation_pairs = pairs[
        np.isin(pairs[:, 1], validation_groups)
    ]

    return validation_pairs


# ==========================================
# 4. MAIN EVALUATION
# ==========================================

def main():

    print("Loading dataset...")

    images = np.load(IMAGE_FILE, mmap_mode="r")
    pairs = np.load(PAIR_FILE)

    validation_pairs = get_validation_pairs(pairs)

    print("Validation samples:", len(validation_pairs))

    print("\nLoading best ECC-Net model...")

    model = ECCNet().to(DEVICE)

    checkpoint = torch.load(
        BEST_MODEL,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Best checkpoint epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_validation_loss"])

    comparison_rows = []

    print("\nGenerating corrected eye images...")

    with torch.no_grad():

        for i in range(min(NUM_IMAGES, len(validation_pairs))):

            input_idx, target_idx = map(
                int, validation_pairs[i]
            )

            input_image = np.array(
                images[input_idx],
                dtype=np.float32,
                copy=True,
            )

            target_image = np.array(
                images[target_idx],
                dtype=np.float32,
                copy=True,
            )

            input_tensor = torch.from_numpy(
                input_image
            ).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

            target_tensor = torch.from_numpy(
                target_image
            ).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

            input_tensor = prepare_images(input_tensor)
            target_tensor = prepare_images(target_tensor)

            # Request center gaze
            center_request = torch.zeros(
                (1, 2), dtype=torch.float32, device=DEVICE
            )

            # ECC-Net prediction
            vector_field, brightness_map = model(
                input_tensor, center_request
            )

            warped = warp_image(
                input_tensor, vector_field
            )

            corrected = apply_brightness_map(
                warped, brightness_map
            )

            # Convert images for comparison
            original_display = tensor_to_image(input_tensor)
            target_display = tensor_to_image(target_tensor)
            corrected_display = tensor_to_image(corrected)

            panels = []

            for label, image in [
                ("Original Input", original_display),
                ("Center Target", target_display),
                ("ECC-Net Output", corrected_display),
            ]:

                panel = cv2.cvtColor(
                    image, cv2.COLOR_GRAY2BGR
                )

                header = np.full(
                    (30, 256, 3), 255, dtype=np.uint8
                )

                cv2.putText(
                    header,
                    label,
                    (8, 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 0),
                    1,
                )

                panels.append(
                    np.vstack([header, panel])
                )

            comparison_rows.append(np.hstack(panels))

            print(f"Image {i + 1}/{min(NUM_IMAGES, len(validation_pairs))} generated.")

    if not comparison_rows:
        raise RuntimeError("No validation images available.")

    comparison = np.vstack(comparison_rows)

    output_path = OUTPUT_DIR / "eccnet_epoch7_comparison.png"

    cv2.imwrite(str(output_path), comparison)

    print("\nEvaluation completed.")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Comparison saved at:")
    print(output_path)


if __name__ == "__main__":
    main()
