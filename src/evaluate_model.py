
# from pathlib import Path

# import numpy as np
# import torch
# import torch.nn.functional as F
# import matplotlib.pyplot as plt

# from src.ecc_net import ECCNet
# from src.gaze_angles import angles_to_cartesian
# from src.warping import warp_image, apply_brightness_map


# # ==================================================
# # 1. CONFIGURATION
# # ==================================================

# PROJECT_DIR = Path(__file__).resolve().parent.parent

# DATASET_DIR = PROJECT_DIR / "dataset" / "synthetic"
# PROCESSED_DIR = PROJECT_DIR / "dataset" / "processed"
# MODEL_DIR = PROJECT_DIR / "models"
# OUTPUT_DIR = PROJECT_DIR / "outputs" / "evaluation"

# IMAGE_FILE = DATASET_DIR / "dataset_x_img.npy"
# GAZE_FILE = DATASET_DIR / "dataset_y_gaze_angles.npy"
# PAIR_FILE = PROCESSED_DIR / "center_pairs.npy"
# MODEL_FILE = MODEL_DIR / "eccnet_phase3_best.pth"

# DEVICE = torch.device("cpu")
# NUM_SAMPLES = 4
# SEED = 42


# # ==================================================
# # 2. PREPROCESSING
# # ==================================================


# def prepare_images(images):
#     """Convert [B, 1, 36, 60] to [B, 1, 32, 64]."""

#     images = images.float()

#     images = F.interpolate(
#         images,
#         size=(32, 64),
#         mode="bilinear",
#         align_corners=False,
#     )

#     return images


# # ==================================================
# # 3. LOAD TRAINED MODEL
# # ==================================================

# def load_model():
#     if not MODEL_FILE.exists():
#         raise FileNotFoundError(
#             f"Trained model not found: {MODEL_FILE}"
#         )

#     model = ECCNet().to(DEVICE)

#     checkpoint = torch.load(
#         MODEL_FILE,
#         map_location=DEVICE,
#         weights_only=True,
#     )

#     model.load_state_dict(checkpoint["model_state_dict"])
#     model.eval()

#     print(f"Loaded checkpoint: {MODEL_FILE}")
#     print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")

#     return model


# # ==================================================
# # 4. MODEL INFERENCE
# # ==================================================

# def correct_image(model, image, requested_angle):
#     """Return warped image, corrected image and predicted maps."""
#     vector_field, brightness_map = model(
#         image,
#         requested_angle,
#     )

#     warped = warp_image(image, vector_field)

#     corrected = apply_brightness_map(
#         warped,
#         brightness_map,
#     )

#     return warped, corrected, vector_field, brightness_map


# # ==================================================
# # 5. EVALUATION
# # ==================================================

# def main():
#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#     for path in (IMAGE_FILE, GAZE_FILE, PAIR_FILE):
#         if not path.exists():
#             raise FileNotFoundError(
#                 f"Required file not found: {path}"
#             )

#     print("Loading dataset...")

#     images = np.load(IMAGE_FILE, mmap_mode="r")
#     gaze_angles = np.load(GAZE_FILE, mmap_mode="r")
#     pairs = np.load(PAIR_FILE)

#     if images.ndim != 4 or images.shape[-1] != 1:
#         raise ValueError(f"Unexpected image shape: {images.shape}")

#     if gaze_angles.shape != (len(images), 2):
#         raise ValueError(
#             f"Unexpected gaze shape: {gaze_angles.shape}"
#         )

#     if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) == 0:
#         raise ValueError(f"Unexpected pair shape: {pairs.shape}")

#     if pairs.min() < 0 or pairs.max() >= len(images):
#         raise ValueError("Pair index outside dataset bounds.")

#     model = load_model()

#     rng = np.random.default_rng(SEED)
#     sample_count = min(NUM_SAMPLES, len(pairs))

#     selected_rows = rng.choice(
#         len(pairs),
#         size=sample_count,
#         replace=False,
#     )

#     selected_pairs = pairs[selected_rows]

#     titles = [
#         "Original eye",
#         "Center-gaze target",
#         "Warped only",
#         "Warped + brightness",
#     ]

#     figure, axes = plt.subplots(
#         sample_count,
#         4,
#         figsize=(15, 3.5 * sample_count),
#         squeeze=False,
#     )

#     original_mses = []
#     warped_mses = []
#     corrected_mses = []

#     for row, (input_idx, target_idx) in enumerate(selected_pairs):
#         input_idx = int(input_idx)
#         target_idx = int(target_idx)

#         input_array = np.array(
#             images[input_idx],
#             dtype=np.float32,
#             copy=True,
#         )

#         target_array = np.array(
#             images[target_idx],
#             dtype=np.float32,
#             copy=True,
#         )

#         original = torch.from_numpy(
#             input_array
#         ).permute(2, 0, 1).unsqueeze(0)

#         target = torch.from_numpy(
#             target_array
#         ).permute(2, 0, 1).unsqueeze(0)

#         original = prepare_images(original).to(DEVICE)
#         target = prepare_images(target).to(DEVICE)

#         input_angle = torch.from_numpy(
#             np.array(
#                 gaze_angles[input_idx],
#                 dtype=np.float32,
#                 copy=True,
#             )
#         ).unsqueeze(0).to(DEVICE)

#         # Request center gaze.
#         center_request = torch.zeros_like(
#             angles_to_cartesian(input_angle)
#         )

#         with torch.no_grad():
#             warped, corrected, vector_field, brightness_map = (
#                 correct_image(
#                     model,
#                     original,
#                     center_request,
#                 )
#             )

#         # Pixel-wise MSE against the center-gaze target.
#         original_mse = F.mse_loss(
#             original, target
#         ).item()

#         warped_mse = F.mse_loss(
#             warped, target
#         ).item()

#         corrected_mse = F.mse_loss(
#             corrected, target
#         ).item()

#         original_mses.append(original_mse)
#         warped_mses.append(warped_mse)
#         corrected_mses.append(corrected_mse)

#         gaze_degrees = np.degrees(
#             gaze_angles[input_idx]
#         )

#         print(f"\nSample {row + 1}")
#         print(
#             f"Input gaze (degrees): "
#             f"{np.round(gaze_degrees, 2)}"
#         )
#         print(
#             f"Vector field min/max: "
#             f"{vector_field.min().item():.4f}, "
#             f"{vector_field.max().item():.4f}"
#         )
#         print(
#             f"Vector field mean abs: "
#             f"{vector_field.abs().mean().item():.4f}"
#         )
#         # Separate horizontal and vertical displacement
#         dx = vector_field[:, 0:1]
#         dy = vector_field[:, 1:2]

#         flow_magnitude = torch.sqrt(dx**2 + dy**2)

#         print(
#             f"Horizontal flow mean: {dx.mean().item():.4f}"
#         )
#         print(
#             f"Vertical flow mean: {dy.mean().item():.4f}"
#         )
#         print(
#             f"Flow magnitude mean: "
#             f"{flow_magnitude.mean().item():.4f}"
#         )
#         print(
#             f"Flow magnitude max: "
#             f"{flow_magnitude.max().item():.4f}"
#         )

#         print(
#             f"Brightness residual mean: "
#             f"{((brightness_map - 0.5) * 0.4).mean().item():.4f}"
#         )

#         print(
#             f"Brightness min/max/mean: "
#             f"{brightness_map.min().item():.4f}, "
#             f"{brightness_map.max().item():.4f}, "
#             f"{brightness_map.mean().item():.4f}"
#         )
#         print(f"Original vs target MSE: {original_mse:.6f}")
#         print(f"Warped vs target MSE:   {warped_mse:.6f}")
#         print(f"Corrected vs target MSE:{corrected_mse:.6f}")

#         display_images = [
#             original[0, 0].cpu().numpy(),
#             target[0, 0].cpu().numpy(),
#             warped[0, 0].cpu().numpy(),
#             corrected[0, 0].cpu().numpy(),
#         ]

#         for col, display_image in enumerate(display_images):
#             axes[row, col].imshow(
#                 np.clip(display_image, 0, 1),
#                 cmap="gray",
#                 vmin=0,
#                 vmax=1,
#             )

#             axes[row, col].axis("off")

#             if row == 0:
#                 axes[row, col].set_title(titles[col])

#         axes[row, 0].set_ylabel(
#             f"Sample {row + 1}\n"
#             f"Gaze: {gaze_degrees[0]:.1f}, "
#             f"{gaze_degrees[1]:.1f} deg",
#             fontsize=9,
#         )

#     figure.suptitle(
#         "ECC-Net: Original, Target, Warped and Corrected",
#         fontsize=14,
#     )

#     figure.tight_layout(rect=[0, 0, 1, 0.97])

#     output_file = (
#         OUTPUT_DIR / "eccnet_full_diagnostic.png"
#     )

#     figure.savefig(
#         output_file,
#         dpi=150,
#         bbox_inches="tight",
#     )

#     plt.show()
#     plt.close(figure)

#     print("\n========== MEAN MSE SUMMARY ==========")
#     print(f"Original vs target:  {np.mean(original_mses):.6f}")
#     print(f"Warped vs target:    {np.mean(warped_mses):.6f}")
#     print(f"Corrected vs target: {np.mean(corrected_mses):.6f}")

#     print("\nEvaluation complete.")
#     print(f"Saved image: {output_file}")


# if __name__ == "__main__":
#     main()



from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from src.ecc_net import ECCNet
from src.gaze_angles import angles_to_cartesian
from src.warping import warp_image, apply_brightness_map
from src.losses import ssim_loss


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset" / "synthetic"
PROCESSED_DIR = PROJECT_DIR / "dataset" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "evaluation"

IMAGE_FILE = DATASET_DIR / "dataset_x_img.npy"
GAZE_FILE = DATASET_DIR / "dataset_y_gaze_angles.npy"
PAIR_FILE = PROCESSED_DIR / "center_pairs.npy"
MODEL_FILE = MODEL_DIR / "eccnet_phase3_latest.pth"

DEVICE = torch.device("cpu")
NUM_SAMPLES = 4
SEED = 42
VALIDATION_RATIO = 0.10


# ==================================================
# 2. PREPROCESSING
# ==================================================

def prepare_images(images):
    """Convert [B, 1, 36, 60] to [B, 1, 32, 64]."""

    images = images.float()

    return F.interpolate(
        images,
        size=(32, 64),
        mode="bilinear",
        align_corners=False,
    )


# ==================================================
# 3. METRIC FUNCTIONS
# ==================================================

def calculate_psnr(prediction, target):
    """Calculate PSNR for images with range [0, 1]."""

    mse = F.mse_loss(prediction, target)

    if mse.item() == 0:
        return float("inf")

    return (10 * torch.log10(1.0 / mse)).item()


def calculate_ssim(prediction, target):
    """Convert the existing SSIM loss into an SSIM score."""

    with torch.no_grad():
        score = 1.0 - ssim_loss(prediction, target)

    return score.item()


def calculate_flow_metrics(vector_field):
    """Calculate flow magnitude and total variation smoothness."""

    dx = vector_field[:, 0:1]
    dy = vector_field[:, 1:2]

    magnitude = torch.sqrt(dx.square() + dy.square())

    horizontal_smoothness = (
        vector_field[:, :, :, 1:] -
        vector_field[:, :, :, :-1]
    ).abs().mean()

    vertical_smoothness = (
        vector_field[:, :, 1:, :] -
        vector_field[:, :, :-1, :]
    ).abs().mean()

    smoothness = (
        horizontal_smoothness + vertical_smoothness
    ) / 2.0

    return (
        magnitude.mean().item(),
        magnitude.max().item(),
        smoothness.item(),
    )


# ==================================================
# 4. LOAD TRAINED MODEL
# ==================================================

def load_model():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_FILE}"
        )

    model = ECCNet().to(DEVICE)

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint: {MODEL_FILE}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")

    return model


# ==================================================
# 5. MODEL INFERENCE
# ==================================================

def correct_image(model, image, requested_angle):

    vector_field, brightness_map = model(
        image,
        requested_angle,
    )

    warped = warp_image(image, vector_field)

    corrected = apply_brightness_map(
        warped,
        brightness_map,
    )

    return warped, corrected, vector_field, brightness_map


def evaluate_all_validation_pairs(model, images, gaze_angles, validation_pairs):
    """
    Calculate metrics on every validation pair.
    Uses small batches to avoid excessive RAM usage.
    """

    batch_size = 8

    metrics = {
        "original_mse": [],
        "warped_mse": [],
        "corrected_mse": [],
        "original_psnr": [],
        "warped_psnr": [],
        "corrected_psnr": [],
        "corrected_ssim": [],
        "flow_magnitude": [],
        "flow_smoothness": [],
    }

    model.eval()

    with torch.no_grad():
        for start in range(0, len(validation_pairs), batch_size):

            batch_pairs = validation_pairs[start:start + batch_size]

            input_indices = batch_pairs[:, 0].astype(np.int64)
            target_indices = batch_pairs[:, 1].astype(np.int64)

            input_array = np.array(
                images[input_indices], dtype=np.float32, copy=True
            )
            target_array = np.array(
                images[target_indices], dtype=np.float32, copy=True
            )

            original = torch.from_numpy(input_array).permute(0, 3, 1, 2)
            target = torch.from_numpy(target_array).permute(0, 3, 1, 2)

            original = prepare_images(original).to(DEVICE)
            target = prepare_images(target).to(DEVICE)

            input_angle = torch.from_numpy(
                np.array(gaze_angles[input_indices], dtype=np.float32, copy=True)
            ).to(DEVICE)

            center_request = torch.zeros_like(
                angles_to_cartesian(input_angle)
            )

            warped, corrected, vector_field, brightness_map = correct_image(
                model, original, center_request
            )

            # Calculate metrics separately for every image.
            for i in range(original.shape[0]):

                original_i = original[i:i + 1]
                target_i = target[i:i + 1]
                warped_i = warped[i:i + 1]
                corrected_i = corrected[i:i + 1]
                flow_i = vector_field[i:i + 1]

                metrics["original_mse"].append(
                    F.mse_loss(original_i, target_i).item()
                )
                metrics["warped_mse"].append(
                    F.mse_loss(warped_i, target_i).item()
                )
                metrics["corrected_mse"].append(
                    F.mse_loss(corrected_i, target_i).item()
                )

                metrics["original_psnr"].append(
                    calculate_psnr(original_i, target_i)
                )
                metrics["warped_psnr"].append(
                    calculate_psnr(warped_i, target_i)
                )
                metrics["corrected_psnr"].append(
                    calculate_psnr(corrected_i, target_i)
                )

                metrics["corrected_ssim"].append(
                    calculate_ssim(corrected_i, target_i)
                )

                flow_mean, flow_max, flow_smoothness = (
                    calculate_flow_metrics(flow_i)
                )

                metrics["flow_magnitude"].append(flow_mean)
                metrics["flow_smoothness"].append(flow_smoothness)

    return {
        key: float(np.mean(values))
        for key, values in metrics.items()
    }


# ==================================================
# 6. EVALUATION
# ==================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in (IMAGE_FILE, GAZE_FILE, PAIR_FILE):
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    print("Loading dataset...")

    images = np.load(IMAGE_FILE, mmap_mode="r")
    gaze_angles = np.load(GAZE_FILE, mmap_mode="r")
    pairs = np.load(PAIR_FILE)

    if images.ndim != 4 or images.shape[-1] != 1:
        raise ValueError(f"Unexpected image shape: {images.shape}")

    if gaze_angles.shape != (len(images), 2):
        raise ValueError(
            f"Unexpected gaze shape: {gaze_angles.shape}"
        )

    if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) == 0:
        raise ValueError(f"Unexpected pair shape: {pairs.shape}")

    if pairs.min() < 0 or pairs.max() >= len(images):
        raise ValueError("Pair index outside dataset bounds.")

        # Same group-aware split used in train.py
    group_ids = np.unique(pairs[:, 1])

    rng = np.random.default_rng(SEED)
    rng.shuffle(group_ids)

    validation_count = max(
        1, int(len(group_ids) * VALIDATION_RATIO)
    )

    validation_groups = group_ids[:validation_count]

    validation_pairs = pairs[
        np.isin(pairs[:, 1], validation_groups)
    ]

    if len(validation_pairs) == 0:
        raise RuntimeError("Validation split is empty.")

    print(f"Validation pairs: {len(validation_pairs)}")
    print(f"Validation groups: {len(validation_groups)}")

    model = load_model()

    # Evaluate the complete validation dataset.
    print("\nEvaluating all validation pairs...")

    full_metrics = evaluate_all_validation_pairs(
        model,
        images,
        gaze_angles,
        validation_pairs,
    )

    print(f"Evaluated validation pairs: {len(validation_pairs)}")

    sample_count = min(NUM_SAMPLES, len(validation_pairs))

    selected_rows = rng.choice(
        len(validation_pairs),
        size=sample_count,
        replace=False,
    )

    selected_pairs = validation_pairs[selected_rows]

    titles = [
        "Original eye",
        "Center-gaze target",
        "Warped only",
        "Warped + brightness",
    ]

    figure, axes = plt.subplots(
        sample_count,
        4,
        figsize=(15, 3.5 * sample_count),
        squeeze=False,
    )

    # Metric storage
    original_mses = []
    warped_mses = []
    corrected_mses = []

    original_psnrs = []
    warped_psnrs = []
    corrected_psnrs = []

    corrected_ssims = []

    flow_magnitudes = []
    flow_smoothness_values = []

    for row, (input_idx, target_idx) in enumerate(selected_pairs):

        input_idx = int(input_idx)
        target_idx = int(target_idx)

        input_array = np.array(
            images[input_idx],
            dtype=np.float32,
            copy=True,
        )

        target_array = np.array(
            images[target_idx],
            dtype=np.float32,
            copy=True,
        )

        original = torch.from_numpy(
            input_array
        ).permute(2, 0, 1).unsqueeze(0)

        target = torch.from_numpy(
            target_array
        ).permute(2, 0, 1).unsqueeze(0)

        original = prepare_images(original).to(DEVICE)
        target = prepare_images(target).to(DEVICE)

        input_angle = torch.from_numpy(
            np.array(
                gaze_angles[input_idx],
                dtype=np.float32,
                copy=True,
            )
        ).unsqueeze(0).to(DEVICE)

        # Request center gaze.
        center_request = torch.zeros_like(
            angles_to_cartesian(input_angle)
        )

        with torch.no_grad():
            warped, corrected, vector_field, brightness_map = (
                correct_image(
                    model,
                    original,
                    center_request,
                )
            )

        # MSE
        original_mse = F.mse_loss(original, target).item()
        warped_mse = F.mse_loss(warped, target).item()
        corrected_mse = F.mse_loss(corrected, target).item()

        original_mses.append(original_mse)
        warped_mses.append(warped_mse)
        corrected_mses.append(corrected_mse)

        # PSNR
        original_psnr = calculate_psnr(original, target)
        warped_psnr = calculate_psnr(warped, target)
        corrected_psnr = calculate_psnr(corrected, target)

        original_psnrs.append(original_psnr)
        warped_psnrs.append(warped_psnr)
        corrected_psnrs.append(corrected_psnr)

        # SSIM
        corrected_ssim = calculate_ssim(corrected, target)
        corrected_ssims.append(corrected_ssim)

        # Flow metrics
        flow_mean, flow_max, flow_smoothness = (
            calculate_flow_metrics(vector_field)
        )

        flow_magnitudes.append(flow_mean)
        flow_smoothness_values.append(flow_smoothness)

        gaze_degrees = np.degrees(gaze_angles[input_idx])

        print(f"\nSample {row + 1}")
        print(f"Input gaze (degrees): {np.round(gaze_degrees, 2)}")

        print(f"Original MSE:  {original_mse:.6f}")
        print(f"Warped MSE:    {warped_mse:.6f}")
        print(f"Corrected MSE: {corrected_mse:.6f}")

        print(f"Original PSNR:  {original_psnr:.4f} dB")
        print(f"Warped PSNR:    {warped_psnr:.4f} dB")
        print(f"Corrected PSNR: {corrected_psnr:.4f} dB")

        print(f"Corrected SSIM: {corrected_ssim:.4f}")
        print(f"Flow magnitude mean: {flow_mean:.6f}")
        print(f"Flow magnitude max: {flow_max:.6f}")
        print(f"Flow smoothness: {flow_smoothness:.6f}")

        print(
            f"Brightness residual mean: "
            f"{((brightness_map - 0.5) * 0.4).mean().item():.6f}"
        )

        print(
            f"Brightness min/max/mean: "
            f"{brightness_map.min().item():.4f}, "
            f"{brightness_map.max().item():.4f}, "
            f"{brightness_map.mean().item():.4f}"
        )

        display_images = [
            original[0, 0].cpu().numpy(),
            target[0, 0].cpu().numpy(),
            warped[0, 0].cpu().numpy(),
            corrected[0, 0].cpu().numpy(),
        ]

        for col, display_image in enumerate(display_images):

            axes[row, col].imshow(
                np.clip(display_image, 0, 1),
                cmap="gray",
                vmin=0,
                vmax=1,
            )

            axes[row, col].axis("off")

            if row == 0:
                axes[row, col].set_title(titles[col])

        axes[row, 0].set_ylabel(
            f"Sample {row + 1}\n"
            f"Gaze: {gaze_degrees[0]:.1f}, "
            f"{gaze_degrees[1]:.1f} deg",
            fontsize=9,
        )

    figure.suptitle(
        "ECC-Net: Original, Target, Warped and Corrected",
        fontsize=14,
    )

    figure.tight_layout(rect=[0, 0, 1, 0.97])

    output_file = OUTPUT_DIR / "eccnet_full_diagnostic.png"

    figure.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(figure)

    # ==================================================
    # 7. METRIC SUMMARY
    # ==================================================

    
    print("\n========== FULL VALIDATION METRIC SUMMARY ==========")

    print("\nMSE")
    print(f"Original:  {full_metrics['original_mse']:.6f}")
    print(f"Warped:    {full_metrics['warped_mse']:.6f}")
    print(f"Corrected: {full_metrics['corrected_mse']:.6f}")

    print("\nPSNR")
    print(f"Original:  {full_metrics['original_psnr']:.4f} dB")
    print(f"Warped:    {full_metrics['warped_psnr']:.4f} dB")
    print(f"Corrected: {full_metrics['corrected_psnr']:.4f} dB")

    print("\nSSIM")
    print(f"Corrected: {full_metrics['corrected_ssim']:.4f}")

    print("\nFLOW")
    print(f"Mean magnitude: {full_metrics['flow_magnitude']:.6f}")
    print(f"Mean smoothness: {full_metrics['flow_smoothness']:.6f}")

    print("\nEvaluation complete.")
    print(f"Saved image: {output_file}")


if __name__ == "__main__":
    main()
