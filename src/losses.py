
# import torch
# import torch.nn.functional as F


# def correction_loss(corrected_image, target_image):
#     """
#     Lc: Mean squared error between corrected and target images.
#     """
#     if corrected_image.shape != target_image.shape:
#         raise ValueError(
#             "Corrected image and target image must have the same shape."
#         )

#     return F.mse_loss(corrected_image, target_image)


# def reconstruction_loss(reconstructed_image, original_image):
#     """
#     Lr: Mean squared error between reconstructed and original images.
#     """
#     if reconstructed_image.shape != original_image.shape:
#         raise ValueError(
#             "Reconstructed image and original image must have the same shape."
#         )

#     return F.mse_loss(reconstructed_image, original_image)


# def flow_smoothness_loss(vector_field):
#     """
#     Total Variation smoothness loss.

#     vector_field: [B, 2, H, W]
#     """

#     if vector_field.ndim != 4 or vector_field.shape[1] != 2:
#         raise ValueError(
#             "Vector field must have shape [B, 2, H, W]."
#         )

#     dx = (
#         vector_field[:, :, :, 1:]
#         - vector_field[:, :, :, :-1]
#     )

#     dy = (
#         vector_field[:, :, 1:, :]
#         - vector_field[:, :, :-1, :]
#     )

#     return torch.mean(torch.abs(dx)) + torch.mean(torch.abs(dy))



# def total_loss(lc, lr, l_smooth, lambda_smooth=0.01):
#     """
#     Combined correction, reconstruction and
#     flow smoothness objective.
#     """
#     return (
#         0.8 * lc
#         + 0.2 * lr
#         + lambda_smooth * l_smooth
#     )




import torch
import torch.nn.functional as F


def correction_loss(corrected_image, target_image):
    """
    Lc: Mean squared error between corrected and target images.
    """
    if corrected_image.shape != target_image.shape:
        raise ValueError(
            "Corrected image and target image must have the same shape."
        )

    return F.mse_loss(corrected_image, target_image)


def reconstruction_loss(reconstructed_image, original_image):
    """
    Lr: Mean squared error between reconstructed and original images.
    """
    if reconstructed_image.shape != original_image.shape:
        raise ValueError(
            "Reconstructed image and original image must have the same shape."
        )

    return F.mse_loss(reconstructed_image, original_image)


def ssim_loss(pred, target, window_size=7):
    """
    Differentiable Structural Similarity loss.

    Inputs: [B, C, H, W]
    Returns: 1 - mean SSIM.
    """

    if pred.shape != target.shape:
        raise ValueError("Predicted and target images must have same shape.")

    if pred.ndim != 4:
        raise ValueError("Images must have shape [B, C, H, W].")

    if window_size % 2 == 0:
        raise ValueError("window_size must be odd.")

    channels = pred.shape[1]

    kernel = torch.ones(
        channels, 1, window_size, window_size,
        device=pred.device,
        dtype=pred.dtype,
    ) / (window_size ** 2)

    mu_x = F.conv2d(
        pred, kernel, padding=window_size // 2,
        groups=channels
    )

    mu_y = F.conv2d(
        target, kernel, padding=window_size // 2,
        groups=channels
    )

    sigma_x = F.conv2d(
        pred * pred, kernel, padding=window_size // 2,
        groups=channels
    ) - mu_x ** 2

    sigma_y = F.conv2d(
        target * target, kernel, padding=window_size // 2,
        groups=channels
    ) - mu_y ** 2

    sigma_xy = F.conv2d(
        pred * target, kernel, padding=window_size // 2,
        groups=channels
    ) - mu_x * mu_y

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    numerator = (
        (2 * mu_x * mu_y + c1)
        * (2 * sigma_xy + c2)
    )

    denominator = (
        (mu_x ** 2 + mu_y ** 2 + c1)
        * (sigma_x + sigma_y + c2)
    )

    ssim = numerator / (denominator + 1e-8)

    return torch.clamp(1.0 - ssim.mean(), 0.0, 1.0)


def flow_smoothness_loss(vector_field):
    """
    Total Variation smoothness loss.
    vector_field: [B, 2, H, W]
    """

    if vector_field.ndim != 4 or vector_field.shape[1] != 2:
        raise ValueError(
            "Vector field must have shape [B, 2, H, W]."
        )

    dx = (
        vector_field[:, :, :, 1:]
        - vector_field[:, :, :, :-1]
    )

    dy = (
        vector_field[:, :, 1:, :]
        - vector_field[:, :, :-1, :]
    )

    return torch.mean(torch.abs(dx)) + torch.mean(torch.abs(dy))


def total_loss(
    lc,
    lr,
    l_smooth,
    l_bg,
    lambda_smooth=0.01,
    lambda_bg=0.01,
):
    return (
        0.8 * lc
        + 0.2 * lr
        + lambda_smooth * l_smooth
        + lambda_bg * l_bg
    )


def create_eye_mask(
    height=32,
    width=64,
    device="cpu",
    dtype=torch.float32,
    softness=1.5,
):
    """
    Generate a soft elliptical eye-region mask.

    Original preview dimensions: 36 x 60
    Original ellipse:
        center = (30, 19)
        radius = (27, 11)

    Coordinates are scaled to the requested image size.
    """

    scale_x = width / 60.0
    scale_y = height / 36.0

    cx = 30.0 * scale_x
    cy = 19.0 * scale_y

    rx = 27.0 * scale_x
    ry = 11.0 * scale_y

    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )

    distance = torch.sqrt(
        ((x - cx) / rx) ** 2
        + ((y - cy) / ry) ** 2
        + 1e-8
    )

    signed_distance = (1.0 - distance) * min(rx, ry)

    mask = torch.sigmoid(signed_distance / softness)

    return mask.unsqueeze(0).unsqueeze(0)


def eye_weighted_correction_loss(
    corrected_image,
    target_image,
    eye_mask,
    eye_weight=2.0,
):
    """
    Give higher importance to the eye region.
    """

    if corrected_image.shape != target_image.shape:
        raise ValueError("Image shapes must match.")

    if eye_mask.shape[-2:] != corrected_image.shape[-2:]:
        raise ValueError("Eye mask spatial dimensions must match.")

    weights = 1.0 + (eye_weight - 1.0) * eye_mask

    squared_error = (corrected_image - target_image) ** 2

    weights = weights.expand_as(squared_error)

    return (
        (weights * squared_error).sum()
        / weights.sum().clamp_min(1e-8)
    )



def background_flow_loss(vector_field, eye_mask):
    """
    Penalize displacement outside the eye region.

    vector_field: [B, 2, H, W]
    eye_mask:     [1, 1, H, W] or [B, 1, H, W]
    """

    if vector_field.ndim != 4 or vector_field.shape[1] != 2:
        raise ValueError("Invalid vector field shape.")

    if eye_mask.shape[-2:] != vector_field.shape[-2:]:
        raise ValueError("Mask and flow dimensions must match.")

    background_mask = (1.0 - eye_mask).expand_as(vector_field)

    penalty = vector_field.abs() * background_mask

    return (
        penalty.sum()
        / background_mask.sum().clamp_min(1e-8)
    )
