import json

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def loadBlenderData(basedir, half_res=True, split="train"):
    with open(f"{basedir}/transforms_{split}.json") as f:
        meta = json.load(f)

    images, poses = [], []
    for frames in meta["frames"]:
        image = imageio.imread(f"{basedir}/{frames['file_path']}.png")
        images.append(image)
        poses.append(np.array(frames["transform_matrix"]))

    """
        Images: Normal Images in RGBA format: N,H,W,4, where N is the number of images, H is the height, W is the width, and 4 represents the RGBA channels.
        Poses: Camera poses corresponding to each image, represented as 4x4 transformation matrices
            - It answers two questions about the camera
                -- Where the camera is
                -- Which direction is the camera pointing to.
    """

    images = np.array(images).astype(np.float32) / 255.0  # N,H,W,4
    poses = np.array(poses).astype(np.float32)  # N,4,4

    # Composite RGBA on white background
    """
        The images are in RGBA format, where the alpha channel (A) represents transparency.
        To composite the RGBA images onto a white background, we can use the following formula:
        Composited RGB = (RGB * Alpha) + (1 - Alpha) * White
        Since the white background has RGB values of (1, 1, 1),

        Formulae for each pixe:
            C_out = C_rgb * alpha + C_background * (1 - alpha) where
            - C_rgb is the original RGB color of the pixel, alpha is the transparency value (ranging from 0 to 1),
            - C_background is the color of the background (which is white in this case, so C_background = 1).

        -- Alpha Channels: image[...,3:]
        -- Color Channels: image[..., :3]

        Read after training
       -  During training, when the NeRF renders a ray that misses the object entirely, the accumulated opacity is near zero.
        - The volume renderer adds rgb + (1 - accumulated_opacity) — which gives white for miss-rays.
        - If you composited onto white during data loading, these miss-rays produce white, matching the ground truth.
        - If you composited onto black, the ground truth background would be black, and you'd set BG_COLOR = 0.0 in config instead.
        - The colors just need to be consistent.
    """
    images = images[..., :3] * images[..., 3:] + (1.0 - images[..., 3:])

    H, W = images.shape[1:3]
    focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])

    if half_res:
        H = H // 2
        W = W // 2
        focal = focal / 2.0

        images = np.stack(
            [
                np.array(Image.fromarray((img * 255).astype(np.uint8)).resize((W, H)))
                / 255.0
                for img in images
            ]
        )

    """
        The output consists of:
        - images: A numpy array of shape (N, H, W, 3)
        - poses: A numpy array of shape (N, 4, 4)
        - focal: A scalar value representing the focal length of the camera
        - H: The height of the images
        - W: The width of the images
    """
    return (
        torch.tensor(images, dtype=torch.float32),
        torch.tensor(poses, dtype=torch.float32),
        focal,
        H,
        W,
    )


# Convert every pixel in one image into a ray (origin + direction).
# O/P: rays_o [H*W, 3], rays_d [H*W, 3].
def rayGeneration(H, W, focal, pose):
    i, j = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )

    # Camera Space Directions
    directions = torch.stack(
        [(j - W * 0.5) / focal, -(i - H * 0.5) / focal, -torch.ones_like(i)], dim=-1
    )

    # Rotate to world space: dirs @ R^T = (R @ dirs^T)^T
    rays_d = torch.sum(directions[..., None, :] * pose[:3, :3], dim=-1)
    rays_o = pose[:3, 3].expand_as(rays_d)

    return rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)  # both [H*W, 3]


def build_ray_dataset(images, poses, focal, H, W):
    all_rays = []
    all_rgbs = []
    for image, pose in zip(images, poses):
        rays_o, rays_d = rayGeneration(H, W, focal, pose)  # H,W,3 | H,W,3
        all_rays.append(torch.cat((rays_o, rays_d), dim=-1))

        rgb = image.reshape(-1, 3)
        all_rgbs.append(rgb)

    """
        all_rays: N [H x W x 6] -> List of tensors
        all_rgbs: N [H x W x 3] -> List of tensors
    """

    # Flatten the rays
    all_rays = torch.cat(
        all_rays, dim=0
    )  # Think of these are individual rays which are concatenated along the batch dimension
    all_rgbs = torch.cat(
        all_rgbs, dim=0
    )  # Think of these are individual RGB values which are concatenated along the batch dimension

    # Select a random permutation.
    perm = torch.randperm(all_rays.shape[0])
    return all_rays[perm], all_rgbs[perm]


def visualize_data(images, H, W):
    base_dir = "./lego_only"
    images, _, focal, H, W = loadBlenderData(base_dir)

    print(f"Loaded {len(images)} images, resolution: {H}x{W}, focal: {focal}")

    n_display = min(10, len(images))
    indices = np.random.choice(len(images), n_display, replace=False)
    display_images = images[indices]

    n_cols = min(5, n_display)
    n_rows = int(np.ceil(n_display / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    if n_display == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    else:
        axes = axes.reshape(n_rows, n_cols)

    idx = 0
    for row in range(n_rows):
        for col in range(n_cols):
            if idx < len(display_images):
                axes[row, col].imshow(display_images[idx])
                axes[row, col].axis("off")
                axes[row, col].set_title(
                    f"Img {indices[idx]}: {H}x{W}, f={focal:.2f}", fontsize=8
                )
                idx += 1
            else:
                axes[row, col].axis("off")

    plt.suptitle(
        f"Blender Data Visualization\n"
        f"Total: {len(images)} images | Resolution: {H}x{W} | Focal: {focal:.2f} | "
        f"Showing {n_display} random",
        fontsize=10,
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    base_dir = "./lego_only"
    images, poses, focal, H, W = loadBlenderData(base_dir)
    print(f"Images: {len(images)}, resolution: {H}x{W}, focal: {focal}")
    print(f"Poses: {len(poses)} || Dimension: {poses.shape}")

    rays, rbgs = buildRayDataset(images, poses, focal, H, W)
    print(f"rays: {rays.shape}, rbgs: {rbgs.shape}")
    visualize_data(images, H, W)
