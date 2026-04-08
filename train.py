import torch
import torch.nn.functional as F
import tqdm as tqdm
from torch.optim import Adam

from config import config
from data import build_ray_dataset, loadBlenderData
from model import NeRF, PositionalEncoding
from render import render_rays

DATA_DIR = config["DATA_DIR"]
N_ITERS = config["N_ITERS"]
BATCH_SIZE = config["BATCH_SIZE"]
device = config["device"]
HALF_RES = config["HALF_RES"]

# ONCE at startup:
imgs, poses, H, W, focal = loadBlenderData(DATA_DIR, HALF_RES, "train")
all_rays, all_rgbs = build_ray_dataset(imgs, poses, H, W, focal)
all_rays = all_rays.to(device)  # [16M, 6] → GPU
all_rgbs = all_rgbs.to(device)  # [16M, 3] → GPU
model = NeRF().to(device)
pos_enc = PositionalEncoding(10).to(device)
dir_enc = PositionalEncoding(4).to(device)
optimizer = Adam(model.parameters(), lr=5e-4)

# REPEATED 50,000 times:
for step in tqdm.tqdm(range(N_ITERS)):
    idx = torch.randint(0, len(all_rays), (BATCH_SIZE,))  # random indices
    batch_rays = all_rays[idx]  # [4096, 6]
    batch_rgbs = all_rgbs[idx]  # [4096, 3]
    rays_o = batch_rays[:, :3]  # [4096, 3] origins
    rays_d = batch_rays[:, 3:6]  # [4096, 3] directions
    result = render_rays(model, pos_enc, dir_enc, rays_o, rays_d)
    # Loss: MSE between predicted and ground truth pixel colors
    loss = F.mse_loss(result["rgb_fine"], batch_rgbs)

    if "rgb_coarse" in result:  # add coarse loss too
        loss += F.mse_loss(result["rgb_coarse"], batch_rgbs)

    optimizer.zero_grad()
    loss.backward()  # gradients flow through EVERYTHING
    optimizer.step()
