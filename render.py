import torch
import torch.nn as nn
import torch.nn.functional as F

# Place n points along each ray.
"""
    Place N sample points along each ray.
    - Inputs: rays_o [B,3], rays_d [B,3], near (float), far (float), N_samples (int).
    - Outputs: pts [B, N_samples, 3], t_vals [B, N_samples].
    - Algorithm: Divide [near, far] into N_samples equal bins. Within each bin, pick one random point. Compute 3D position: pts = origin + t × direction.
"""


def sample_stratified(rays_o, rays_d, near, far, num_samples, perturb=True):
    """
    rays_o: [N_rays, 3], rays_d: [N_rays, 3]
    Returns: pts [N_rays, N_samples, 3], t_vals [N_rays, N_samples]
    """
    t_vals = torch.linspace(near, far, num_samples, device=rays_o.device)  # [N_samples]
    t_vals = t_vals.expand(rays_o.shape[0], num_samples)

    if perturb:
        mids = 0.5 * (t_vals[..., 1:] + t_vals[..., :-1])
        upper = torch.cat([mids, t_vals[..., -1:]], dim=-1)
        lower = torch.cat([t_vals[..., :1], mids], dim=-1)
        t_rand = torch.rand_like(t_vals)
        t_vals = lower + (upper - lower) * t_rand

    # pts = o + t * d
    pts = rays_o[:, None, :] + t_vals[:, :, None] * rays_d[:, None, :]
    return pts, t_vals


def volume_render(sigma, color, t_vals, rays_d, white_bg=True):
    """
    alpha_i = 1 - exp(-sigma_i * delta_i) alpha_j) for j < i T_i = cumulative product of (1 -
    C = sum of T_i * alpha_i * c_i

    sigma: [N_rays, N_samples]
    color: [N_rays, N_samples, 3]
    t_vals: [N_rays, N_samples]
    rays_d: [N_rays, 3]
    Returns: rgb [N_rays, 3], depth [N_rays], weights [N_rays, N_samples]
    """
    dists = t_vals[..., 1:] - t_vals[..., :-1]
    dists = torch.cat([dists, torch.full_like(dists[..., :1], 1e10)], -1)
    dists = dists * rays_d.norm(dim=-1, keepdim=True)
    alpha = 1.0 - torch.exp(-sigma * dists)
    T = torch.cumprod(
        torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], -1), -1
    )[..., :-1]
    weights = T * alpha
    rgb = (weights[..., None] * color).sum(-2)
    depth = (weights * t_vals).sum(-1)
    acc = weights.sum(-1)

    if white_bg:
        rgb = rgb + (1.0 - acc[..., None])

    return rgb, depth, weights, acc


def render_rays(
    model,
    pos_enc,
    dir_enc,
    rays_o,
    rays_d,
    near=2.0,
    far=6.0,
    N_coarse=64,
    N_fine=64,
    perturb=True,
    white_bg=True,
):
    """
    Full rendering pipeline for a batch of rays.

    Called by: train.py (training step), utils.py (render_full_image).
    Inputs:
        model:    NeRF module
        pos_enc:  PositionalEncoding(L=10)
        dir_enc:  PositionalEncoding(L=4)
        rays_o:   [B, 3]   ray origins
        rays_d:   [B, 3]   ray directions
    Outputs:
        dict with keys:
            rgb_coarse:  [B, 3]
            rgb_fine:    [B, 3]       (if N_fine > 0)
            weights_coarse: [B, N_coarse]
            weights_fine:   [B, N_coarse + N_fine]  (if N_fine > 0)
            depth_coarse: [B]
            depth_fine:   [B]         (if N_fine > 0)
    """
    B = rays_o.shape[0]

    # Normalize directions for the direction encoder
    dirs_norm = rays_d / rays_d.norm(dim=-1, keepdim=True)  # [B, 3]

    # ── COARSE PASS ─────────────────────────────────────────────
    pts_c, t_c = sample_stratified(rays_o, rays_d, near, far, N_coarse, perturb)
    # pts_c: [B, N_coarse, 3],  t_c: [B, N_coarse]

    # Expand directions to match sample points
    dirs_c = dirs_norm[:, None, :].expand_as(pts_c)  # [B, N_coarse, 3]

    # Flatten for MLP: [B * N_coarse, dim]
    pts_flat = pts_c.reshape(-1, 3)  # [B*64, 3]
    dirs_flat = dirs_c.reshape(-1, 3)  # [B*64, 3]

    # Encode
    pts_encoded = pos_enc(pts_flat)  # [B*64, 63]
    dirs_encoded = dir_enc(dirs_flat)  # [B*64, 27]

    # MLP forward
    sigma_c, color_c = model(pts_encoded, dirs_encoded)  # [B*64], [B*64, 3]

    # Reshape back to per-ray
    sigma_c = sigma_c.reshape(B, N_coarse)  # [B, 64]
    color_c = color_c.reshape(B, N_coarse, 3)  # [B, 64, 3]

    # Volume render
    rgb_c, depth_c, weights_c, acc_c = volume_render(sigma_c, color_c, t_c, rays_d)

    result = {
        "rgb_coarse": rgb_c,
        "depth_coarse": depth_c,
        "weights_coarse": weights_c,
        "acc_coarse": acc_c,
    }

    # ── FINE PASS (hierarchical) ────────────────────────────────
    if N_fine > 0:
        pts_f, t_f = sample_hierarchical(
            rays_o, rays_d, t_c, weights_c.detach(), N_fine
        )
        # pts_f: [B, N_coarse+N_fine, 3],  t_f: [B, N_coarse+N_fine]
        N_total = N_coarse + N_fine

        dirs_f = dirs_norm[:, None, :].expand_as(pts_f)  # [B, N_total, 3]

        # Flatten, encode, forward
        sigma_f, color_f = model(
            pos_enc(pts_f.reshape(-1, 3)),
            dir_enc(dirs_f.reshape(-1, 3)),
        )

        sigma_f = sigma_f.reshape(B, N_total)
        color_f = color_f.reshape(B, N_total, 3)

        rgb_f, depth_f, weights_f, acc_f = volume_render(sigma_f, color_f, t_f, rays_d)

        result["rgb_fine"] = rgb_f
        result["depth_fine"] = depth_f
        result["weights_fine"] = weights_f
        result["acc_fine"] = acc_f

    return result


def sample_hierarchical(rays_o, rays_d, t_vals, weights, N_fine):
    """
    Importance sampling: concentrate fine samples where coarse density is high.

    Called by: render_rays() after the coarse pass.
    Inputs:
        rays_o:  [B, 3]
        rays_d:  [B, 3]
        t_vals:  [B, N_coarse]       coarse sample positions
        weights: [B, N_coarse]       coarse rendering weights
        N_fine:  int                  number of additional samples
    Outputs:
        pts_combined:  [B, N_coarse + N_fine, 3]
        t_combined:    [B, N_coarse + N_fine]
    """
    # Build PDF from weights
    weights_pad = weights + 1e-5
    pdf = weights_pad / weights_pad.sum(dim=-1, keepdim=True)

    # Build CDF (prepend 0)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)

    # Sample uniform values
    u = torch.rand(rays_o.shape[0], N_fine, device=rays_o.device).contiguous()

    # Inverse CDF: find which bin each uniform sample falls in
    inds = torch.searchsorted(cdf, u, right=True)
    below = (inds - 1).clamp(min=0)
    above = inds.clamp(max=t_vals.shape[-1] - 1)

    # Gather CDF bounds for interpolation
    cdf_below = torch.gather(cdf, 1, below)
    cdf_above = torch.gather(cdf, 1, above)

    # Gather t-value bounds
    t_below = torch.gather(t_vals, 1, below)
    t_above = torch.gather(t_vals, 1, above)

    # Linear interpolation between t bounds
    denom = (cdf_above - cdf_below).clamp(min=1e-5)
    t_fine = t_below + (u - cdf_below) / denom * (t_above - t_below)

    # Combine coarse + fine, sort along ray
    t_combined, _ = torch.sort(torch.cat([t_vals, t_fine], dim=-1), dim=-1)

    # Compute 3D points
    pts_combined = rays_o[:, None, :] + t_combined[..., None] * rays_d[:, None, :]

    return pts_combined, t_combined
