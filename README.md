# NeRF PyTorch Scratch Implementation

This project is a scratch implementation of **NeRF (Neural Radiance Fields)** in **PyTorch**, trained on the **Blender Lego dataset**.

The codebase is split into small modules for configuration, data loading, model definition, rendering, and training.

## File Overview

### `config.py`

Stores the global training and rendering configuration in a single `config` dictionary.

- `config`
  Defines dataset path, device selection, batch size, near/far bounds, sampling counts, learning rate, network size, and whether images should be loaded at half resolution.

### `data.py`

Handles loading Blender-format data, converting camera views into rays, and preparing shuffled training samples.

- `loadBlenderData(basedir, half_res=True, split="train")`
  Loads images and camera poses from `transforms_<split>.json`, composites RGBA images onto a white background, optionally downsamples them, computes the focal length, and returns tensors plus image metadata.

- `rayGeneration(H, W, focal, pose)`
  Converts every pixel of a single image into a ray by computing the ray origin and direction from the camera pose and focal length.

- `build_ray_dataset(images, poses, focal, H, W)`
  Builds the full training dataset by generating rays for every image, pairing them with RGB pixel targets, flattening everything, and shuffling the result.

- `visualize_data(images, H, W)`
  Loads a sample of images from the Lego dataset and displays a small random grid of them with matplotlib for quick inspection.

- `__main__` block
  Runs a small local test that loads the dataset, prints tensor shapes, builds rays, and visualizes images.

### `model.py`

Defines the positional encoding layer and the NeRF MLP used for density and color prediction.

- `PositionalEncoding.__init__(num_freqs, include_input=True)`
  Prepares the frequency bands used to map low-dimensional inputs into a higher-dimensional sinusoidal representation.

- `PositionalEncoding.forward(x)`
  Applies sinusoidal positional encoding to the input tensor by concatenating sine and cosine features across multiple frequencies.

- `PositionalEncoding.output_dim(input_dim)`
  Computes the output feature size after positional encoding for a given input dimension.

- `NeRF.__init__(pos_dim=63, dir_dim=27, W=256, D=8, skip=4)`
  Builds the NeRF network with a density trunk, a density output head, and a color head that also conditions on viewing direction.

- `NeRF.forward(pose_enc, dir_enc)`
  Runs the encoded 3D positions and viewing directions through the network and returns density (`sigma`) and RGB color predictions.

- `__main__` block
  Performs a simple sanity check for positional encoding dimensions, model output shapes, and backpropagation.

### `render.py`

Implements ray sampling and volumetric rendering, including both coarse and fine NeRF passes.

- `sample_stratified(rays_o, rays_d, near, far, num_samples, perturb=True)`
  Samples evenly spaced depth bins along each ray and optionally perturbs them for stratified sampling during training.

- `volume_render(sigma, color, t_vals, rays_d, white_bg=True)`
  Converts predicted densities and colors into final pixel colors, depths, opacity, and sample weights using NeRF’s volume rendering equations.

- `render_rays(model, pos_enc, dir_enc, rays_o, rays_d, near=2.0, far=6.0, N_coarse=64, N_fine=64, perturb=True, white_bg=True)`
  Runs the full rendering pipeline for a batch of rays: coarse sampling, network evaluation, coarse rendering, optional hierarchical fine sampling, and final fine rendering.

- `sample_hierarchical(rays_o, rays_d, t_vals, weights, N_fine)`
  Uses the coarse-pass weights to importance-sample additional points in regions where density is likely to matter most.

### `train.py`

Contains the main training script.

- Top-level setup
  Loads the training split, builds the full ray dataset, moves data to the selected device, creates the NeRF model and encoders, and initializes the Adam optimizer.

- Top-level training loop
  Repeatedly samples random ray batches, renders them with the model, computes MSE loss against ground-truth RGB values, adds both coarse and fine losses when available, and updates model parameters.

### `utils.py`

Currently empty.

- No functions defined yet.
  This file is likely intended for helper utilities such as full-image rendering, logging, checkpointing, or evaluation helpers.

### `run.py`

Currently empty.

- No functions defined yet.
  This file is likely intended to become a single entry point for training, rendering, or experiment orchestration.

## High-Level Flow

1. `data.py` loads Blender Lego images and camera poses.
2. Rays and RGB targets are built for every pixel.
3. `model.py` encodes positions and directions, then predicts density and color.
4. `render.py` samples points along rays and performs volume rendering.
5. `train.py` optimizes the model using randomly sampled ray batches.
