import torch
import torch.nn as nn
import torch.nn.functional as F

# Converts the input tensor (position) to a higher-dimensional representation using positional encoding
"""
    I/P: Tensor of shape [..., C] C = 6 -> 3 (for direction) + 3 (position)
    O/P: Tensor of shape [..., D] D = C * (2 * num_freqs + include_input)
"""


class PositionalEncoding(nn.Module):
    def __init__(self, num_freqs, include_input=True):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input

        # Create the frequency bands
        self.register_buffer(
            "freq_bands", 2.0 ** torch.linspace(0, num_freqs - 1, num_freqs)
        )

    def forward(self, x):
        # X: [.., C]
        out = [x] if self.include_input else []
        for freq in self.freq_bands:
            out.append(torch.sin(x * freq))
            out.append(torch.cos(x * freq))

        # print(len(out))
        return torch.cat(
            out, dim=-1
        )  # Array of size 2L / 2L + 1 with each element having dimensions [..., C]

    def output_dim(self, input_dim):
        d = input_dim * (2 * self.num_freqs)
        return d + input_dim if self.include_input else d


class NeRF(nn.Module):
    def __init__(self, pos_dim=63, dir_dim=27, W=256, D=8, skip=4):
        super().__init__()
        self.skip = skip

        # Build density trunk
        layers = [nn.Linear(pos_dim, W), nn.ReLU()]
        for i in range(1, D):
            in_dim = W + pos_dim if i == skip else W
            layers += [nn.Linear(in_dim, W), nn.ReLU()]

        self.density_trunk = nn.ModuleList([layers[j] for j in range(len(layers))])

        # Density output
        self.sigma_out = nn.Linear(W, 1)

        # Color Head
        self.feat_linear = nn.Linear(W, W)
        self.color_head = nn.Sequential(
            torch.nn.Linear(W + dir_dim, W // 2),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(W // 2, 3),
            torch.nn.Sigmoid(),
        )

    def forward(self, pose_enc, dir_enc):
        # Pose Encoder: [..., pos_dim], Dir Encoder: [..., dir_dim]
        h = pose_enc
        layer_idx = 0
        for i in range(0, len(self.density_trunk), 2):
            if layer_idx == self.skip:
                h = torch.cat([h, pose_enc], dim=-1)
            h = self.density_trunk[i + 1](self.density_trunk[i](h))  # Linear then ReLU
            layer_idx += 1

        sigma = F.relu(self.sigma_out(h))  # [..., 1]
        feat = self.feat_linear(h)  # [..., W]
        color_input = torch.cat([feat, dir_enc], dim=-1)

        return sigma.squeeze(-1), self.color_head(color_input)  # [..., 3]


# Testing Module

if __name__ == "__main__":
    pe = PositionalEncoding(10)
    de = PositionalEncoding(4)

    print(f"Pos enc: 3 -> {pe.output_dim(3)}")  # 63
    print(f"Dir enc: 3 -> {de.output_dim(3)}")  # 27

    # Nerf Model
    model = NeRF(skip=8)
    x = torch.randn(100, 63)
    d = torch.randn(100, 27)
    sigma, color = model(x, d)
    print(f"sigma: {sigma.shape}")  # [100]
    print(f"color: {color.shape}")  # [100, 3]
    loss = sigma.sum() + color.sum()
    loss.backward()
    print("Backward OK")
