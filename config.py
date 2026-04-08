import torch

config = {
    "DATA_DIR": "./lego_only",
    "device": "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu",
    "BATCH_SIZE": 4096,
    "N_COARSE": 64,
    "N_FINE": 64,
    "LR": 5e-4,
    "N_ITERS": 10000,
    "NEAR": 2,
    "FAR": 6,
    "POS_FREQ": 10,
    "DIR_FREQ": 4,
    "NET_WIDTH": 256,
    "NET_DEPTH": 8,
    "HALF_RES": True,
}
