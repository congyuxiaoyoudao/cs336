import numpy as np
import torch
from torch import Tensor

def get_batch(
    x: np.array,
    batch_size: int,
    context_length: int,
    device: str
) -> tuple[Tensor, Tensor]:
    starts = np.random.randint(
        0,
        len(x) - context_length,
        size=batch_size
    )

    inputs = np.stack([
        x[i:i + context_length] for i in starts
    ])

    nexts = np.stack([
        x[i + 1:i + context_length + 1] for i in starts
    ])

    return (torch.as_tensor(inputs, device=device), torch.as_tensor(nexts, device=device))
