from .model import *
from .optimizer import *
from .tokenizer import *
from .data import *
import torch
import numpy as np

def train(
    model: TransformerLM,
    dataset: np.ndarray,
    optimizer: AdamW,
    num_steps: int,
    batch_size: int,
    context_length: int,
    device: str,
    max_l2_norm: float,
    a_max: float,
    a_min: float,
    Tw: int,
    Tc: int,
    print_every: int = 1000
) -> tuple[list[float], list[float]]:
    model.train()

    losses = []
    lrs = []

    for step in range(num_steps):
        lr = get_cosine_schedule(
            step,
            a_max,
            a_min,
            Tw,
            Tc
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(dataset, batch_size, context_length, device)

        optimizer.zero_grad()

        logits = model(x)
        loss = cross_entropy(logits, y)
        loss.backward()

        gradient_clipping(model.parameters(), max_l2_norm)
        optimizer.step()

        losses.append(loss.cpu().detach().numpy())
        lrs.append(lr)

        if (step+1) % print_every == 0:
            print(
                f"step {step+1:6d} | "
                f"loss {loss.item():.4f} | "
                f"lr {lr:.6e}"
            )
            save_checkpoint(model, optimizer, step + 1, f'checkpoint_{step+1}.pt')

    return losses, lrs


def decode(
    model: TransformerLM,
    prompt: str,
    tokenizer: Tokenizer,
    temperature: float,
    top_p: float,
    EOS: str,
    max_generated_tokens: int
):
    token_ids = tokenizer.encode(prompt) # S
    EOS_id = tokenizer.encode(EOS)[0]
    generated_tokens = 0

    while generated_tokens < max_generated_tokens:
        logits = model(torch.tensor(token_ids, device='cuda')) # S V
        v = logits[-1, :]

        probs = temperature_softmax(v, dim=-1, tau=temperature)

        values, indices = probs.sort(dim=-1, descending=True)

        cumulative_probs = torch.cumsum(values, dim=-1)

        cutoff = torch.searchsorted(
            cumulative_probs,
            torch.tensor(top_p, device=probs.device)
        )
        keep = cutoff.item() + 1
        keep_indices = indices[:keep] # preserve k-most large probability items
        filtered_probs = torch.zeros_like(probs)
        filtered_probs[keep_indices] = probs[keep_indices]
        filtered_probs /= filtered_probs.sum()
        next_token = torch.multinomial(filtered_probs, num_samples=1) # sample by probability

        if next_token.item() == EOS_id:
            break

        token_ids.append(next_token.item())
        generated_tokens += 1

    return tokenizer.decode(token_ids)