from collections.abc import Callable
from typing import Optional
import torch
import math


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, betas, eps, weight_decay):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay
        }
        super().__init__(params, defaults)


    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            alpha = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 1) # start at 1
                m = state.get("m", torch.zeros_like(p))
                v = state.get("v", torch.zeros_like(p))

                alpha_t = alpha * math.sqrt(1-beta2**t)/(1-beta1**t)
                p.data *= (1 - alpha * weight_decay)

                grad = p.grad.data
                state["m"] = beta1 * m + (1 - beta1) * grad
                state["v"] = beta2 * v + (1 - beta2) * grad * grad
                p.data -= alpha_t * (state["m"] / (torch.sqrt(state["v"]) + eps))
                state["t"] = t + 1

        return loss


def get_cosine_schedule(t: int, a_max: float, a_min: float, Tw: int, Tc: int)->float:
    if t < Tw:
        a_t = t / Tw * a_max
    elif t <= Tc:
        a_t = a_min + (1+math.cos(math.pi*(t-Tw)/(Tc-Tw)))*(a_max-a_min)/2
    else:
        a_t = a_min
    return a_t
