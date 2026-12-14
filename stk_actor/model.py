"""Actor-critic network.

Outputs: a Gaussian for (steer, acceleration) and optionally
Bernoulli heads for some buttons (we use it for "drift").
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Normal


def mlp(n_in, n_out, hidden=256, out_std=1.0):
    layers = nn.Sequential(
        nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Tanh(),
        nn.Linear(hidden, n_out),
    )
    for m in layers:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, np.sqrt(2))
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(layers[-1].weight, out_std)
    return layers


class ActorCritic(nn.Module):
    def __init__(self, n_features, learned_buttons=(), hidden=256, init_log_std=-0.5):
        super().__init__()
        self.n_features = n_features
        self.learned_buttons = list(learned_buttons)
        self.hidden = hidden
        n_b = len(self.learned_buttons)
        self.actor = mlp(n_features, 2 + n_b, hidden, out_std=0.01)
        self.log_std = nn.Parameter(torch.full((2,), float(init_log_std)))
        self.critic = mlp(n_features, 1, hidden, out_std=1.0)

    def dists(self, x):
        out = self.actor(x)
        mean = out[:, :2]
        std = self.log_std.clamp(-3.0, 1.0).exp().expand_as(mean)
        cont = Normal(mean, std)
        disc = Bernoulli(logits=out[:, 2:]) if self.learned_buttons else None
        return cont, disc

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def act(self, x, deterministic=False):
        # sample an action, also returns log_prob, entropy and value
        cont, disc = self.dists(x)
        a_c = cont.mean if deterministic else cont.sample()
        logp = cont.log_prob(a_c).sum(-1)
        ent = cont.entropy().sum(-1)
        if disc is not None:
            a_d = (disc.probs > 0.5).float() if deterministic else disc.sample()
            logp = logp + disc.log_prob(a_d).sum(-1)
            ent = ent + disc.entropy().sum(-1)
            a = torch.cat([a_c, a_d], dim=-1)
        else:
            a = a_c
        return a, logp, ent, self.value(x)

    def evaluate(self, x, a):
        # used by the PPO update
        cont, disc = self.dists(x)
        logp = cont.log_prob(a[:, :2]).sum(-1)
        ent = cont.entropy().sum(-1)
        if disc is not None:
            logp = logp + disc.log_prob(a[:, 2:]).sum(-1)
            ent = ent + disc.entropy().sum(-1)
        return logp, ent, self.value(x)


def to_game(raw, learned_buttons=()):
    # network output -> game controls
    steer = float(np.clip(raw[0], -1.0, 1.0))
    acceleration = float(np.clip((raw[1] + 1.0) / 2.0, 0.0, 1.0))
    buttons = {b: int(raw[2 + i] > 0.5) for i, b in enumerate(learned_buttons)}
    return steer, acceleration, buttons


def from_game(steer, acceleration):
    # inverse of to_game (used for BC)
    return np.array([steer, 2.0 * acceleration - 1.0], dtype=np.float32)


def save_checkpoint(path, model, feature_config, extra=None):
    torch.save({
        "state_dict": model.state_dict(),
        "n_features": model.n_features,
        "learned_buttons": model.learned_buttons,
        "hidden": model.hidden,
        "feature_config": feature_config,
        "extra": extra or {},
    }, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = ActorCritic(ckpt["n_features"], ckpt["learned_buttons"], ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
