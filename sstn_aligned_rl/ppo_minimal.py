from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def orthogonal_init(layer: nn.Module, gain: float = 1.0) -> None:
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0.0)


@dataclass
class PPOArgs:
    global_dim: int
    local_dim: int
    action_dim: int
    batch_size: int = 512
    mini_batch_size: int = 128
    hidden_width: int = 128
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    gamma: float = 0.99
    lamda: float = 0.95
    epsilon: float = 0.10
    k_epochs: int = 4
    entropy_coef: float = 0.01
    use_adv_norm: bool = True


class Actor(nn.Module):
    def __init__(self, global_dim: int, local_dim: int, hidden_width: int, action_dim: int) -> None:
        super().__init__()
        input_dim = global_dim + local_dim
        self.fc1 = nn.Linear(input_dim, hidden_width)
        self.fc2 = nn.Linear(hidden_width, hidden_width)
        self.fc3 = nn.Linear(hidden_width, action_dim)
        orthogonal_init(self.fc1)
        orthogonal_init(self.fc2)
        orthogonal_init(self.fc3, gain=0.01)

    def forward(self, s_global: torch.Tensor, s_local: torch.Tensor, unfeasible: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s_global, s_local], dim=-1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        logits = self.fc3(x) + unfeasible
        return torch.softmax(logits, dim=-1)


class Critic(nn.Module):
    def __init__(self, global_dim: int, local_dim: int, hidden_width: int) -> None:
        super().__init__()
        input_dim = global_dim + local_dim
        self.fc1 = nn.Linear(input_dim, hidden_width)
        self.fc2 = nn.Linear(hidden_width, hidden_width)
        self.fc3 = nn.Linear(hidden_width, 1)
        orthogonal_init(self.fc1)
        orthogonal_init(self.fc2)
        orthogonal_init(self.fc3, gain=1.0)

    def forward(self, s_global: torch.Tensor, s_local: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s_global, s_local], dim=-1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    def __init__(self, batch_size: int, global_dim: int, local_dim: int, action_dim: int) -> None:
        self.batch_size = int(batch_size)
        self.global_dim = int(global_dim)
        self.local_dim = int(local_dim)
        self.action_dim = int(action_dim)
        self.count = 0

        self.s_global = np.zeros((self.batch_size, self.global_dim), dtype=np.float32)
        self.s_local = np.zeros((self.batch_size, self.local_dim), dtype=np.float32)
        self.a = np.zeros((self.batch_size, 1), dtype=np.int64)
        self.a_logprob = np.zeros((self.batch_size, 1), dtype=np.float32)
        self.r = np.zeros((self.batch_size, 1), dtype=np.float32)
        self.s_global_next = np.zeros((self.batch_size, self.global_dim), dtype=np.float32)
        self.s_local_next = np.zeros((self.batch_size, self.local_dim), dtype=np.float32)
        self.done = np.zeros((self.batch_size, 1), dtype=np.float32)
        self.delta_t = np.ones((self.batch_size, 1), dtype=np.float32)
        self.mask = np.zeros((self.batch_size, self.action_dim), dtype=np.float32)

    def reset(self) -> None:
        self.count = 0

    def store(
        self,
        s_global: np.ndarray,
        s_local: np.ndarray,
        action: int,
        action_logprob: float,
        reward: float,
        s_global_next: np.ndarray,
        s_local_next: np.ndarray,
        done: float,
        delta_t: float,
        mask: np.ndarray,
    ) -> None:
        idx = self.count
        if idx >= self.batch_size:
            raise RuntimeError("ReplayBuffer is full")
        self.s_global[idx] = s_global
        self.s_local[idx] = s_local
        self.a[idx, 0] = int(action)
        self.a_logprob[idx, 0] = float(action_logprob)
        self.r[idx, 0] = float(reward)
        self.s_global_next[idx] = s_global_next
        self.s_local_next[idx] = s_local_next
        self.done[idx, 0] = float(done)
        self.delta_t[idx, 0] = float(delta_t)
        self.mask[idx] = mask
        self.count += 1

    def numpy_to_tensor(self):
        n = self.count
        s_global = torch.tensor(self.s_global[:n], dtype=torch.float32)
        s_local = torch.tensor(self.s_local[:n], dtype=torch.float32)
        a = torch.tensor(self.a[:n], dtype=torch.long)
        a_logprob = torch.tensor(self.a_logprob[:n], dtype=torch.float32)
        r = torch.tensor(self.r[:n], dtype=torch.float32)
        s_global_next = torch.tensor(self.s_global_next[:n], dtype=torch.float32)
        s_local_next = torch.tensor(self.s_local_next[:n], dtype=torch.float32)
        done = torch.tensor(self.done[:n], dtype=torch.float32)
        delta_t = torch.tensor(self.delta_t[:n], dtype=torch.float32)
        mask = torch.tensor(self.mask[:n], dtype=torch.float32)
        unfeasible = torch.where(mask > 0.5, torch.zeros_like(mask), torch.full_like(mask, -1e8))
        return s_global, s_local, a, a_logprob, r, s_global_next, s_local_next, done, delta_t, unfeasible


class PPOAgent:
    def __init__(self, args: PPOArgs) -> None:
        self.args = args
        self.actor = Actor(args.global_dim, args.local_dim, args.hidden_width, args.action_dim)
        self.critic = Critic(args.global_dim, args.local_dim, args.hidden_width)
        self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), lr=args.lr_actor)
        self.optimizer_critic = torch.optim.Adam(self.critic.parameters(), lr=args.lr_critic)

    def choose_action(self, s_global: np.ndarray, s_local: np.ndarray, mask: np.ndarray) -> tuple[int, float]:
        with torch.no_grad():
            s_global_t = torch.tensor(s_global, dtype=torch.float32).unsqueeze(0)
            s_local_t = torch.tensor(s_local, dtype=torch.float32).unsqueeze(0)
            mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            unfeasible = torch.where(mask_t > 0.5, torch.zeros_like(mask_t), torch.full_like(mask_t, -1e8))
            probs = self.actor(s_global_t, s_local_t, unfeasible)
            dist = Categorical(probs=probs)
            action = dist.sample()
            logprob = dist.log_prob(action)
        return int(action.item()), float(logprob.item())

    def evaluate(self, s_global: np.ndarray, s_local: np.ndarray, mask: np.ndarray) -> int:
        with torch.no_grad():
            s_global_t = torch.tensor(s_global, dtype=torch.float32).unsqueeze(0)
            s_local_t = torch.tensor(s_local, dtype=torch.float32).unsqueeze(0)
            mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            unfeasible = torch.where(mask_t > 0.5, torch.zeros_like(mask_t), torch.full_like(mask_t, -1e8))
            probs = self.actor(s_global_t, s_local_t, unfeasible)
            action = torch.argmax(probs, dim=-1)
        return int(action.item())

    def update(self, replay_buffer: ReplayBuffer) -> None:
        (
            s_global,
            s_local,
            a,
            a_logprob,
            r,
            s_global_next,
            s_local_next,
            done,
            delta_t,
            unfeasible,
        ) = replay_buffer.numpy_to_tensor()

        with torch.no_grad():
            vs = self.critic(s_global, s_local)
            vs_next = self.critic(s_global_next, s_local_next)
            discounts = torch.pow(torch.full_like(delta_t, self.args.gamma), delta_t)
            deltas = r + discounts * (1.0 - done) * vs_next - vs

            advantages = torch.zeros_like(r)
            gae = 0.0
            for step in reversed(range(len(r))):
                step_discount = float(discounts[step].item()) * self.args.lamda
                gae = float(deltas[step].item()) + step_discount * (1.0 - float(done[step].item())) * gae
                advantages[step] = gae
            v_target = advantages + vs
            if self.args.use_adv_norm and len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

        for _ in range(self.args.k_epochs):
            indices = np.arange(replay_buffer.count)
            np.random.shuffle(indices)
            for start in range(0, replay_buffer.count, self.args.mini_batch_size):
                batch_idx = indices[start:start + self.args.mini_batch_size]
                batch_idx_t = torch.tensor(batch_idx, dtype=torch.long)

                probs_now = self.actor(
                    s_global[batch_idx_t],
                    s_local[batch_idx_t],
                    unfeasible[batch_idx_t],
                )
                dist_now = Categorical(probs=probs_now)
                logprob_now = dist_now.log_prob(a[batch_idx_t].squeeze(-1)).unsqueeze(-1)
                ratios = torch.exp(logprob_now - a_logprob[batch_idx_t])
                surr1 = ratios * advantages[batch_idx_t]
                surr2 = torch.clamp(ratios, 1 - self.args.epsilon, 1 + self.args.epsilon) * advantages[batch_idx_t]
                actor_loss = -(torch.min(surr1, surr2) + self.args.entropy_coef * dist_now.entropy().unsqueeze(-1)).mean()

                values_now = self.critic(s_global[batch_idx_t], s_local[batch_idx_t])
                critic_loss = F.mse_loss(values_now, v_target[batch_idx_t])

                self.optimizer_actor.zero_grad()
                actor_loss.backward()
                self.optimizer_actor.step()

                self.optimizer_critic.zero_grad()
                critic_loss.backward()
                self.optimizer_critic.step()
