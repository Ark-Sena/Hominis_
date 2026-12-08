import numpy as np
import torch

from decision_config import VISIBLE_SLICE


def needs_search(observations):
    """Vrai si aucune nourriture ou aucune eau n'est visible dans l'observation."""
    vis = observations[..., VISIBLE_SLICE]
    no_food = (vis[..., 0] + vis[..., 1]) == 0
    no_water = (vis[..., 2] + vis[..., 3]) == 0
    return no_food | no_water


class ReplayBuffer:
    """Mémoire circulaire d'expériences avec rééquilibrage sur les états de recherche."""

    def __init__(self, capacity, observation_size=24):
        self.capacity = capacity
        self.position = 0
        self.size = 0
        self.observations = np.empty((capacity, observation_size), dtype=np.float32)
        self.next_observations = np.empty((capacity, observation_size), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.float32)
        self.durations = np.empty(capacity, dtype=np.int64)

    def add(self, observation, action, reward, next_observation, terminated, duration=1):
        i = self.position
        self.observations[i] = observation
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_observations[i] = next_observation
        self.terminated[i] = terminated
        self.durations[i] = duration
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng, device):
        # Réserver jusqu'à la moitié du lot aux situations où une ressource manque à la vue
        if self.observations.shape[1] == 24:
            search_indices = np.flatnonzero(needs_search(self.observations[:self.size]))
            search_count = min(batch_size // 2, len(search_indices))
            focused = rng.choice(search_indices, size=search_count, replace=False)
        else:
            focused = np.empty(0, dtype=np.int64)

        # Compléter sans doublon parmi le reste du buffer
        available = np.ones(self.size, dtype=bool)
        available[focused] = False
        ordinary = rng.choice(np.flatnonzero(available), size=batch_size - len(focused), replace=False)
        indices = np.concatenate((focused, ordinary))

        return {
            "observations": torch.as_tensor(self.observations[indices], device=device),
            "actions": torch.as_tensor(self.actions[indices], device=device),
            "rewards": torch.as_tensor(self.rewards[indices], device=device),
            "next_observations": torch.as_tensor(self.next_observations[indices], device=device),
            "terminated": torch.as_tensor(self.terminated[indices], device=device),
            "durations": torch.as_tensor(self.durations[indices], device=device),
        }


def compute_loss(model, target_model, batch, gamma):
    """Loss Smooth L1 en Double DQN avec retours n-step."""
    q_values = model(batch["observations"])
    predicted = q_values.gather(1, batch["actions"].unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        # Double DQN : le réseau en ligne choisit l'action suivante, le réseau cible l'évalue
        next_actions = model(batch["next_observations"]).argmax(dim=1, keepdim=True)
        next_values = target_model(batch["next_observations"]).gather(1, next_actions).squeeze(1)
        discount = gamma ** batch["durations"]
        expected = torch.where(
            batch["terminated"].bool(),
            batch["rewards"],
            batch["rewards"] + discount * next_values,
        )
    return torch.nn.functional.smooth_l1_loss(predicted, expected)
