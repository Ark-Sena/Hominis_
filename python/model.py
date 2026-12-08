from pathlib import Path

import torch
from torch import nn

from decision_config import (
    AGENT_X,
    AGENT_Y,
    HYSTERESIS_MARGIN,
    RESPAWN_DELAY,
    RESPAWN_SLICE,
    VISIBLE_SLICE,
)


class QNetwork(nn.Module):
    """Réseau du navigateur (4 coordonnées -> 4 directions)."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 4),
        )

    def forward(self, observation):
        return self.layers(observation)


def _build_symmetry_orders(search_actions):
    """Construit les 8 permutations (N1<->N2, E1<->E2, Faim<->Soif) et les réalignements d'actions."""
    obs_size = 24 if search_actions else 20
    act_size = 9 if search_actions else 5

    # Colonnes appartenant à chaque ressource : (x, y, distance, respawn [, visibilité])
    food_1, food_2 = [4, 5, 6, 16], [7, 8, 9, 17]
    water_1, water_2 = [10, 11, 12, 18], [13, 14, 15, 19]
    if search_actions:
        food_1, food_2 = food_1 + [20], food_2 + [21]
        water_1, water_2 = water_1 + [22], water_2 + [23]

    # 1) Les 4 permutations au sein des paires (N1/N2 et E1/E2)
    obs_orders, act_orders = [], []
    for swap_food in (False, True):
        for swap_water in (False, True):
            obs = list(range(obs_size))
            act = list(range(act_size))
            if swap_food:
                for a, b in zip(food_1, food_2):
                    obs[a], obs[b] = obs[b], obs[a]
                act[1], act[2] = act[2], act[1]
            if swap_water:
                for a, b in zip(water_1, water_2):
                    obs[a], obs[b] = obs[b], obs[a]
                act[3], act[4] = act[4], act[3]
            obs_orders.append(obs)
            act_orders.append(act)

    # 2) Les 4 permutations supplémentaires en échangeant aussi faim et soif
    swap_needs_obs = [0, 1, 3, 2, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7, 8, 9, 18, 19, 16, 17]
    swap_needs_act = [0, 3, 4, 1, 2]
    if search_actions:
        swap_needs_obs += [22, 23, 20, 21]
        swap_needs_act += [5, 6, 7, 8]

    obs_orders += [[swap_needs_obs[i] for i in order] for order in obs_orders]
    act_orders += [[order[i] for i in swap_needs_act] for order in act_orders]
    return torch.tensor(obs_orders), torch.tensor(act_orders)


class DecisionNetwork(nn.Module):
    """Décideur DQN symétrisé sur les 8 permutations de ressources et de besoins."""

    def __init__(self, search_actions=False, vision_radius=63):
        super().__init__()
        self.search_actions = search_actions
        self.vision_radius = vision_radius
        obs_size = 24 if search_actions else 20
        act_size = 9 if search_actions else 5
        self.layers = nn.Sequential(
            nn.Linear(obs_size, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, act_size),
        )
        obs_orders, act_orders = _build_symmetry_orders(search_actions)
        # Buffers non sauvegardés dans le state_dict, déplacés automatiquement avec .to(device)
        self.register_buffer("observation_orders", obs_orders, persistent=False)
        self.register_buffer("action_orders", act_orders, persistent=False)

    def forward(self, observation):
        # Moyenne des scores sur les 8 lectures symétriques, réalignés sur les ressources physiques
        total = 0.0
        for obs_idx, act_idx in zip(self.observation_orders, self.action_orders):
            scores = self.layers(observation.index_select(-1, obs_idx))
            total = total + scores.index_select(-1, act_idx).double()
        values = (total / len(self.observation_orders)).float()

        # Masquage des actions interdites (-inf) : ressources absentes/invisibles et bords de grille
        unavailable = torch.zeros_like(values, dtype=torch.bool)
        if self.search_actions:
            unavailable[..., 1:5] = observation[..., VISIBLE_SLICE] <= 0
            unavailable[..., 5] = observation[..., AGENT_Y] <= 0  # Haut
            unavailable[..., 6] = observation[..., AGENT_Y] >= 1  # Bas
            unavailable[..., 7] = observation[..., AGENT_X] <= 0  # Gauche
            unavailable[..., 8] = observation[..., AGENT_X] >= 1  # Droite
        else:
            unavailable[..., 1:5] = observation[..., RESPAWN_SLICE] > 0
        return values.masked_fill(unavailable, -torch.inf)


@torch.inference_mode()
def choose_decision(model, observation, device, previous_decision=0):
    """Choisit l'action de meilleur score avec hystérésis entre cibles de ressources."""
    values = model(torch.as_tensor(observation, device=device).unsqueeze(0))[0]
    decision = int(values.argmax().item())
    if 0 < previous_decision <= 4 and 0 < decision <= 4:
        previous_score = values[previous_decision]
        if torch.isfinite(previous_score) and values[decision] - previous_score < HYSTERESIS_MARGIN:
            return previous_decision
    return decision


def load_model(path: Path, device):
    """Charge un checkpoint du navigateur (4 -> 32 -> 32 -> 4)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != [4, 32, 32, 4]:
        raise ValueError("Ce checkpoint n'utilise pas le réseau 4 -> 32 -> 32 -> 4.")
    model = QNetwork().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def save_checkpoint(path: Path, model, config, step, validation):
    """Sauvegarde atomique d'un checkpoint PyTorch."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config,
        "step": step,
        "validation": validation,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def load_decision(path: Path, device):
    """Charge un checkpoint de décideur (vision globale 20->5 ou recherche 24->9)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    search_actions = config.get("search_actions", False)
    vision_radius = config.get("vision_radius", 63)
    model = DecisionNetwork(search_actions=search_actions, vision_radius=vision_radius).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def export_decision(path: Path, model: DecisionNetwork):
    """Exporte les poids du décideur au format texte lu par le viewer C++ (V3 ou V5)."""
    header = "HOMINIS_DECISION_V5" if model.search_actions else "HOMINIS_DECISION_V3"
    in_size = model.layers[0].in_features
    out_size = model.layers[4].out_features
    lines = [
        header,
        f"{in_size} 32 32 {out_size}",
        str(RESPAWN_DELAY),
        "1",
        f"1 1 {HYSTERESIS_MARGIN:.9g}",
    ]
    if model.search_actions:
        lines += [str(model.vision_radius), "1"]

    for idx in (0, 2, 4):
        layer = model.layers[idx]
        for row in layer.weight:
            lines.append(" ".join(f"{value:.9g}" for value in row.tolist()))
        lines.append(" ".join(f"{value:.9g}" for value in layer.bias.tolist()))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="ascii")
    tmp.replace(path)
