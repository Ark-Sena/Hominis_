import json
import math
import signal
from io import BytesIO

import numpy as np
import torch

from decision_config import (
    HYSTERESIS_MARGIN,
    MAX_HUNGER,
    NAVIGATION,
    REWARD_DEATH,
    THRESHOLD_MARGIN,
    parse_evaluation_args,
)
from environment import DecisionEnv
from model import load_decision

EVALUATION_BATCH_SIZE = 128


def init_worker():
    """Initialise chaque processus de validation parallèle (Ctrl+C géré par le parent)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _evaluate_worker(snapshot, seeds, max_steps, device, navigation, options):
    model, _ = load_decision(BytesIO(snapshot), device)
    _, rows = evaluate_decision(model, seeds, max_steps, device, navigation, **options)
    return rows


def evaluate_parallel(pool, model, config, seeds, max_steps, device, navigation, **options):
    """Évalue un ensemble de seeds en parallèle sur le pool de processus."""
    buffer = BytesIO()
    torch.save({"model_state_dict": model.state_dict(), "config": config}, buffer)
    snapshot = buffer.getvalue()

    seeds = list(seeds)
    # Découper les seeds en blocs équilibrés pour occuper tous les workers
    workers = max(1, getattr(pool, "_processes", 1))
    chunk_size = min(EVALUATION_BATCH_SIZE, max(1, math.ceil(len(seeds) / workers)))
    tasks = [
        (snapshot, seeds[i:i + chunk_size], max_steps, device, navigation, options)
        for i in range(0, len(seeds), chunk_size)
    ]
    rows = [row for chunk_rows in pool.starmap(_evaluate_worker, tasks) for row in chunk_rows]
    return summarize_episodes(rows), rows


@torch.inference_mode()
def choose_decisions(model, observations, device, previous_decisions):
    """Calcule en lot les décisions du réseau avec règle d'hystérésis entre ressources."""
    values = model(torch.as_tensor(np.stack(observations), device=device))
    best_scores, decisions = values.max(dim=1)
    previous = torch.as_tensor(previous_decisions, device=device)
    old_scores = values.gather(1, previous.unsqueeze(1)).squeeze(1)

    keep_previous = (
        (previous > 0) & (previous <= 4)
        & (decisions > 0) & (decisions <= 4)
        & torch.isfinite(old_scores)
        & ((best_scores - old_scores) < HYSTERESIS_MARGIN)
    )
    return torch.where(keep_previous, previous, decisions).tolist()


def baseline_decision(env, controller):
    """Règle simple de comparaison : servir le besoin le plus élevé, puis la ressource la plus proche."""
    candidates = []
    for indices, need in (((0, 1), env.simulation.hunger), ((2, 3), env.simulation.thirst)):
        available = [i for i in indices if env.simulation.respawn_timers[i] == 0]
        if available:
            nearest = min(available, key=env.distance)
            candidates.append((need, env.distance(nearest), nearest))
    if candidates:
        need, distance, target = max(candidates, key=lambda item: (item[0], -item[1]))
        if controller == "always-advance" or need + distance >= MAX_HUNGER - THRESHOLD_MARGIN:
            return target + 1
    return 0


@torch.inference_mode()
def evaluate_decision(
    model,
    seeds,
    max_steps,
    device,
    navigation_path=NAVIGATION,
    controller="network",
    reward_death=REWARD_DEATH,
    reward_shaping=False,
    gamma=1.0,
    vision_radius=None,
    visibility_weight=0.0,
):
    """Évalue un modèle ou une baseline sur une liste de seeds, par lots de mondes indépendants."""
    if vision_radius is None:
        vision_radius = getattr(model, "vision_radius", 63)
    search_actions = getattr(model, "search_actions", False)

    was_training = model.training if model is not None else False
    if model is not None:
        model.eval()

    rows = []
    seeds = list(seeds)
    try:
        for start in range(0, len(seeds), EVALUATION_BATCH_SIZE):
            batch_seeds = seeds[start:start + EVALUATION_BATCH_SIZE]
            envs = [
                DecisionEnv(
                    navigation_path,
                    max_steps=max_steps,
                    reward_death=reward_death,
                    reward_shaping=reward_shaping,
                    gamma=gamma,
                    search_actions=search_actions,
                    vision_radius=vision_radius,
                    visibility_weight=visibility_weight,
                )
                for _ in batch_seeds
            ]
            observations = [env.reset(seed) for env, seed in zip(envs, batch_seeds)]
            previous = [0] * len(envs)
            batch_rows = [None] * len(envs)
            active = list(range(len(envs)))

            while active:
                if controller == "network":
                    choices = choose_decisions(
                        model,
                        [observations[i] for i in active],
                        device,
                        [previous[i] for i in active],
                    )
                remaining = []
                for pos, i in enumerate(active):
                    decision = choices[pos] if controller == "network" else baseline_decision(envs[i], controller)
                    observations[i], _, terminated, truncated = envs[i].step(decision)
                    previous[i] = decision
                    if terminated or truncated:
                        batch_rows[i] = {"seed": int(batch_seeds[i]), **envs[i].episode_summary()}
                    else:
                        remaining.append(i)
                active = remaining
            rows.extend(batch_rows)
    finally:
        if model is not None:
            model.train(was_training)

    return summarize_episodes(rows), rows


def summarize_episodes(rows):
    """Agrège les métriques moyennes sur un ensemble d'épisodes terminés."""
    n = len(rows)
    meals = sum(row["meals"] for row in rows)
    drinks = sum(row["drinks"] for row in rows)
    return {
        "episodes": n,
        "survival_rate": sum(row["survived"] for row in rows) / n,
        "mean_steps": sum(row["steps"] for row in rows) / n,
        "mean_reward": sum(row["reward"] for row in rows) / n,
        "mean_reward_per_step": sum(row["reward_per_step"] for row in rows) / n,
        "mean_move_fraction": sum(row["move_fraction"] for row in rows) / n,
        "mean_meals": meals / n,
        "mean_drinks": drinks / n,
        "mean_arrival_margin": (
            sum((row["mean_arrival_margin"] or 0) * row["meals"] for row in rows) / meals
            if meals else None
        ),
        "mean_drinking_margin": (
            sum((row["mean_drinking_margin"] or 0) * row["drinks"] for row in rows) / drinks
            if drinks else None
        ),
        "hunger_deaths": sum(row["death_cause"] == "hunger" for row in rows),
        "thirst_deaths": sum(row["death_cause"] == "thirst" for row in rows),
        "both_deaths": sum(row["death_cause"] == "hunger+thirst" for row in rows),
    }


def main():
    args = parse_evaluation_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)

    model, checkpoint = (
        load_decision(args.checkpoint, device) if args.controller == "network" else (None, None)
    )
    cfg = checkpoint["config"] if checkpoint else {}
    reward_death = args.reward_death if args.reward_death is not None else cfg.get("reward_death", REWARD_DEATH)
    reward_shaping = cfg.get("reward_shaping", False)
    visibility_weight = cfg.get("visibility_weight", 0.0)
    gamma = cfg.get("gamma", 1.0) if reward_shaping else 1.0
    vision_radius = args.vision_radius if args.vision_radius is not None else getattr(model, "vision_radius", 63)

    metrics, rows = evaluate_decision(
        model,
        range(args.seed_start, args.seed_start + args.episodes),
        args.max_steps,
        device,
        args.navigation,
        controller=args.controller,
        reward_death=reward_death,
        reward_shaping=reward_shaping,
        gamma=gamma,
        vision_radius=vision_radius,
        visibility_weight=visibility_weight,
    )
    result = {
        "protocol": {
            "controller": args.controller,
            "seed_start": args.seed_start,
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "vision_radius": vision_radius,
            "checkpoint": str(args.checkpoint) if checkpoint else None,
            "checkpoint_step": checkpoint["step"] if checkpoint else None,
        },
        "summary": metrics,
        "episodes": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
