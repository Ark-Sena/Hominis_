import csv
import json
import random
from collections import deque
from copy import deepcopy
from multiprocessing import get_context
from os import cpu_count

import matplotlib
import numpy as np
import torch
from tqdm.rich import tqdm

from decision_config import (
    DISTILLATION_WEIGHT,
    GRADIENT_CLIP,
    N_STEP,
    TRAINING_SEED_COUNT,
    VALIDATION_SEED_START,
    parse_args,
    training_config,
)
from environment import DecisionEnv
from evaluate_decision import evaluate_parallel, init_worker
from model import choose_decision, load_decision, save_checkpoint
from plot import save_curves
from replay import ReplayBuffer, compute_loss, needs_search

matplotlib.use("Agg")


def write_csv_row(output, name, row):
    path = output / f"{name}.csv"
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_progress(output, step, updates, loss, epsilon, distillation_loss):
    dqn_loss = (loss - distillation_loss) if loss is not None else None
    write_csv_row(output, "progress", {
        "step": step,
        "updates": updates,
        "loss": loss,
        "epsilon": epsilon,
        "dqn_loss": dqn_loss,
        "distillation_loss": distillation_loss if loss is not None else None,
    })


def available_decisions(env):
    """Actions autorisées pour l'exploration : attendre, ressources visibles et directions dans la grille."""
    choices = [0] + [i + 1 for i in range(4) if env.resource_visible(i)]
    x, y = env.simulation.agent_position
    for action, inside in ((5, y > 0), (6, y < 63), (7, x > 0), (8, x < 63)):
        if inside:
            choices.append(action)
    return choices


def store_n_step(replay, pending, transition, gamma, finished=False):
    """Accumule jusqu'à N_STEP récompenses actualisées avant d'insérer la transition dans le replay."""
    pending.append(transition)
    if len(pending) < N_STEP and not finished:
        return
    while pending:
        obs, action = pending[0][:2]
        next_obs, terminated = pending[-1][3:]
        total_reward = sum((gamma ** i) * item[2] for i, item in enumerate(pending))
        replay.add(obs, action, total_reward, next_obs, terminated, duration=len(pending))
        pending.popleft()
        if not finished:
            break


def compute_distillation_loss(model, teacher, batch):
    """Préserve les scores du modèle initial sur les situations où nourriture et eau sont visibles."""
    observations = batch["observations"][~needs_search(batch["observations"])]
    if len(observations) == 0:
        return observations.new_zeros(())
    with torch.no_grad():
        teacher_values = teacher(observations)
    student_values = model(observations)
    valid = torch.isfinite(teacher_values)
    return DISTILLATION_WEIGHT * torch.nn.functional.smooth_l1_loss(
        student_values[valid], teacher_values[valid]
    )


def update_model(model, target_model, teacher, optimizer, batch, gamma):
    dqn_loss = compute_loss(model, target_model, batch, gamma)
    guide_loss = compute_distillation_loss(model, teacher, batch)
    total_loss = dqn_loss + guide_loss
    if not torch.isfinite(total_loss):
        raise FloatingPointError("La loss du décideur n'est plus finie.")
    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRADIENT_CLIP)
    optimizer.step()
    return total_loss.item(), guide_loss.item()


def validate_model(pool, model, config, args, step):
    """Lance la validation parallèle sur les seeds réservées et renvoie les métriques."""
    seeds = range(VALIDATION_SEED_START, VALIDATION_SEED_START + args.eval_episodes)
    metrics, _ = evaluate_parallel(
        pool,
        model,
        config,
        seeds,
        max_steps=args.eval_max_steps,
        device=args.device,
        navigation=args.navigation,
        vision_radius=args.vision_radius,
        reward_death=args.reward_death,
        reward_shaping=True,
        gamma=args.gamma,
        visibility_weight=args.visibility_weight,
    )
    metrics.update(step=step, max_steps=args.eval_max_steps, vision_radius=args.vision_radius)
    write_csv_row(args.output, "evaluation", {"step": step, **metrics})
    return metrics


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    replay_rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    # Chargement du décideur de départ, de sa copie cible (DQN) et du guide figé (distillation)
    model, checkpoint = load_decision(args.init_from, device)
    if not model.search_actions:
        raise ValueError("La reprise demande un décideur avec actions de recherche (24 -> 9).")
    model.train()
    target_model = deepcopy(model).requires_grad_(False).eval()
    teacher = deepcopy(model).requires_grad_(False).eval()
    pretraining_steps = checkpoint["config"].get("pretraining_steps", 0) + checkpoint["step"]

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    replay = ReplayBuffer(args.buffer_size, observation_size=model.layers[0].in_features)
    pending = deque()
    env = DecisionEnv(
        args.navigation,
        max_steps=args.max_steps,
        reward_death=args.reward_death,
        gamma=args.gamma,
        reward_shaping=True,
        search_actions=True,
        vision_radius=args.vision_radius,
        visibility_weight=args.visibility_weight,
    )

    config = training_config(args, pretraining_steps)
    args.output.mkdir(parents=True, exist_ok=False)
    config_path = args.output / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    completed = updates = episodes = last_log = loss_count = 0
    loss_sum = guide_sum = 0.0
    mean_loss = validation = best_quality = None
    status = "failed"

    workers = min(8, max(1, (cpu_count() or 1) - 1))
    pool = get_context("spawn").Pool(workers, initializer=init_worker)
    bar = tqdm(total=args.steps, desc="DQN survie", unit="pas")

    try:
        # Validation initiale avant toute mise à jour
        bar.set_description("Validation initiale...")
        validation = validate_model(pool, model, config, args, step=0)
        best_quality = (validation["survival_rate"], validation["mean_steps"])
        save_checkpoint(args.output / "model.pt", model, config, 0, validation)

        world_seed = rng.randrange(TRAINING_SEED_COUNT)
        observation = env.reset(world_seed)
        previous_decision = 0

        for step in range(1, args.steps + 1):
            if rng.random() < args.epsilon:
                decision = rng.choice(available_decisions(env))
            else:
                decision = choose_decision(model, observation, device, previous_decision)

            next_observation, reward, terminated, truncated = env.step(decision)
            store_n_step(
                replay,
                pending,
                (observation, decision, reward, next_observation, terminated),
                args.gamma,
                finished=terminated or truncated or step == args.steps,
            )
            observation = next_observation
            previous_decision = decision
            completed = step

            if terminated or truncated:
                episodes += 1
                write_csv_row(args.output, "episodes", {
                    "step": step, "episode": episodes, "seed": world_seed, **env.episode_summary()
                })
                world_seed = rng.randrange(TRAINING_SEED_COUNT)
                observation = env.reset(world_seed)
                previous_decision = 0

            if step >= args.warmup and step % args.train_every == 0 and replay.size >= args.batch_size:
                batch = replay.sample(args.batch_size, replay_rng, device)
                total_loss, guide_loss = update_model(
                    model, target_model, teacher, optimizer, batch, args.gamma
                )
                updates += 1
                loss_sum += total_loss
                guide_sum += guide_loss
                loss_count += 1
                if updates % args.target_every == 0:
                    target_model.load_state_dict(model.state_dict())

            if step % args.log_every == 0 or step == args.steps:
                mean_loss = loss_sum / loss_count if loss_count else None
                mean_guide = guide_sum / loss_count if loss_count else 0.0
                write_progress(args.output, step, updates, mean_loss, args.epsilon, mean_guide)
                loss_sum = guide_sum = 0.0
                loss_count = 0
                last_log = step

            if step % args.eval_every == 0 or step == args.steps:
                bar.set_description(f"Validation au pas {step}...")
                validation = validate_model(pool, model, config, args, step)
                quality = (validation["survival_rate"], validation["mean_steps"])
                if quality > best_quality:
                    best_quality = quality
                    save_checkpoint(args.output / "model.pt", model, config, step, validation)
                save_checkpoint(args.output / "latest.pt", model, config, step, validation)
                save_curves(args.output)

            if step % args.log_every == 0 or step % args.eval_every == 0 or step == args.steps:
                loss_txt = f"{mean_loss:.5f}" if mean_loss is not None else "--"
                surv_txt = f"v{args.vision_radius}={100 * validation['survival_rate']:.1f}%"
                bar.set_description(f"DQN loss={loss_txt} eps={args.epsilon:.2f} {surv_txt}")
            bar.update(1)

        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        pool.terminate()
        pool.join()
        if completed != last_log:
            final_loss = loss_sum / loss_count if loss_count else None
            final_guide = guide_sum / loss_count if loss_count else 0.0
            write_progress(args.output, completed, updates, final_loss, args.epsilon, final_guide)
        config.update(status=status, completed_steps=completed, updates=updates)
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        final_val = validation if validation and validation["step"] == completed else None
        save_checkpoint(args.output / "latest.pt", model, config, completed, final_val)
        save_curves(args.output)
        bar.close()


if __name__ == "__main__":
    run(parse_args())
