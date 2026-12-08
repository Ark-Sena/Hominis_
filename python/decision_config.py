import argparse
from pathlib import Path

from hominis_navigation import MAX_HUNGER, MAX_THIRST

ROOT = Path(__file__).resolve().parents[1]
NAVIGATION = ROOT / "models/navigation-reference.txt"

# Règles de l'environnement et récompenses
FOOD_COUNT = 2
WATER_COUNT = 2
RESPAWN_DELAY = 50
REWARD_ALIVE = 0.01
REWARD_DEATH = -25.0
MOVE_COST = 0.0

# Réglages DQN, hystérésis et shaping
N_STEP = 5
GRADIENT_CLIP = 10.0
HYSTERESIS_MARGIN = 0.02
VISIBILITY_WEIGHT = 0.1
DISTILLATION_WEIGHT = 1.0
THRESHOLD_MARGIN = 10

# Plages de seeds disjointes (entraînement / validation / test)
TRAINING_SEED_COUNT = 1_000_000
VALIDATION_SEED_START = 1_000_000
TEST_SEED_START = 3_000_000

# Structure de l'observation (20 valeurs de base + 4 visibilités en mode recherche) :
#   [0:2]   position de l'agent (x, y) normalisée sur [0, 1]
#   [2:4]   faim et soif normalisées sur [0, 1]
#   [4:16]  4 ressources × (x, y, distance) : N1, N2, E1, E2
#   [16:20] compteurs de réapparition des 4 ressources
#   [20:24] visibilité (0 ou 1) des 4 ressources
AGENT_X, AGENT_Y = 0, 1
HUNGER_IDX, THIRST_IDX = 2, 3
RESOURCES_START = 4
RESPAWN_SLICE = slice(16, 20)
VISIBLE_SLICE = slice(20, 24)

# Réglages par défaut d'un entraînement
TRAINING_DEFAULTS = {
    "steps": 100_000,
    "seed": 0,
    "max_steps": 5_000,
    "learning_rate": 1e-5,
    "gamma": 0.995,
    "reward_death": REWARD_DEATH,
    "batch_size": 128,
    "buffer_size": 50_000,
    "warmup": 2_000,
    "train_every": 4,
    "target_every": 1_000,
    "epsilon": 0.05,
    "eval_every": 10_000,
    "eval_episodes": 500,
    "eval_max_steps": 5_000,
    "log_every": 500,
}


def training_config(args, pretraining_steps=0):
    """Construit le dictionnaire de configuration enregistré dans config.json et les checkpoints."""
    config = vars(args).copy()
    for key in ("output", "navigation", "init_from"):
        config[key] = str(config[key])
    config.update(
        status="running",
        algorithm="double_dqn",
        pretraining_steps=pretraining_steps,
        max_hunger=MAX_HUNGER,
        max_thirst=MAX_THIRST,
        reward_alive=REWARD_ALIVE,
        move_cost=MOVE_COST,
        hysteresis_margin=HYSTERESIS_MARGIN,
        n_step=N_STEP,
        reward_shaping=True,
        search_actions=True,
        distillation_weight=DISTILLATION_WEIGHT,
    )
    return config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Entraîner le décideur de survie en vision limitée avec un navigateur figé."
    )
    parser.add_argument("--output", type=Path, required=True, help="Dossier de sortie (doit être inexistant).")
    parser.add_argument("--init-from", type=Path, required=True, help="Checkpoint .pt à reprendre.")
    parser.add_argument("--vision-radius", type=int, default=62, help="Rayon de vision (0 à 62).")
    parser.add_argument("--steps", type=int, help="Nombre de pas d'entraînement.")
    parser.add_argument("--max-steps", type=int, help="Nombre maximal de pas par épisode.")
    parser.set_defaults(
        **TRAINING_DEFAULTS,
        device="cpu",
        navigation=NAVIGATION,
        food_count=FOOD_COUNT,
        water_count=WATER_COUNT,
        respawn_delay=RESPAWN_DELAY,
        visibility_weight=VISIBILITY_WEIGHT,
    )
    args = parser.parse_args(argv)
    if args.steps < 1 or args.max_steps < 1:
        parser.error("Le nombre de pas et la durée des épisodes doivent être positifs.")
    if not 0 <= args.vision_radius < 63:
        parser.error("Le rayon de vision doit être compris entre 0 et 62.")
    if args.output.exists():
        parser.error("Le dossier de sortie existe déjà.")
    if not args.init_from.is_file():
        parser.error("Le checkpoint --init-from est introuvable.")
    return args


def parse_evaluation_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Évaluer le décideur de survie (ou une baseline) sans apprentissage."
    )
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint .pt à évaluer.")
    parser.add_argument(
        "--controller",
        choices=["network", "always-advance", "threshold"],
        default="network",
    )
    parser.add_argument("--output", type=Path, required=True, help="Fichier JSON de sortie.")
    parser.set_defaults(
        episodes=1000,
        seed_start=TEST_SEED_START,
        max_steps=TRAINING_DEFAULTS["eval_max_steps"],
        device="cpu",
        navigation=NAVIGATION,
        reward_death=None,
        vision_radius=None,
    )
    args = parser.parse_args(argv)
    if args.controller == "network" and args.checkpoint is None:
        parser.error("Le contrôleur network demande --checkpoint.")
    return args
