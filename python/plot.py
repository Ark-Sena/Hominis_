import argparse
import csv
from pathlib import Path


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        # Une ligne incomplete peut etre en cours d'ecriture pendant --watch.
        return [row for row in csv.DictReader(file) if None not in row.values()]


def draw_curves(directory, figure):
    progress = read_rows(directory / "progress.csv")
    validation = read_rows(directory / "evaluation.csv")
    figure.clear()
    if not validation:
        figure.suptitle(f"En attente de la première évaluation — {directory.name}")
        return
    axes = figure.subplots(2, 2)
    figure.suptitle(f"Décision DQN — {directory.name}")
    loss_rows = [row for row in progress if row["loss"]]
    distillation = any(row.get("distillation_loss") for row in loss_rows)
    axes[0, 0].plot(
        [int(row["step"]) for row in loss_rows],
        [float(row["loss"]) for row in loss_rows],
        label="Totale" if distillation else None,
    )
    if distillation:
        for field, label in (("dqn_loss", "DQN"), ("distillation_loss", "Distillation")):
            rows = [row for row in loss_rows if row.get(field)]
            axes[0, 0].plot([int(row["step"]) for row in rows],
                            [float(row[field]) for row in rows], label=label)
        axes[0, 0].legend()
    axes[0, 0].set(title="Loss moyenne du décideur", ylabel="Smooth L1")
    radii = sorted({row.get("vision_radius", "") for row in validation})
    for radius in radii:
        rows = [row for row in validation if row.get("vision_radius", "") == radius]
        steps = [int(row["step"]) for row in rows]
        label = "Vision globale" if radius == "63" else f"Vision {radius}" if radius else None
        axes[0, 1].plot(steps, [100 * float(row["survival_rate"]) for row in rows], marker="o", label=label)
        axes[1, 0].plot(steps, [100 * float(row["mean_move_fraction"]) for row in rows], marker="o", label=label)
        axes[1, 1].plot(steps, [float(row["mean_reward_per_step"]) for row in rows], marker="o", label=label)
    if radii != [""]:
        for axis in (axes[0, 1], axes[1, 0], axes[1, 1]):
            axis.legend()
    limit = validation[0].get("max_steps") if validation else None
    axes[0, 1].set(
        title=f"Survie à {int(limit):,} pas".replace(",", " ") if limit else "Survie à la limite de validation",
        ylabel="Épisodes survivants (%)",
        ylim=(-2, 102),
    )
    axes[1, 0].set(
        title="Part des pas avec une tentative de déplacement",
        ylabel="Tentatives (%)",
        ylim=(-2, 102),
    )
    axes[1, 1].set(
        title="Récompense moyenne par pas en validation", ylabel="Récompense / pas"
    )
    for axis in axes.flat:
        axis.set_xlabel("Pas de simulation d'entraînement")
        axis.grid(alpha=0.25)


def save_curves(directory):
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(12, 8), layout="constrained")
    try:
        draw_curves(directory, figure)
        figure.savefig(directory / "curves.png", dpi=150)
    finally:
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description="Afficher les courbes Matplotlib d'un entrainement."
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Actualiser la fenetre toutes les 2 secondes.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Enregistrer curves.png sans ouvrir de fenetre.",
    )
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error("Le dossier de l'entrainement n'existe pas encore.")
    if args.watch and args.no_show:
        parser.error("Choisir --watch ou --no-show.")
    if args.no_show:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.no_show:
        save_curves(args.directory)
        return
    figure = plt.figure(figsize=(12, 8), layout="constrained")
    draw_curves(args.directory, figure)
    if args.watch:
        plt.show(block=False)
        while plt.fignum_exists(figure.number):
            draw_curves(args.directory, figure)
            figure.canvas.draw_idle()
            plt.pause(2)
    else:
        figure.savefig(args.directory / "curves.png", dpi=150)
        plt.show()


if __name__ == "__main__":
    main()
