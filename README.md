# Hominis — Survie par apprentissage par renforcement

Hominis est un projet **Learning Worlds** de Deep Learning. Un agent doit survivre sur une grille de 64 × 64 cases en gérant sa faim et sa soif. Le monde contient deux ressources de chaque type. Chaque besoin augmente de 1 par pas et l’agent meurt si l’un des besoins atteint 200. Consommer remet le besoin correspondant à zéro et la ressource réapparaît après 50 pas.

L’agent combine deux réseaux de neurones.

- **Navigateur figé (`4 → 32 → 32 → 4`)**. Entraîné par curriculum, il choisit la direction vers la cible que lui indique le décideur.
- **Décideur (`20 → 32 → 32 → 5` en vision globale, `24 → 32 → 32 → 9` en vision limitée)**. Il choisit à chaque pas d’attendre, de viser une ressource disponible ou, en vision limitée, de se déplacer dans l’une des quatre directions cardinales. Les scores sont moyennés sur huit symétries et le changement de cible suit une hystérésis de `0.02`.

## Compiler et lancer sous Windows

Prérequis Windows x64, Python 3.12, CMake 3.25 ou supérieur, et Visual Studio 2022 avec la charge de travail **Développement Desktop en C++**. Exécuter les commandes depuis la racine du dépôt dans PowerShell.

```powershell
py -3.12 -m venv .venv
$hominisPython = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $hominisPython -m pip install -r python/requirements.txt

cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DHOMINIS_BUILD_PYTHON=ON "-DPython3_EXECUTABLE=$hominisPython"
cmake --build build --config Release --parallel 8
& .\build\Release\Hominis.exe
```

CMake compile le moteur C++20, génère le module Python `hominis_navigation` et copie les poids à côté de l’exécutable. Le visualiseur SDL3 / ImGui permet de choisir un modèle et une graine, de mettre la simulation en pause et d’avancer pas à pas. Pour essayer les derniers poids, sélectionner **Double DQN - rayon 60**.

## Modèles et résultats

La survie correspond à la proportion d’épisodes qui atteignent l’horizon indiqué.

| Modèle dans le visualiseur | Horizon (pas) | Survie | Évaluation |
| --- | ---: | ---: | --- |
| [Référence globale](models/decision-symetrie-reference.txt) | 10 000 | 94,33 % | 100 000 graines de test |
| [Référence rayon 62](models/decision-recherche-reference.txt) | 5 000 | 93,71 % | 100 000 graines de test |
| [Essai rayon 60](models/decision-recherche-rayon60.txt) | 5 000 | 89,30 % | 100 000 graines de test |
| [Double DQN - rayon 60](models/decision-recherche-rayon60-double-dqn.txt) | 5 000 | 94,6 % | 500 graines de validation |
| Double DQN - rayon 60 | 5 000 | 93,5 % | 1 000 graines de test, avec la commande ci-dessous |

Les checkpoints PyTorch fournis sont le [navigateur figé](models/checkpoints/navigation-reference.pt), le [décideur de référence au rayon 62](models/checkpoints/decision-recherche-rayon62.pt) et le [Double DQN au rayon 60](models/checkpoints/decision-recherche-rayon60-double-dqn.pt).

## Évaluer le Double DQN

La commande évalue les 1 000 graines à partir de `3 000 000` et enregistre le résumé et le détail des épisodes dans un fichier JSON.

```powershell
& .\.venv\Scripts\python.exe -B python/evaluate_decision.py --checkpoint models/checkpoints/decision-recherche-rayon60-double-dqn.pt --output runs/eval-rayon60.json
```

## Reprendre l’entraînement

Cette commande part du décideur de référence au rayon 62 et l’entraîne au rayon 60 avec Double DQN, des retours sur cinq pas, du *reward shaping* et de la distillation. Le dossier de sortie doit être nouveau.

```powershell
& .\.venv\Scripts\python.exe -B python/train_decision.py --init-from models/checkpoints/decision-recherche-rayon62.pt --vision-radius 60 --steps 100000 --max-steps 5000 --output runs/mon-essai-rayon60
```

Le dossier contient `model.pt`, retenu selon la validation, `latest.pt`, les poids finaux, et `curves.png`. Pour suivre les courbes pendant l’entraînement, ouvrir un second terminal à la racine du dépôt.

```powershell
& .\.venv\Scripts\python.exe -B python/plot.py runs/mon-essai-rayon60 --watch
```

### Essayer une reprise dans le visualiseur

Le visualiseur charge ses modèles au démarrage. Cet export remplace les poids de l’entrée **Double DQN - rayon 60** dans le dossier du build. Relancer ensuite `Hominis.exe`.

```powershell
@'
from pathlib import Path
import sys

sys.path.insert(0, "python")
from model import export_decision, load_decision

checkpoint = Path("runs/mon-essai-rayon60/model.pt")
model, _ = load_decision(checkpoint, "cpu")
export_decision(Path("build/Release/models/decision-recherche-rayon60-double-dqn.txt"), model)
'@ | & .\.venv\Scripts\python.exe -B -
```

## Structure du code

| Fichier | Rôle |
| --- | --- |
| `src/world.hpp` / `src/world.cpp` | Grille, ressources, besoins, réapparitions et déplacements. |
| `src/frozen_navigation.hpp` / `src/frozen_navigation.cpp` | Inférence C++ du navigateur et du décideur. |
| `src/bindings.cpp` | Interface C++ / Python via `pybind11`. |
| `src/main.cpp` | Visualiseur interactif SDL3 / ImGui. |
| `python/decision_config.py` / `python/environment.py` | Configuration, observations, actions et récompenses. |
| `python/model.py` / `python/replay.py` | Réseaux, checkpoints, export et mémoire d’expérience. |
| `python/train_decision.py` | Entraînement Double DQN, distillation et validation parallèle. |
| `python/evaluate_decision.py` | Évaluation des politiques et des stratégies de référence. |
| `python/plot.py` | Génération et suivi des courbes. |
