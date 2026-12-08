# Hominis — Survie par apprentissage par renforcement (DQN)

Simulation d'un agent sur une grille 64 × 64 devant gérer deux besoins vitaux (faim et soif) avec deux sources de nourriture et deux sources d'eau. Chaque besoin augmente de 1 par pas et entraîne la mort à 200 ; consommer une ressource remet le besoin associé à zéro et la ressource réapparaît ailleurs après 50 pas.

L'architecture repose sur deux petits réseaux de neurones :
- **Navigateur figé (`4 → 32 → 32 → 4`)** : pré-entraîné par curriculum, il renvoie la direction à suivre vers une cible donnée.
- **Décideur (`20 → 32 → 32 → 5` en vision globale, `24 → 32 → 32 → 9` en vision limitée)** : choisit à chaque pas entre attendre, viser l'une des quatre ressources visibles ou effectuer un pas d'exploration (haut, bas, gauche, droite). Ses scores sont moyennés sur les 8 symétries du problème (permutations N1↔N2, E1↔E2 et faim↔soif) et stabilisés par une hystérésis de `0.02`.

## Principaux résultats (100 000 seeds de test)

- **Vision globale (horizon 10 000 pas)** : **94,33 %** de survie (`models/decision-symetrie-reference.txt`).
- **Vision limitée, rayon 62 (horizon 5 000 pas)** : **93,71 %** de survie (`models/decision-recherche-reference.txt`).
- **Vision limitée, rayon 60 (horizon 5 000 pas)** : **89,30 %** de survie (`models/decision-recherche-rayon60.txt`).

## Installation et compilation

Prérequis : Python 3.12 (x64), CMake 3.25+ et Visual Studio 2022 (C++20).

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r python/requirements.txt

$venvPython = (Resolve-Path .\.venv\Scripts\python.exe).Path
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DHOMINIS_BUILD_PYTHON=ON "-DPython3_EXECUTABLE=$venvPython"
cmake --build build --config Release --parallel 8
```

La compilation génère le module Python `hominis_navigation` dans `python/` ainsi que le viewer graphique `build/Release/Hominis.exe` (SDL3 + ImGui), en copiant automatiquement le dossier `models/`.

## Modèles fournis

Le visualiseur propose **Double DQN - rayon 60** et charge `models/decision-recherche-rayon60-double-dqn.txt`. Les références globale, rayon 62 et rayon 60 restent disponibles dans le menu.

- `models/checkpoints/navigation-reference.pt` contient les poids PyTorch du navigateur figé utilisés par les tests de navigation.
- `models/checkpoints/decision-recherche-rayon62.pt` contient le décideur de référence en vision limitée. Il peut servir de départ pour reproduire une reprise au rayon 60.
- `models/checkpoints/decision-recherche-rayon60-double-dqn.pt` contient les poids PyTorch du modèle Double DQN au rayon 60.

## Entraînement, suivi et évaluation

Lancer un entraînement Double DQN (n-step 5, reward shaping, distillation et validation parallèle) :

```powershell
& .\.venv\Scripts\python.exe -B python/train_decision.py --init-from models\checkpoints\decision-recherche-rayon62.pt --vision-radius 60 --steps 100000 --max-steps 5000 --output runs\mon-essai-rayon60
```

Suivre les courbes de loss et de survie en direct dans un second terminal :

```powershell
& .\.venv\Scripts\python.exe -B python\plot.py runs\mon-essai-rayon60 --watch
```

Évaluer un checkpoint sans apprentissage (1 000 seeds à partir de 3 000 000 par défaut) :

```powershell
& .\.venv\Scripts\python.exe -B python\evaluate_decision.py --checkpoint models\checkpoints\decision-recherche-rayon60-double-dqn.pt --output runs\eval-rayon60.json
```

Pour exporter un nouveau modèle vers le viewer SDL3, exécuter `export_decision()` puis relancer `cmake --build build --config Release --parallel 8`.

## Structure du code

| Fichier | Rôle |
| --- | --- |
| `src/world.hpp` / `world.cpp` | Grille 64 × 64, ressources, besoins, réapparitions et déplacements. |
| `src/frozen_navigation.hpp` / `frozen_navigation.cpp` | Inférence C++ des deux réseaux exportés (`V2`, `V3`, `V5`). |
| `src/bindings.cpp` | Interface C++ / Python via `pybind11`. |
| `src/main.cpp` | Viewer interactif SDL3 + ImGui (choix du modèle, seed, pause, pas à pas). |
| `python/decision_config.py` | Constantes, structure des observations, hyperparamètres et arguments CLI. |
| `python/environment.py` | Environnement RL (`DecisionEnv`), observations masquées et reward shaping. |
| `python/model.py` | `DecisionNetwork` (8 symétries), `QNetwork`, checkpoints et export texte. |
| `python/replay.py` | Mémoire circulaire rééquilibrée et loss Double DQN (n-step). |
| `python/evaluate_decision.py` | Évaluation par lots et en parallèle sur plusieurs processus. |
| `python/train_decision.py` | Boucle d'entraînement Double DQN + distillation + validation parallèle. |
| `python/plot.py` | Génération de `curves.png` et suivi temps réel (`--watch`). |

## Tests

Les tests du monde se lancent avec `python -B -m unittest discover -s tests -p test_food.py` dans l’environnement installé ci-dessus. La suite historique `tests/test_decision.py` a des imports et des dépendances vers d’anciens essais qui restent à adapter à cette version.
