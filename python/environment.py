import math

import numpy as np

try:
    import hominis_navigation as native
except ImportError as error:
    raise ImportError(
        "Le module C++ hominis_navigation est introuvable. Compiler la cible avec CMake (voir README.md)."
    ) from error

from decision_config import (
    MAX_HUNGER,
    MAX_THIRST,
    NAVIGATION,
    RESOURCES_START,
    REWARD_ALIVE,
    REWARD_DEATH,
)


class DecisionEnv:
    """Environnement Python autour de la simulation C++ et du navigateur figé."""

    def __init__(
        self,
        navigation_path=NAVIGATION,
        max_steps=2000,
        reward_death=REWARD_DEATH,
        gamma=1.0,
        reward_shaping=False,
        search_actions=False,
        vision_radius=63,
        visibility_weight=0.0,
    ):
        self.navigation = native.FrozenNavigationAgent(navigation_path)
        self.simulation = native.FoodSimulation(0)
        self.max_steps = max_steps
        self.reward_death = float(reward_death)
        self.gamma = gamma
        self.reward_shaping = reward_shaping
        self.search_actions = search_actions
        self.vision_radius = vision_radius
        self.visibility_weight = float(visibility_weight)
        self.finished = True

    def distance(self, resource_index=0):
        """Distance de Manhattan à une ressource disponible (inf si en réapparition)."""
        if self.simulation.respawn_timers[resource_index] > 0:
            return math.inf
        ax, ay = self.simulation.agent_position
        tx, ty = self.simulation.resource_positions[resource_index]
        return abs(tx - ax) + abs(ty - ay)

    def resource_visible(self, index):
        """Indique si la ressource est présente et dans le carré de vision."""
        if self.simulation.respawn_timers[index] > 0:
            return False
        ax, ay = self.simulation.agent_position
        tx, ty = self.simulation.resource_positions[index]
        return max(abs(tx - ax), abs(ty - ay)) <= self.vision_radius

    def reset(self, seed):
        self.simulation.reset(int(seed))
        self.reward_sum = 0.0
        self.arrival_margin_sum = 0
        self.drinking_margin_sum = 0
        self.finished = False
        return self.observation()

    def observation(self):
        values = np.array(self.simulation.observation(), dtype=np.float32)
        if not self.search_actions:
            return values
        visible = [self.resource_visible(i) for i in range(4)]
        if self.vision_radius < 63:
            # Masquer position, distance et délai de réapparition des ressources hors champ
            for i, seen in enumerate(visible):
                if not seen:
                    start = RESOURCES_START + 3 * i
                    values[start:start + 3] = 0.0
                    values[16 + i] = 0.0
        return np.concatenate((values, np.array(visible, dtype=np.float32)))

    def potential(self):
        """Potentiel Phi(s) utilisé pour le potential-based reward shaping."""
        hunger = self.simulation.hunger / MAX_HUNGER
        thirst = self.simulation.thirst / MAX_THIRST
        phi = -(hunger ** 2 + thirst ** 2)
        if self.visibility_weight and self.vision_radius < 63:
            food_visible = any(self.resource_visible(i) for i in (0, 1))
            water_visible = any(self.resource_visible(i) for i in (2, 3))
            phi += self.visibility_weight * (hunger * food_visible + thirst * water_visible)
        return phi

    def step(self, decision):
        if self.finished:
            raise RuntimeError("Appeler reset() avant de commencer un nouvel épisode.")
        prev_phi = self.potential() if self.reward_shaping else 0.0
        prev_hunger = self.simulation.hunger
        prev_thirst = self.simulation.thirst
        prev_drinks = self.simulation.drinks

        ate = False
        if decision == 0:
            self.simulation.wait()
        elif decision > 4:
            # Actions 5..8 : déplacement libre de recherche (haut, bas, gauche, droite)
            self.simulation.step(decision - 5)
        elif not self.resource_visible(decision - 1):
            self.simulation.step(native.STAY)
        else:
            action = self.navigation.choose_resource_action(self.simulation, decision - 1)
            ate = self.simulation.step(action)

        if ate:
            self.arrival_margin_sum += MAX_HUNGER - prev_hunger - 1
        if self.simulation.drinks > prev_drinks:
            self.drinking_margin_sum += MAX_THIRST - prev_thirst - 1

        terminated = not self.simulation.alive
        truncated = self.simulation.steps >= self.max_steps and not terminated
        reward = self.reward_death if terminated else REWARD_ALIVE
        if self.reward_shaping:
            # À la mort, le potentiel suivant est nul ; sur troncature temporelle, on le conserve
            next_phi = 0.0 if terminated else self.potential()
            reward += self.gamma * next_phi - prev_phi

        self.reward_sum += reward
        self.finished = terminated or truncated
        return self.observation(), reward, terminated, truncated

    def episode_summary(self):
        sim = self.simulation
        steps = sim.steps
        hunger_dead = sim.hunger >= MAX_HUNGER
        thirst_dead = sim.thirst >= MAX_THIRST
        if hunger_dead and thirst_dead:
            death_cause = "hunger+thirst"
        elif hunger_dead:
            death_cause = "hunger"
        elif thirst_dead:
            death_cause = "thirst"
        else:
            death_cause = None

        summary = {
            "steps": steps,
            "survived": int(sim.alive),
            "moves": sim.moves,
            "move_fraction": sim.moves / steps if steps else 0.0,
            "meals": sim.meals,
            "drinks": sim.drinks,
            "reward": self.reward_sum,
            "reward_per_step": self.reward_sum / steps if steps else 0.0,
            "mean_arrival_margin": self.arrival_margin_sum / sim.meals if sim.meals else None,
            "mean_drinking_margin": self.drinking_margin_sum / sim.drinks if sim.drinks else None,
            "death_cause": death_cause,
        }
        if self.search_actions:
            summary["vision_radius"] = self.vision_radius
        return summary
