from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import hominis_navigation as native
from model import load_model


class ThirstTests(unittest.TestCase):
    def test_each_resource_resets_only_its_need_including_the_last_tick(self):
        for action, hunger, thirst, expected in [
            (3, 199, 100, (0, 101, 1, 0, True)),
            (1, 100, 199, (101, 0, 0, 1, True)),
            (3, 199, 199, (0, 200, 1, 0, False)),
            (1, 199, 199, (200, 0, 0, 1, False)),
        ]:
            with self.subTest(action=action, hunger=hunger, thirst=thirst):
                simulation = native.FoodSimulation(0)
                simulation.reset_at(0, (0, 0), [(1, 0), (2, 0), (0, 1), (0, 2)], hunger, thirst)
                ate = simulation.step(action)
                self.assertEqual(ate, action == 3)
                self.assertEqual((simulation.hunger, simulation.thirst, simulation.meals,
                                  simulation.drinks, simulation.alive), expected)

    def test_wait_increases_both_needs_and_death_stops_time(self):
        simulation = native.FoodSimulation(42)
        simulation.reset(42, hunger=199, thirst=199)
        positions = simulation.resource_positions
        simulation.wait()
        self.assertEqual((simulation.hunger, simulation.thirst, simulation.alive), (200, 200, False))
        simulation.wait()
        simulation.step(3)
        self.assertEqual(simulation.steps, 1)
        self.assertEqual(simulation.resource_positions, positions)
        simulation.reset(42)
        self.assertEqual((simulation.hunger, simulation.thirst, simulation.meals,
                          simulation.drinks, simulation.steps), (0, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            simulation.reset(0, thirst=200)
        self.assertEqual(simulation.seed, 42)

    def test_four_independent_cooldowns_and_free_respawn_positions(self):
        simulation = native.FoodSimulation(0)
        simulation.reset_at(0, (0, 0), [(1, 0), (2, 0), (3, 0), (4, 0)])
        for _ in range(4):
            simulation.step(3)
        self.assertEqual(simulation.respawn_timers, [47, 48, 49, 50])
        self.assertEqual(simulation.resource_positions, [(-1, -1)] * 4)
        self.assertEqual((simulation.meals, simulation.drinks, simulation.hunger, simulation.thirst),
                         (2, 2, 2, 0))
        for elapsed in range(1, 51):
            simulation.wait()
            self.assertEqual(simulation.respawn_timers, [max(0, delay - elapsed) for delay in (47, 48, 49, 50)])
            available = [position for position in simulation.resource_positions if position != (-1, -1)]
            self.assertEqual(len(available), len(set(available)))
            self.assertNotIn(simulation.agent_position, available)
        self.assertEqual(len(set(simulation.resource_positions)), 4)
        simulation.reset(227)
        self.assertEqual(simulation.respawn_timers, [0, 0, 0, 0])
        self.assertEqual((simulation.hunger, simulation.thirst, simulation.drinks), (0, 0, 0))


class FrozenNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.path = ROOT / "models/navigation-reference.txt"
        cls.cpp = native.FrozenNavigationAgent(cls.path)
        cls.checkpoint = ROOT / "models/checkpoints/navigation-reference.pt"
        cls.model, _ = load_model(cls.checkpoint, torch.device("cpu"))
        cls.model.requires_grad_(False)

    def test_export_preserves_every_parameter(self):
        tokens = self.path.read_text(encoding="ascii").split()
        exported = np.array(tokens[5:], dtype=np.float32)
        original = []
        for index in (0, 2, 4):
            layer = self.model.layers[index]
            original.extend(layer.weight.detach().flatten().tolist())
            original.extend(layer.bias.detach().tolist())
        self.assertEqual(len(exported), 1348)
        np.testing.assert_array_equal(exported, np.array(original, dtype=np.float32))

    @torch.inference_mode()
    def test_cpp_actions_match_pytorch(self):
        rng = np.random.default_rng(73)
        observations = (rng.integers(0, 64, (10_000, 4)) / 63).astype(np.float32)
        for observation in observations:
            cpp = np.array(self.cpp.values(observation.tolist()), dtype=np.float32)
            pytorch = self.model(torch.from_numpy(observation).unsqueeze(0)).numpy()[0]
            np.testing.assert_allclose(cpp, pytorch, atol=1e-6, rtol=1e-5)
            self.assertEqual(int(cpp.argmax()), int(pytorch.argmax()))

    def test_corner_failure_is_not_corrected_by_a_rule(self):
        simulation = native.FoodSimulation(0)
        simulation.reset_at(0, (63, 63), [(0, 0), (0, 63), (0, 32), (32, 0)])
        while simulation.alive:
            simulation.step(self.cpp.choose_resource_action(simulation))
        self.assertEqual((simulation.steps, simulation.meals), (200, 0))
        self.assertEqual(simulation.agent_position, (63, 58))

    def test_each_resource_uses_the_same_navigation(self):
        for seed in range(20):
            simulation = native.FoodSimulation(seed)
            for index, target in enumerate(simulation.resource_positions):
                world = native.World(seed)
                world.reset_at(seed, simulation.agent_position, target)
                self.assertEqual(
                    self.cpp.choose_resource_action(simulation, index),
                    self.cpp.choose_action(world),
                )

    def test_rejects_missing_truncated_or_extra_weights(self):
        folder = ROOT / "build/food-check/invalid-models"
        folder.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(RuntimeError):
            native.FrozenNavigationAgent(folder / "missing.txt")
        original = self.path.read_text(encoding="ascii")
        for name, content in [
            ("truncated.txt", "\n".join(original.splitlines()[:-1])),
            ("extra.txt", original + "99\n"),
            ("format.txt", original.replace("4 32 32 4", "5 32 32 4", 1)),
        ]:
            with self.subTest(name=name):
                path = folder / name
                path.write_text(content, encoding="ascii")
                with self.assertRaises(RuntimeError):
                    native.FrozenNavigationAgent(path)


if __name__ == "__main__":
    unittest.main()
