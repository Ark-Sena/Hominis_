from contextlib import ExitStack, redirect_stderr
from collections import deque
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import hominis_navigation as native
from decision_config import DISTILLATION_WEIGHT, N_STEP, parse_evaluation_args
from environment import DecisionEnv
from model import DecisionNetwork, choose_decision, export_decision, load_decision
from evaluate_decision import (
    choose_decisions,
    evaluate_decision,
    check_checkpoint_environment,
    main as evaluate_main,
    summarize_episodes,
)
from replay import ReplayBuffer, compute_loss, needs_search
from train_decision import (
    compute_distillation_loss,
    initialize_models,
    parse_args,
    permute_resources,
    run as run_training,
    save_checkpoint,
    store_n_step,
    training_config,
    write_progress,
    available_decisions,
    validation_quality,
)


REFERENCE = ROOT / "runs/decision-recherche-rayon62-specialisation-guidee-seed0/model.pt"


def fixture_networks(**options):
    model = DecisionNetwork(**options)
    return model, deepcopy(model).requires_grad_(False).eval()


def fixture_config(model):
    return dict(max_hunger=200, max_thirst=200, reward_alive=.01, move_cost=0.,
                reward_death=-25., gamma=.995, reward_shaping=True,
                food_count=2, water_count=2,
                respawn_delay=50, mask_absent_resources=True,
                mean_scores=True, hysteresis_margin=.02,
                decision_by_target=False, need_symmetry=True,
                search_actions=model.search_actions, edge_mask=model.search_actions,
                vision_radius=model.vision_radius, pretraining_steps=0)


def setUpModule():
    global guards
    guards = ExitStack()
    # Ces controles doivent echouer s'ils essaient d'apprendre, meme par erreur.
    guards.enter_context(
        patch.object(
            torch.Tensor,
            "backward",
            side_effect=AssertionError("Entrainement interdit dans les controles."),
        )
    )
    guards.enter_context(
        patch.object(
            torch.optim.Adam,
            "step",
            side_effect=AssertionError("Mise a jour interdite dans les controles."),
        )
    )
    torch.set_num_threads(1)


def tearDownModule():
    guards.close()


class ThirstDecisionTests(unittest.TestCase):
    def test_global_observation_and_all_four_navigation_targets(self):
        env = DecisionEnv()
        env.reset(0)
        env.simulation.reset_at(0, (32, 32), [(31, 32), (32, 31), (33, 32), (32, 33)], 80, 120)
        expected = [32/63, 32/63, 80/200, 120/200,
                    31/63, 32/63, 1/126, 32/63, 31/63, 1/126,
                    33/63, 32/63, 1/126, 32/63, 33/63, 1/126, 0, 0, 0, 0]
        np.testing.assert_allclose(env.observation(), expected, rtol=1e-6)
        for decision in range(1, 5):
            env.reset(42)
            reference = native.FoodSimulation(42)
            reference.step(env.navigation.choose_resource_action(reference, decision - 1))
            _, reward, _, _ = env.step(decision)
            self.assertEqual(env.simulation.agent_position, reference.agent_position)
            self.assertEqual(env.simulation.resource_positions, reference.resource_positions)
            np.testing.assert_array_equal(env.observation(), np.array(reference.observation(), dtype=np.float32))
            self.assertAlmostEqual(reward, 0.01)
        with self.assertRaises(ValueError):
            env.step(5)

    def test_incidental_drink_and_absent_water_attempt(self):
        env = DecisionEnv()
        env.reset(0)
        # Le trajet vers N1 passe d'abord sur E1.
        env.simulation.reset_at(0, (32, 32), [(32, 30), (63, 63), (32, 31), (0, 0)], 50, 199)
        observation, reward, terminated, truncated = env.step(1)
        self.assertEqual((env.simulation.hunger, env.simulation.thirst, env.simulation.drinks), (51, 0, 1))
        self.assertFalse(terminated or truncated)
        self.assertAlmostEqual(reward, 0.01)
        self.assertEqual(env.episode_summary()["mean_drinking_margin"], 0)
        np.testing.assert_array_equal(observation[10:13], [0, 0, 0])
        np.testing.assert_array_equal(observation[16:], [0, 0, 1, 0])
        position = env.simulation.agent_position
        with patch.object(env, "navigation") as navigation:
            observation, reward, _, _ = env.step(3)
            navigation.choose_resource_action.assert_not_called()
        self.assertEqual(env.simulation.agent_position, position)
        self.assertEqual((env.simulation.hunger, env.simulation.thirst), (52, 1))
        self.assertEqual(env.simulation.respawn_timers, [0, 0, 49, 0])
        self.assertAlmostEqual(reward, 0.01)
        self.assertEqual(env.distance(2), float("inf"))

    def test_death_causes_and_single_death_penalty(self):
        for hunger, thirst, cause in [(199, 0, "hunger"), (0, 199, "thirst"), (199, 199, "hunger+thirst")]:
            for decision in (0, 1, 2, 3, 4):
                env = DecisionEnv()
                env.reset(0)
                env.simulation.reset_at(0, (0, 0), [(63, 63), (62, 63), (63, 62), (62, 62)], hunger, thirst)
                _, reward, terminated, truncated = env.step(decision)
                self.assertEqual((terminated, truncated), (True, False))
                self.assertAlmostEqual(reward, -25.0)
                self.assertEqual(env.episode_summary()["death_cause"], cause)
        env.reset(42)
        self.assertEqual((env.simulation.hunger, env.simulation.thirst), (0, 0))


class DecisionResourcePermutationTests(unittest.TestCase):
    def test_same_physical_resources_actions_and_outcomes_after_permutation(self):
        observations = torch.arange(20, dtype=torch.float32).repeat(512, 1)
        original = {
            "observations": observations,
            "next_observations": observations + 100,
            "actions": torch.arange(512) % 5,
            "rewards": torch.arange(512, dtype=torch.float32) / 10,
            "terminated": (torch.arange(512) % 2).float(),
        }
        batch = {name: value.clone() for name, value in original.items()}
        repeated = {name: value.clone() for name, value in original.items()}
        permute_resources(batch, np.random.default_rng(0))
        permute_resources(repeated, np.random.default_rng(0))
        for name in batch:
            self.assertTrue(torch.equal(batch[name], repeated[name]))
        for name in ("rewards", "terminated"):
            self.assertTrue(torch.equal(batch[name], original[name]))

        # Chaque ressource physique garde ses quatre valeurs et sa famille.
        def resources(observation):
            return [tuple(observation[4 + 3*r:7 + 3*r].tolist()) + (observation[16 + r].item(),)
                    for r in range(4)]

        for name in ("observations", "next_observations"):
            self.assertTrue(torch.equal(batch[name][:, :4], original[name][:, :4]))
            for row in range(512):
                before = resources(original[name][row])
                after = resources(batch[name][row])
                self.assertEqual(sorted(before[:2]), sorted(after[:2]))
                self.assertEqual(sorted(before[2:]), sorted(after[2:]))
                old_action, new_action = original["actions"][row].item(), batch["actions"][row].item()
                if old_action == 0:
                    self.assertEqual(new_action, 0)
                else:
                    self.assertEqual((old_action - 1) // 2, (new_action - 1) // 2)
                    self.assertEqual(before[old_action - 1], after[new_action - 1])

        food_swap = batch["observations"][:, 4] != original["observations"][:, 4]
        water_swap = batch["observations"][:, 10] != original["observations"][:, 10]
        for food in (False, True):
            for water in (False, True):
                count = ((food_swap == food) & (water_swap == water)).sum().item()
                self.assertGreater(count, 80)
                self.assertLess(count, 180)
        # Refaire les memes echanges remet exactement chaque champ a sa place.
        permute_resources(batch, np.random.default_rng(0))
        for name in batch:
            self.assertTrue(torch.equal(batch[name], original[name]))

    def test_replay_is_preserved_and_masked_loss_stays_finite(self):
        replay = ReplayBuffer(128, observation_size=20)
        for pattern in range(16):
            observation = np.arange(20, dtype=np.float32) / 20
            observation[16:] = [(pattern >> r) & 1 for r in range(4)]
            next_observation = observation.copy()
            next_observation[16:] = 1 - observation[16:]
            for action in range(5):
                if action == 0 or observation[15 + action] == 0:
                    replay.add(observation, action, 0.01 if action == 0 else 0.009,
                               next_observation, pattern % 2)
        saved = {name: getattr(replay, name)[:replay.size].copy()
                 for name in ("observations", "next_observations", "actions", "rewards", "terminated")}
        batch = replay.sample(replay.size, np.random.default_rng(1), "cpu")
        permute_resources(batch, np.random.default_rng(0))
        for name, value in saved.items():
            np.testing.assert_array_equal(getattr(replay, name)[:replay.size], value)
        model, target = fixture_networks()
        selected = model(batch["observations"]).gather(1, batch["actions"].unsqueeze(1))
        self.assertTrue(torch.isfinite(selected).all())
        self.assertTrue(torch.isfinite(compute_loss(model, target, batch, 0.995)))


class DecisionRewardShapingTests(unittest.TestCase):
    positions = [(32, 31), (31, 32), (33, 32), (32, 33)]

    def test_all_four_targets_keep_the_same_physics_and_navigator(self):
        for decision in range(1, 5):
            with self.subTest(decision=decision):
                plain = DecisionEnv(gamma=.995)
                shaped = DecisionEnv(gamma=.995, reward_shaping=True)
                for env in (plain, shaped):
                    env.reset(227)
                    env.simulation.reset_at(227, (32, 32), self.positions, hunger=150, thirst=40)
                old_obs, old_reward, old_end, old_limit = plain.step(decision)
                obs, reward, end, limit = shaped.step(decision)
                np.testing.assert_array_equal(obs, old_obs)
                self.assertEqual((end, limit), (old_end, old_limit))
                self.assertEqual(shaped.simulation.agent_position, self.positions[decision-1])
                self.assertEqual(shaped.simulation.respawn_timers, plain.simulation.respawn_timers)
                self.assertGreater(reward, old_reward)

    def test_restoring_the_larger_need_gives_more_feedback(self):
        for hunger, thirst in ((150, 40), (40, 150)):
            rewards = []
            for decision in (1, 3):
                env = DecisionEnv(gamma=.995, reward_shaping=True)
                env.reset(227)
                env.simulation.reset_at(227, (32, 32), self.positions, hunger=hunger, thirst=thirst)
                rewards.append(env.step(decision)[1])
            if hunger > thirst:
                self.assertGreater(rewards[0], rewards[1])
            else:
                self.assertGreater(rewards[1], rewards[0])
        self.assertAlmostEqual(rewards[1], .570685125)

    def test_wait_is_available_and_growing_needs_reduce_feedback(self):
        rewards = []
        for need in (0, 40, 150):
            env = DecisionEnv(gamma=.995, reward_shaping=True)
            env.reset(227)
            env.simulation.reset_at(227, (32, 32), self.positions, hunger=need, thirst=need)
            _, reward, end, limit = env.step(0)
            rewards.append(reward)
            self.assertEqual(env.simulation.agent_position, (32, 32))
            self.assertEqual((env.simulation.hunger, env.simulation.thirst), (need+1, need+1))
            self.assertFalse(end or limit)
        self.assertGreater(rewards[0], rewards[1])
        self.assertGreater(rewards[1], rewards[2])

    def test_discounted_shaping_cancels_except_the_boundary_potentials(self):
        for limit in (3, 300):
            with self.subTest(limit=limit):
                gamma = .995
                env = DecisionEnv(max_steps=limit, gamma=gamma, reward_shaping=True)
                env.reset(227)
                env.simulation.reset_at(227, (32, 32), self.positions, hunger=20, thirst=70)
                initial = -((20/200)**2 + (70/200)**2)
                difference = 0.0
                for tick in range(300):
                    _, reward, ended, limited = env.step(0)
                    base = -25.0 if ended else .01
                    difference += gamma ** tick * (reward - base)
                    if ended or limited:
                        break
                final = 0.0 if ended else -((env.simulation.hunger/200)**2 + (env.simulation.thirst/200)**2)
                self.assertAlmostEqual(difference, -initial + gamma**(tick+1) * final, places=12)
                self.assertEqual((ended, limited), (limit == 300, limit == 3))
                self.assertEqual(env.simulation.steps, 130 if ended else 3)


class DecisionNeedSymmetryTests(unittest.TestCase):
    need_order = [0, 1, 3, 2, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7, 8, 9, 18, 19, 16, 17]
    need_actions = [0, 3, 4, 1, 2]


    def test_need_exchange_preserves_scores_and_all_absence_patterns(self):
        model = DecisionNetwork()
        env = DecisionEnv()
        observations = np.stack([env.reset(s) for s in range(64)])
        for i, row in enumerate(observations):
            for r in range(4):
                if i % 16 & (1 << r):
                    row[4+3*r:7+3*r] = 0
                    row[16+r] = .5
        tensor = torch.from_numpy(observations)
        with torch.no_grad():
            original = model(tensor)
            exchanged = model(tensor[:, self.need_order])[:, self.need_actions]
            torch.testing.assert_close(original, exchanged, rtol=0, atol=1e-6)
            for r in range(4):
                self.assertTrue(torch.equal(torch.isneginf(original[:, r+1]),
                                             tensor[:, 16+r] > 0))
            self.assertTrue(torch.isfinite(original[:, 0]).all())
            self.assertEqual(original[15].argmax().item(), 0)

    def test_loss_uses_eight_readings_and_gradients_do_not_update_weights(self):
        model, target = fixture_networks()
        with torch.no_grad():
            for network in (model, target):
                for parameter in network.parameters():
                    parameter.zero_()
            model.layers[4].bias.copy_(torch.tensor([.2, .1, .3, .4, .5]))
            target.layers[4].bias.copy_(torch.tensor([.8, 60., 60., 100., 0.]))
        following = torch.zeros(4, 20)
        following[1, 16:18] = 1
        following[2:, 16:] = 1
        batch = {"observations": torch.zeros(4, 20), "next_observations": following,
                 "actions": torch.tensor([1, 2, 0, 4]),
                 "rewards": torch.tensor([.009, .009, .01, -25.001]),
                 "terminated": torch.tensor([0., 0., 0., 1.]),
                 "durations": torch.tensor([5, 5, 2, 3])}
        parameters = list(model.parameters())
        before = [p.detach().clone() for p in parameters]
        loss = compute_loss(model, target, batch, .995)
        errors = [.009+.995**5*55-.325, .009+.995**5*55-.325,
                  .01+.995**2*.8-.2, -25.001-.325]
        expected = sum(.5*x*x if abs(x) < 1 else abs(x)-.5 for x in errors) / 4
        self.assertAlmostEqual(loss.item(), expected, places=5)
        gradients = torch.autograd.grad(loss, parameters)
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
        self.assertTrue(all(torch.equal(p, saved) for p, saved in zip(parameters, before)))
        self.assertTrue(all(p.grad is None for p in parameters + list(target.parameters())))


class DecisionBatchEvaluationTests(unittest.TestCase):
    def test_batch_preserves_scalar_choices_near_ties_and_hysteresis(self):
        class RoundedScores(torch.nn.Module):
            def forward(self, observations):
                scores = torch.tensor([
                    [0., 1., 1.000002, -torch.inf, -torch.inf],
                    [0., 1., 1.020002, .1, -torch.inf],
                    [0., 1., 1.019998, .1, 0.],
                    [.2, 1.5, 0., -torch.inf, 0.],
                    [3., 2., 1., 0., -torch.inf],
                ])[observations[:, 0].long()].clone()
                if len(observations) > 1:
                    # Simuler des arrondis qui inverseraient le choix ou le seuil.
                    scores[:2, 1] += 4e-6
                    scores[2, 2] += 4e-6
                return scores

        observations = [np.array([i], dtype=np.float32) for i in range(5)]
        previous = [0, 1, 1, 3, 2]
        self.assertEqual(choose_decisions(RoundedScores(), observations, "cpu", previous),
                         [2, 2, 1, 1, 0])

    def test_grouped_native_episodes_match_individual_episodes(self):
        seeds = [3000004, 3000000, 3000002]
        models = [DecisionNetwork(), DecisionNetwork(search_actions=True, vision_radius=16)]
        for model in models:
            with self.subTest(inputs=model.layers[0].in_features):
                weights = {k: v.clone() for k, v in model.state_dict().items()}
                metrics, grouped = evaluate_decision(model, seeds, 300, "cpu",
                                                     reward_shaping=True, gamma=.995)
                individual = []
                for seed in seeds:
                    individual.extend(evaluate_decision(model, [seed], 300, "cpu",
                                                         reward_shaping=True, gamma=.995)[1])
                self.assertEqual(grouped, individual)
                self.assertEqual(metrics, summarize_episodes(individual))
                self.assertTrue(model.training)
                self.assertTrue(all(torch.equal(v, model.state_dict()[k])
                                    for k, v in weights.items()))

    def test_seed_generator_preserves_order_across_batches(self):
        model = DecisionNetwork()
        model.eval()
        seeds = list(range(3000128, 2999999, -1))
        metrics, rows = evaluate_decision(model, (s for s in seeds), 1, "cpu")
        self.assertEqual([row["seed"] for row in rows], seeds)
        self.assertEqual(metrics["episodes"], 129)
        self.assertTrue(all(row["steps"] == 1 for row in rows))
        self.assertFalse(model.training)


class DecisionNStepTests(unittest.TestCase):
    def setUp(self):
        self.replay = ReplayBuffer(32, observation_size=4)
        self.pending = deque()

    @staticmethod
    def transition(index, reward, terminated=False):
        return (np.full(4, index, dtype=np.float32), index % 5, reward,
                np.full(4, index + 1, dtype=np.float32), terminated)

    @staticmethod
    def constant_model(value, observation_size=4):
        model = torch.nn.Linear(observation_size, 5)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(value)
        return model

    def test_double_dqn_selects_with_decider_and_evaluates_with_target(self):
        model = torch.nn.Linear(1, 2, bias=False)
        target = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.], [2.]]))
            target.weight.copy_(torch.tensor([[8.], [4.]]))
        batch = {"observations": torch.zeros(2, 1),
                 "next_observations": torch.tensor([[1.], [-1.]]),
                 "actions": torch.tensor([0, 0]), "rewards": torch.tensor([1., 1.]),
                 "terminated": torch.tensor([False, False]), "durations": torch.tensor([5, 1])}
        loss = compute_loss(model, target, batch, .5)
        # Le decideur choisit les actions 1 puis 0 ; la cible donne 4 puis -8.
        # Les retours valent 1 + 0,5**5 * 4 et 1 + 0,5 * (-8).
        self.assertAlmostEqual(loss.item(), (.625 + 2.5) / 2)
        gradients = torch.autograd.grad(loss, (model.weight, target.weight), allow_unused=True)
        torch.testing.assert_close(gradients[0], torch.zeros_like(model.weight))
        self.assertIsNone(gradients[1])

    def test_overlapping_returns_keep_first_action_and_discount_five_steps(self):
        self.assertEqual(N_STEP, 5)
        for i, reward in enumerate([1., 2., 3., 4., 5., 6.]):
            store_n_step(self.replay, self.pending, self.transition(i, reward), .5)
            self.assertEqual(self.replay.size, max(0, i - 3))
        np.testing.assert_array_equal(self.replay.observations[:2], [[0]*4, [1]*4])
        np.testing.assert_array_equal(self.replay.next_observations[:2], [[5]*4, [6]*4])
        np.testing.assert_array_equal(self.replay.actions[:2], [0, 1])
        np.testing.assert_allclose(self.replay.rewards[:2], [3.5625, 5.5])
        np.testing.assert_array_equal(self.replay.durations[:2], [5, 5])
        batch = self.replay.sample(2, np.random.default_rng(0), "cpu")
        loss = compute_loss(self.constant_model(0), self.constant_model(8), batch, .5)
        # Les deux cibles ajoutent 0,5**5 * 8 aux recompenses reelles.
        self.assertAlmostEqual(loss.item(), ((3.5625 + .25 - .5) + (5.5 + .25 - .5)) / 2)

    def test_early_death_flushes_short_returns_and_cuts_all_future_values(self):
        for i, reward in enumerate([.01, .01, -25.]):
            store_n_step(self.replay, self.pending, self.transition(i, reward, i == 2),
                         .9, finished=i == 2)
        self.assertFalse(self.pending)
        self.assertEqual(self.replay.size, 3)
        np.testing.assert_array_equal(self.replay.durations[:3], [3, 2, 1])
        np.testing.assert_array_equal(self.replay.terminated[:3], [1, 1, 1])
        np.testing.assert_array_equal(self.replay.next_observations[:3], [[3]*4]*3)
        expected = np.array([.01 + .9*.01 - .81*25, .01 - .9*25, -25.])
        np.testing.assert_allclose(self.replay.rewards[:3], expected)
        batch = self.replay.sample(3, np.random.default_rng(0), "cpu")
        loss = compute_loss(self.constant_model(0), self.constant_model(1000), batch, .9)
        self.assertAlmostEqual(loss.item(), np.mean(np.abs(expected) - .5), places=5)

    def test_time_or_training_limit_keeps_bootstrap_and_does_not_mix_episodes(self):
        for i in range(3):
            store_n_step(self.replay, self.pending, self.transition(i, 1.), .5, finished=i == 2)
        self.assertFalse(self.pending)
        np.testing.assert_array_equal(self.replay.terminated[:3], [0, 0, 0])
        np.testing.assert_array_equal(self.replay.durations[:3], [3, 2, 1])
        np.testing.assert_allclose(self.replay.rewards[:3], [1.75, 1.5, 1.])
        batch = self.replay.sample(3, np.random.default_rng(0), "cpu")
        loss = compute_loss(self.constant_model(0), self.constant_model(8), batch, .5)
        self.assertAlmostEqual(loss.item(), ((2.75 - .5) + (3.5 - .5) + (5 - .5)) / 3)
        # Un nouveau monde commence une nouvelle sequence, sans les anciennes recompenses.
        for i in range(5):
            store_n_step(self.replay, self.pending, self.transition(10 + i, 2.), .5)
        self.assertEqual(self.replay.size, 4)
        np.testing.assert_array_equal(self.replay.observations[3], [10]*4)
        np.testing.assert_array_equal(self.replay.next_observations[3], [15]*4)
        self.assertAlmostEqual(self.replay.rewards[3], 3.875)

    def test_real_steps_preserve_shaping_and_remain_individual_decisions(self):
        env = DecisionEnv(max_steps=5, reward_shaping=True, gamma=.995)
        observation = env.reset(3000000)
        replay = ReplayBuffer(8, observation_size=20)
        pending = deque()
        before = env.potential()
        one_step_rewards = []
        decisions = [1, 3, 0, 2, 4]
        for decision in decisions:
            next_observation, reward, terminated, truncated = env.step(decision)
            one_step_rewards.append(reward)
            store_n_step(replay, pending, (observation, decision, reward, next_observation, terminated),
                         .995, finished=terminated or truncated)
            observation = next_observation
        self.assertEqual((env.simulation.steps, replay.size), (5, 5))
        self.assertTrue(env.simulation.alive)
        self.assertFalse(pending)
        np.testing.assert_array_equal(replay.actions[:5], decisions)
        np.testing.assert_array_equal(replay.durations[:5], [5, 4, 3, 2, 1])
        expected = sum(.995**i * reward for i, reward in enumerate(one_step_rewards))
        self.assertAlmostEqual(replay.rewards[0], expected, places=6)
        base_return = sum(.995**i * .01 for i in range(5))
        self.assertAlmostEqual(expected, base_return + .995**5 * env.potential() - before, places=12)


class DecisionSearchTests(unittest.TestCase):
    @staticmethod
    def arguments():
        return parse_args(["--vision-radius", "16", "--output",
                           str(ROOT / "build/decision-cleanup-check/unused-run"),
                           "--init-from", str(REFERENCE)])


    def test_hidden_resources_and_timers_do_not_leak_into_observation(self):
        env = DecisionEnv(search_actions=True, vision_radius=16)
        env.simulation.reset_at(0, (32, 32), [(48, 48), (49, 32), (0, 0), (63, 63)], 70, 90)
        first = env.observation()
        np.testing.assert_array_equal(first[20:], [1, 0, 0, 0])
        for i in (1, 2, 3):
            np.testing.assert_array_equal(first[4+3*i:7+3*i], [0, 0, 0])
            self.assertEqual(first[16+i], 0)
        env.simulation.reset_at(0, (32, 32), [(48, 48), (0, 63), (63, 0), (0, 0)], 70, 90)
        np.testing.assert_array_equal(env.observation(), first)
        env.simulation.reset_at(0, (32, 32), [(32, 31), (63, 63), (0, 0), (63, 0)])
        env.simulation.step(0)
        self.assertEqual(env.observation()[16], 0)
        env.vision_radius = 63
        self.assertGreater(env.observation()[16], 0)
        np.testing.assert_array_equal(env.observation()[:20], env.simulation.observation())

    def test_search_moves_do_not_use_navigator_or_invisible_targets(self):
        with patch("environment.native.FrozenNavigationAgent") as factory:
            factory.return_value.choose_resource_action.side_effect = AssertionError("Cible invisible")
            env = DecisionEnv(search_actions=True, vision_radius=1)
            for action, position in [(5, (32, 31)), (6, (32, 33)), (7, (31, 32)), (8, (33, 32))]:
                env.reset(0)
                env.simulation.reset_at(0, (32, 32), [(0, 0), (63, 63), (0, 63), (63, 0)])
                self.assertEqual(available_decisions(env), [0, 5, 6, 7, 8])
                _, reward, dead, _ = env.step(action)
                self.assertEqual(env.simulation.agent_position, position)
                self.assertEqual((env.simulation.steps, env.simulation.hunger, env.simulation.thirst), (1, 1, 1))
                self.assertEqual(reward, .01)
                self.assertFalse(dead)
            env.step(1)
            self.assertEqual(env.simulation.agent_position, (33, 32))
            factory.return_value.choose_resource_action.assert_not_called()

    @torch.inference_mode()
    def test_mean_symmetry_masks_and_search_directions(self):
        torch.manual_seed(31)
        model = DecisionNetwork(search_actions=True)
        observation = torch.rand(16, 24)
        observation[:, 20:] = torch.tensor([[(i >> j) & 1 for j in range(4)] for i in range(16)])
        values = model(observation)
        self.assertTrue(torch.isfinite(values[:, [0, 5, 6, 7, 8]]).all())
        self.assertTrue(torch.equal(torch.isneginf(values[:, 1:5]), observation[:, 20:] == 0))
        order = DecisionNeedSymmetryTests.need_order + [22, 23, 20, 21]
        actions = DecisionNeedSymmetryTests.need_actions + [5, 6, 7, 8]
        torch.testing.assert_close(model(observation[:, order])[:, actions], values, atol=1e-6, rtol=1e-6)

    @torch.inference_mode()
    def test_hysteresis_does_not_hold_exploration_directions(self):
        model = DecisionNetwork(search_actions=True)
        for parameter in model.parameters():
            parameter.zero_()
        env = DecisionEnv(search_actions=True)
        observation = env.reset(42)
        for scores, previous, expected in [([0, .3, .3, .3, .3, .31, 0, 0, 0], 1, 5),
                                           ([0, .31, .31, .31, .31, .3, 0, 0, 0], 5, 1)]:
            model.layers[4].bias.copy_(torch.tensor(scores))
            self.assertEqual(choose_decision(model, observation, "cpu", previous), expected)
            self.assertEqual(choose_decisions(model, [observation, observation], "cpu", [previous, previous]),
                             [expected, expected])


    @torch.inference_mode()
    def test_checkpoint_load_and_grouped_evaluation_keep_perception(self):
        args = self.arguments()
        model, _, prior = initialize_models("cpu", REFERENCE)
        path = ROOT / "build/decision-search-check/fixture.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(path, model, training_config(args, prior), 0, None)
        restored, checkpoint = load_decision(path, "cpu")
        self.assertTrue(restored.search_actions)
        self.assertEqual((restored.vision_radius, checkpoint["config"]["pretraining_steps"]), (16, 1285000))
        seeds = [3000000, 3000001]
        metrics, grouped = evaluate_decision(restored, seeds, 220, "cpu")
        individual = [evaluate_decision(restored, [seed], 220, "cpu")[1][0] for seed in seeds]
        self.assertEqual(grouped, individual)
        self.assertEqual(metrics, summarize_episodes(individual))
        self.assertTrue(all(row["vision_radius"] == 16 for row in grouped))
        export_decision(path.with_suffix(".txt"), restored)
        cpp = native.FrozenDecisionAgent(path.with_suffix(".txt"))
        self.assertTrue(cpp.search_actions)
        self.assertEqual(cpp.vision_radius, 16)
        env = DecisionEnv(search_actions=True, vision_radius=16)
        for seed in seeds:
            observation = env.reset(seed)
            for previous in (0, 1, 5):
                np.testing.assert_array_equal(cpp.observation(env.simulation), observation)
                np.testing.assert_allclose(cpp.values(observation), restored(torch.from_numpy(observation)).numpy(),
                                           atol=4e-6, rtol=1e-6)
                self.assertEqual(cpp.choose_decision(env.simulation, previous),
                                 choose_decision(restored, observation, "cpu", previous))

    def test_n_step_loss_has_finite_gradients_without_changing_weights(self):
        model = DecisionNetwork(search_actions=True)
        target = DecisionNetwork(search_actions=True)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        observations = torch.zeros(2, 24)
        observations[:, :2] = .5
        batch = {"observations": observations, "next_observations": observations.clone(),
                 "actions": torch.tensor([5, 0]), "rewards": torch.tensor([.01, -25.]),
                 "terminated": torch.tensor([False, True]), "durations": torch.tensor([5, 1])}
        loss = compute_loss(model, target, batch, .995)
        gradients = torch.autograd.grad(loss, model.parameters())
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertTrue(all(torch.equal(value, model.state_dict()[name]) for name, value in before.items()))


class DecisionVisibilityShapingTests(unittest.TestCase):
    positions = [(49, 32), (63, 63), (0, 0), (63, 0)]

    def environment(self, weight=.1, radius=16, positions=None, hunger=100,
                    thirst=40, max_steps=2000, agent=(32, 32)):
        env = DecisionEnv(search_actions=True, vision_radius=radius, reward_shaping=True,
                          gamma=.995, visibility_weight=weight, max_steps=max_steps)
        env.reset(227)
        env.simulation.reset_at(227, agent, positions or self.positions, hunger, thirst)
        return env

    def test_discovery_and_losing_sight_cancel_over_a_discounted_cycle(self):
        plain, shaped = self.environment(weight=0), self.environment()
        difference = []
        for action in (8, 7):
            old_obs, old_reward, old_dead, old_limit = plain.step(action)
            obs, reward, dead, limit = shaped.step(action)
            np.testing.assert_array_equal(obs, old_obs)
            self.assertEqual((dead, limit), (old_dead, old_limit))
            difference.append(reward - old_reward)
        self.assertAlmostEqual(difference[0], .1 * .995 * 101/200, places=12)
        self.assertAlmostEqual(difference[1], -.1 * 101/200, places=12)
        self.assertAlmostEqual(difference[0] + .995 * difference[1], 0., places=12)

    def test_need_weighting_symmetry_duplicates_and_hidden_positions(self):
        food = self.environment()
        water_positions = [(0, 0), (63, 0), (49, 32), (63, 63)]
        water = self.environment(positions=water_positions, hunger=40, thirst=100)
        self.assertAlmostEqual(food.step(8)[1], water.step(8)[1], places=12)
        lower_need = self.environment(hunger=40)
        lower_control = self.environment(weight=0, hunger=40)
        self.assertAlmostEqual(lower_need.step(8)[1] - lower_control.step(8)[1],
                               .1 * .995 * 41/200, places=12)
        one = self.environment(positions=[(48, 32), (63, 63), (0, 0), (63, 0)])
        two = self.environment(positions=[(48, 32), (47, 32), (0, 0), (63, 0)])
        self.assertEqual(one.potential(), two.potential())
        changed_hidden = self.environment(positions=[(48, 32), (0, 63), (63, 0), (0, 0)])
        np.testing.assert_array_equal(one.observation(), changed_hidden.observation())
        self.assertEqual(one.potential(), changed_hidden.potential())

    def test_global_and_blocked_hidden_moves_keep_the_existing_rewards(self):
        plain, shaped = self.environment(weight=0, radius=63), self.environment(radius=63)
        for action in (0, 8, 7, 1, 3, 5, 6):
            old_obs, old_reward, old_dead, old_limit = plain.step(action)
            obs, reward, dead, limit = shaped.step(action)
            np.testing.assert_array_equal(obs, old_obs)
            self.assertEqual((reward, dead, limit), (old_reward, old_dead, old_limit))
        positions = [(63, 63), (62, 63), (63, 62), (62, 62)]
        for action in (0, 5, 6):
            control = self.environment(weight=0, positions=positions, agent=(0, 0))
            shaped = self.environment(positions=positions, agent=(0, 0))
            self.assertEqual(shaped.step(action)[1], control.step(action)[1])

    def test_consumption_still_rewards_reducing_the_need(self):
        positions = [(33, 32), (63, 63), (0, 0), (63, 0)]
        plain, shaped = self.environment(weight=0, positions=positions), self.environment(positions=positions)
        old_obs, old_reward, _, _ = plain.step(8)
        obs, reward, _, _ = shaped.step(8)
        np.testing.assert_array_equal(obs, old_obs)
        self.assertEqual(shaped.simulation.hunger, 0)
        self.assertFalse(shaped.resource_visible(0))
        self.assertAlmostEqual(reward - old_reward, -.05, places=12)
        self.assertGreater(reward, .01)

    def test_death_clears_the_potential_but_time_limit_keeps_it(self):
        for initial_hunger in (100, 196):
            plain = self.environment(weight=0, hunger=initial_hunger, max_steps=4)
            shaped = self.environment(hunger=initial_hunger, max_steps=4)
            difference = 0.
            for tick, action in enumerate((8, 7, 8, 0)):
                _, old_reward, _, _ = plain.step(action)
                _, reward, dead, limited = shaped.step(action)
                difference += .995**tick * (reward - old_reward)
            self.assertEqual((dead, limited), (initial_hunger == 196, initial_hunger == 100))
            expected = 0. if dead else .995**4 * .1 * 104/200
            self.assertAlmostEqual(difference, expected, places=12)


class DecisionEdgeMaskTests(unittest.TestCase):
    directory = ROOT / "build/decision-masked-training-check"


    @torch.inference_mode()
    def test_exploration_and_greedy_choices_have_the_same_available_actions(self):
        model = DecisionNetwork(search_actions=True)
        env = DecisionEnv(search_actions=True, vision_radius=16)
        for x in (0, 32, 63):
            for y in (0, 32, 63):
                env.reset(227)
                env.simulation.reset_at(227, (x, y), [(20, 20), (25, 25), (30, 30), (35, 35)])
                obs = env.observation()
                expected = torch.isfinite(model(torch.from_numpy(obs))).nonzero().flatten().tolist()
                self.assertEqual(available_decisions(env), expected)
                for previous in range(9):
                    self.assertIn(choose_decision(model, obs, "cpu", previous), expected)
        self.assertEqual(choose_decisions(model, [obs, obs], "cpu", [0, 5]),
                         [choose_decision(model, obs, "cpu", p) for p in (0, 5)])

    def test_bootstrap_ignores_an_invalid_high_score_and_keeps_finite_gradients(self):
        model = DecisionNetwork(search_actions=True)
        target = DecisionNetwork(search_actions=True)
        with torch.no_grad():
            for network in (model, target):
                for parameter in network.parameters():
                    parameter.zero_()
                network.layers[4].bias[5:9].copy_(torch.tensor([100000., 1., 90000., 2.]))
        before = {key: value.clone() for key, value in model.state_dict().items()}
        observations = torch.zeros(2, 24)
        observations[:, :2] = 32/63
        batch = {"observations": observations, "next_observations": torch.zeros(2, 24),
                 "actions": torch.tensor([8, 8]), "rewards": torch.tensor([.01, -25.]),
                 "terminated": torch.tensor([False, True]), "durations": torch.tensor([5, 1])}
        loss = compute_loss(model, target, batch, .995)
        expected = torch.nn.functional.smooth_l1_loss(torch.tensor([2., 2.]),
                                                     torch.tensor([.01 + .995**5 * 2, -25.]))
        torch.testing.assert_close(loss, expected)
        gradients = torch.autograd.grad(loss, model.parameters())
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertTrue(all(torch.equal(value, model.state_dict()[key]) for key, value in before.items()))


    @torch.inference_mode()
    def test_checkpoint_evaluation_and_cpp_export_keep_the_mask(self):
        model = DecisionNetwork(search_actions=True)
        model.vision_radius = 16
        for parameter in model.parameters():
            parameter.zero_()
        model.layers[4].bias[5:9].copy_(torch.tensor([4., 3., 2., 1.]))
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "masked-fixture.pt"
        save_checkpoint(path, model, fixture_config(model), 0, None)
        restored, _ = load_decision(path, "cpu")
        export_decision(path.with_suffix(".txt"), restored)
        self.assertEqual(path.with_suffix(".txt").read_text().splitlines()[0], "HOMINIS_DECISION_V5")
        cpp = native.FrozenDecisionAgent(path.with_suffix(".txt"))
        env = DecisionEnv(search_actions=True, vision_radius=16)
        for x in (0, 32, 63):
            for y in (0, 32, 63):
                env.reset(227)
                env.simulation.reset_at(227, (x, y), [(20, 20), (25, 25), (30, 30), (35, 35)])
                obs = env.observation()
                np.testing.assert_array_equal(cpp.values(obs), restored(torch.from_numpy(obs)).numpy())
                self.assertEqual(cpp.choose_decision(env.simulation), choose_decision(restored, obs, "cpu"))
        output = self.directory / "masked-evaluation.json"
        evaluation_args = parse_evaluation_args(["--checkpoint", str(path), "--output", str(output)])
        evaluation_args.episodes, evaluation_args.max_steps = 1, 3
        with patch("evaluate_decision.parse_evaluation_args", return_value=evaluation_args):
            evaluate_main()


class DecisionCurrentTrainingTests(unittest.TestCase):
    def arguments(self, *extra):
        return parse_args(["--output", str(ROOT / "build/decision-cleanup-check/unused-current"),
                           "--init-from", str(REFERENCE), *extra])

    def test_resume_preserves_reference_weights_and_current_training_settings(self):
        args = self.arguments("--vision-radius", "60")
        previous = json.loads((ROOT / "runs/decision-recherche-rayon60-seed0/config.json").read_text())
        for key in ("steps", "seed", "max_steps", "learning_rate", "gamma", "reward_death",
                    "batch_size", "buffer_size", "warmup", "train_every", "target_every",
                    "eval_every", "eval_episodes", "eval_max_steps", "log_every", "visibility_weight"):
            self.assertEqual(getattr(args, key), previous[key], key)
        self.assertEqual(args.epsilon, previous["epsilon_start"])
        self.assertEqual(args.epsilon, previous["epsilon_end"])
        model, target, prior = initialize_models("cpu", REFERENCE)
        reference, checkpoint = load_decision(REFERENCE, "cpu")
        self.assertEqual(prior, checkpoint["step"] + checkpoint["config"]["pretraining_steps"])
        self.assertEqual(prior, 1285000)
        self.assertTrue(model.training)
        self.assertFalse(target.training)
        for loaded in (model, target):
            torch.testing.assert_close(loaded.state_dict(), reference.state_dict(), rtol=0, atol=0)
            self.assertEqual((loaded.layers[0].in_features, loaded.layers[4].out_features), (24, 9))
            self.assertEqual(len(loaded.observation_orders), 8)
        for online, frozen in zip(model.parameters(), target.parameters()):
            self.assertTrue(online.requires_grad)
            self.assertFalse(frozen.requires_grad)
            self.assertNotEqual(online.data_ptr(), frozen.data_ptr())
        config = training_config(args, prior)
        self.assertEqual(config["training_vision_radii"], [60])
        self.assertEqual(config["validation_radii"], [60])
        self.assertEqual(config["n_step"], 5)
        self.assertEqual(config["move_cost"], 0.)
        self.assertEqual(config["model_selection"], "limited_survival")
        self.assertEqual(config["replay_sampling"], "half_search")
        self.assertEqual(config["distillation_scope"], "visible_food_and_water")
        self.assertEqual(config["algorithm"], "double_dqn")
        self.assertFalse(args.output.exists())

    def test_cli_defaults_overrides_and_rejects_obsolete_or_invalid_requests(self):
        default = self.arguments()
        self.assertEqual((default.vision_radius, default.steps, default.max_steps), (62, 100000, 5000))
        changed = self.arguments("--steps", "150000", "--max-steps", "10000", "--vision-radius", "60")
        differences = {key for key in vars(default) if getattr(default, key) != getattr(changed, key)}
        self.assertEqual(differences, {"steps", "max_steps", "vision_radius"})
        for flags in (("--steps", "0"), ("--max-steps", "0"), ("--vision-radius", "63"),
                      ("--vision-radius", "-1"), ("--prioritized-replay",), ("--search",),
                      ("--init-from", str(ROOT / "absent.pt")), ("--output", str(ROOT))):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.arguments(*flags)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--output", str(default.output)])
        with self.assertRaises(ValueError):
            initialize_models("cpu", ROOT / "runs/decision-faim-soif-symetrie-reprise-seed0/model.pt")

    def test_selection_prefers_survival_then_duration_at_the_same_radius(self):
        reference = dict(survival_rate=.89, mean_steps=4700)
        self.assertGreater(validation_quality(dict(survival_rate=.90, mean_steps=4600)),
                           validation_quality(reference))
        self.assertLess(validation_quality(dict(survival_rate=.88, mean_steps=4900)),
                        validation_quality(reference))
        self.assertGreater(validation_quality(dict(reference, mean_steps=4800)),
                           validation_quality(reference))


class TargetedReplayTests(unittest.TestCase):
    def test_search_filter_uses_resource_types_and_survives_permutation(self):
        observations = np.zeros((5, 24), dtype=np.float32)
        observations[:, 20:] = [[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0],
                               [1, 0, 1, 0], [0, 1, 0, 1]]
        expected = [True, True, True, False, False]
        self.assertEqual(needs_search(observations).tolist(), expected)
        tensor = torch.from_numpy(observations)
        self.assertEqual(needs_search(tensor).tolist(), expected)
        batch = {"observations": tensor.clone(), "next_observations": tensor.clone(),
                 "actions": torch.zeros(5, dtype=torch.int64)}
        permute_resources(batch, np.random.default_rng(42))
        self.assertEqual(needs_search(batch["observations"]).tolist(), expected)

    def test_sampling_keeps_focus_unique_experiences_and_matching_fields(self):
        for size, search_count in ((200, 0), (200, 3), (200, 40), (200, 80),
                                   (200, 200), (8, 3)):
            with self.subTest(size=size, search_count=search_count):
                replay = ReplayBuffer(200, observation_size=24)
                replay.observations.fill(0)
                for i in range(size):
                    observation = np.zeros(24, dtype=np.float32)
                    observation[0] = i
                    observation[20:] = [0, 0, 1, 0] if i < search_count else [1, 0, 1, 0]
                    following = observation.copy()
                    following[0] += 1
                    replay.add(observation, i % 9, i + .25, following, i % 7 == 0,
                               duration=i % 5 + 1)
                before = replay.observations.copy()
                count = min(128, size)
                batch = replay.sample(count, np.random.default_rng(0), "cpu")
                ids = batch["observations"][:, 0].numpy().astype(int)
                self.assertEqual(len(set(ids)), count)
                self.assertTrue(np.all((ids >= 0) & (ids < size)))
                self.assertGreaterEqual(int(needs_search(batch["observations"]).sum()),
                                        min(count // 2, search_count))
                np.testing.assert_array_equal(batch["actions"], ids % 9)
                np.testing.assert_array_equal(batch["rewards"], ids + .25)
                np.testing.assert_array_equal(batch["next_observations"][:, 0], ids + 1)
                np.testing.assert_array_equal(batch["terminated"], ids % 7 == 0)
                np.testing.assert_array_equal(batch["durations"], ids % 5 + 1)
                np.testing.assert_array_equal(replay.observations, before)
                repeated = replay.sample(count, np.random.default_rng(0), "cpu")
                torch.testing.assert_close(batch, repeated, rtol=0, atol=0)

    def test_overwritten_search_experiences_are_not_reused(self):
        replay = ReplayBuffer(8, observation_size=24)
        for i in range(13):
            observation = np.zeros(24, dtype=np.float32)
            observation[0] = i
            if i >= 5:
                observation[20:] = [1, 0, 1, 0]
            replay.add(observation, 0, 0., observation, False)
        batch = replay.sample(8, np.random.default_rng(0), "cpu")
        self.assertEqual(set(batch["observations"][:, 0].tolist()), set(range(5, 13)))
        self.assertFalse(needs_search(batch["observations"]).any())


class DecisionDistillationTests(unittest.TestCase):
    @staticmethod
    def arguments(extra=()):
        return parse_args(["--vision-radius", "62", "--output",
                           str(ROOT / "build/decision-cleanup-check/unused-run"),
                           "--init-from", str(REFERENCE), *extra])


    def test_distillation_ignores_search_observations_and_masked_scores(self):
        class Scores(torch.nn.Module):
            def __init__(self, values):
                super().__init__()
                self.values = torch.nn.Parameter(torch.tensor(values, dtype=torch.float32))

            def forward(self, observations):
                self.seen = observations.detach().clone()
                values = self.values[observations[:, 0].long()]
                return values.masked_fill(torch.tensor([False, False, True]), -torch.inf)

        model = Scores([[0, 0, 99], [0, 0, 99], [0, 0, 99]])
        teacher = Scores([[2, 0, 50], [100, 100, 50], [0, -2, 50]])
        observations = torch.zeros(3, 24)
        observations[:, 0] = torch.arange(3)
        observations[:, 20:] = torch.tensor([[1, 0, 1, 0], [0, 0, 1, 0], [0, 1, 0, 1]])
        batch = {"observations": observations}
        loss = compute_distillation_loss(model, teacher, batch)
        self.assertAlmostEqual(loss.item(), .75 * DISTILLATION_WEIGHT, places=5)
        gradients, = torch.autograd.grad(loss, model.values)
        torch.testing.assert_close(gradients,
                                  torch.tensor([[-.25, 0, 0], [0, 0, 0], [0, .25, 0]]))
        torch.testing.assert_close(teacher.seen, observations[[0, 2]])
        torch.testing.assert_close(model.seen, observations[[0, 2]])

        self.assertTrue(torch.isfinite(gradients).all())
        self.assertIsNone(teacher.values.grad)

    def test_all_search_batch_has_zero_guide_loss_and_still_learns_from_rewards(self):
        model = DecisionNetwork(search_actions=True)
        target = deepcopy(model).requires_grad_(False).eval()
        teacher = Mock(side_effect=AssertionError("Le guide ne doit pas etre appele."))
        observations = torch.zeros(2, 24)
        observations[:, :2] = .5
        batch = {"observations": observations, "next_observations": observations.clone(),
                 "actions": torch.tensor([5, 8]), "rewards": torch.tensor([.5, -25.]),
                 "terminated": torch.tensor([0., 1.]), "durations": torch.tensor([5, 1])}
        before = {key: value.clone() for key, value in model.state_dict().items()}
        guide_loss = compute_distillation_loss(model, teacher, batch)
        self.assertEqual(guide_loss.item(), 0.)
        teacher.assert_not_called()
        loss = compute_loss(model, target, batch, .995) + guide_loss
        gradients = torch.autograd.grad(loss, tuple(model.parameters()))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0.)
        torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)


    def test_joint_loss_preserves_terminal_and_nstep_targets_without_changing_weights(self):
        model = DecisionNStepTests.constant_model(0, 24)
        target = DecisionNStepTests.constant_model(8, 24).requires_grad_(False)
        teacher = DecisionNStepTests.constant_model(2, 24).requires_grad_(False).eval()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        observations = torch.zeros(2, 24)
        observations[:, [20, 22]] = 1
        batch = {"observations": observations, "next_observations": observations.clone(),
                 "actions": torch.tensor([0, 2]), "rewards": torch.tensor([.75, -25.]),
                 "terminated": torch.tensor([0., 1.]), "durations": torch.tensor([5, 5])}
        dqn_loss = compute_loss(model, target, batch, .5)
        distillation_loss = compute_distillation_loss(model, teacher, batch)
        self.assertAlmostEqual(dqn_loss.item(), 12.5)
        self.assertAlmostEqual(distillation_loss.item(), 1.5)
        gradients = torch.autograd.grad(dqn_loss + distillation_loss, tuple(model.parameters()))
        torch.testing.assert_close(gradients[1], torch.tensor([-.7, -.2, .3, -.2, -.2]))
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(all(torch.equal(value, before[key]) for key, value in model.state_dict().items()))


    def test_checkpoint_contains_one_decider_with_no_teacher_or_extra_input(self):
        args = self.arguments()
        model, target, prior = initialize_models("cpu", args.init_from)
        teacher = deepcopy(model).requires_grad_(False).eval()
        config = training_config(args, prior)
        with TemporaryDirectory(dir=ROOT / "build") as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, model, config, 0, None)
            restored, checkpoint = load_decision(path, "cpu")
        self.assertEqual(set(checkpoint), {"model_state_dict", "config", "step", "validation"})
        self.assertEqual((prior, restored.layers[0].in_features, restored.layers[4].out_features), (1285000, 24, 9))
        self.assertTrue(all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items()))
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
        self.assertFalse(teacher.training)
        self.assertTrue(all(a.data_ptr() != b.data_ptr() for a, b in zip(model.parameters(), teacher.parameters())))
        self.assertTrue(all(a.data_ptr() != b.data_ptr() for a, b in zip(target.parameters(), teacher.parameters())))

    def test_progress_keeps_a_stable_header_and_separates_the_two_loss_terms(self):
        with TemporaryDirectory(dir=ROOT / "build") as directory:
            output = Path(directory)
            write_progress(output, 500, 0, None, .1, 0.)
            write_progress(output, 2500, 126, 2., .09, .5)
            write_progress(output, 3000, 251, .4, .08, .3)
            with (output / "progress.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
        self.assertTrue(all(None not in row for row in rows))
        self.assertEqual(rows[0]["dqn_loss"], "")
        for row in rows[1:]:
            self.assertAlmostEqual(float(row["loss"]), float(row["dqn_loss"]) + float(row["distillation_loss"]))


class DecisionAsyncValidationTests(unittest.TestCase):
    def test_delayed_validation_keeps_the_weights_and_metrics_of_its_step(self):
        with TemporaryDirectory(dir=ROOT / "build") as folder:
            output = Path(folder) / "run"
            args = parse_args(["--output", str(output), "--init-from", str(REFERENCE),
                               "--steps", "2", "--max-steps", "1"])
            args.warmup = args.train_every = args.batch_size = 1
            args.eval_every = args.eval_episodes = args.eval_max_steps = 1
            snapshots = []
            pool = Mock()

            def enqueue(worker, worker_args, options):
                step = len(snapshots)
                snapshots.append(worker_args[0])
                job = Mock()
                job.ready.return_value = False

                def result():
                    # Les trois validations attendent la fin de l'apprentissage simule.
                    self.assertEqual(len(snapshots), 3)
                    return [dict(survived=int(step == 1), steps=1, reward=0.,
                                 reward_per_step=0., move_fraction=0., meals=0,
                                 mean_arrival_margin=None)]

                job.get.side_effect = result
                return job

            def change_weights(model, *unused):
                with torch.no_grad():
                    model.layers[4].bias[0].add_(1.)
                return torch.tensor(0.), torch.tensor(0.)

            pool.apply_async.side_effect = enqueue
            with patch("train_decision.get_context") as context, \
                 patch("train_decision.cpu_count", return_value=3), \
                 patch("train_decision.update_model", side_effect=change_weights), \
                 patch("train_decision.create_progress"), patch("train_decision.save_curves"):
                context.return_value.Pool.return_value = pool
                run_training(args)
            self.assertEqual(context.return_value.Pool.call_args.args, (2,))

            with (output / "evaluation.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([int(row["step"]) for row in rows], [0, 1, 2])
            self.assertEqual(json.loads((output / "config.json").read_text())["status"], "completed")
            best = torch.load(output / "model.pt", map_location="cpu", weights_only=True)
            latest = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
            for checkpoint, step in ((best, 1), (latest, 2)):
                self.assertEqual(checkpoint["step"], step)
                self.assertEqual(checkpoint["validation"]["step"], step)
                submitted = torch.load(io.BytesIO(snapshots[step]), map_location="cpu", weights_only=True)
                torch.testing.assert_close(checkpoint["model_state_dict"], submitted["model_state_dict"], rtol=0, atol=0)
            self.assertFalse(torch.equal(best["model_state_dict"]["layers.4.bias"],
                                         latest["model_state_dict"]["layers.4.bias"]))
            pool.terminate.assert_called_once()
            pool.join.assert_called_once()


class CurrentModelTests(unittest.TestCase):
    def test_plot_keeps_losses_and_watch_refresh(self):
        import matplotlib.pyplot as plt
        from plot import main as plot_main, read_rows
        with TemporaryDirectory(dir=ROOT / "build") as directory:
            folder = Path(directory)
            (folder / "progress.csv").write_text(
                "step,loss,dqn_loss,distillation_loss\n100,0.5,0.3,0.2\n200,"
            )
            (folder / "evaluation.csv").write_text(
                "step,survival_rate,mean_move_fraction,mean_reward_per_step,vision_radius,max_steps\n"
                "100,0.93,0.8,0.02,62,5000\n"
            )
            self.assertEqual(len(read_rows(folder / "progress.csv")), 1)
            with patch.object(sys, "argv", ["plot.py", str(folder), "--no-show"]):
                plot_main()
            self.assertTrue((folder / "curves.png").is_file())
            with patch.object(sys, "argv", ["plot.py", str(folder), "--watch"]), \
                 patch.object(plt, "show"), patch.object(plt, "pause") as pause, \
                 patch.object(plt, "fignum_exists", side_effect=[True, False]):
                plot_main()
                figure = plt.gcf()
                self.assertEqual(len(figure.axes), 4)
                self.assertEqual([line.get_label() for line in figure.axes[0].lines],
                                 ["Totale", "DQN", "Distillation"])
                pause.assert_called_once_with(2)
            plt.close("all")

    @torch.inference_mode()
    def test_current_exports_match_python(self):
        for run, filename in (
            ("decision-faim-soif-symetrie-reprise-seed0", "decision-symetrie-reference.txt"),
            ("decision-recherche-rayon62-specialisation-guidee-seed0", "decision-recherche-reference.txt"),
            ("decision-recherche-rayon60-seed0", "decision-recherche-rayon60.txt"),
        ):
            model, _ = load_decision(ROOT / "runs" / run / "model.pt", "cpu")
            cpp = native.FrozenDecisionAgent(ROOT / "models" / filename)
            env = DecisionEnv(search_actions=model.search_actions, vision_radius=model.vision_radius)
            for seed in range(16):
                observation = env.reset(seed)
                np.testing.assert_array_equal(cpp.observation(env.simulation), observation)
                np.testing.assert_allclose(cpp.values(observation), model(torch.from_numpy(observation)),
                                           atol=1e-5, rtol=1e-5)
                self.assertEqual(cpp.choose_decision(env.simulation),
                                 choose_decision(model, observation, "cpu"))

    def test_old_methods_point_to_the_history_readme(self):
        with self.assertRaisesRegex(ValueError, "README_HISTORIQUE"):
            load_decision(ROOT / "runs/decision-faim-soif-nstep5-seed0/model.pt", "cpu")
        with TemporaryDirectory(dir=ROOT / "build") as directory:
            path = Path(directory) / "old.txt"
            source = (ROOT / "models/decision-symetrie-reference.txt").read_text()
            path.write_text(source.replace("HOMINIS_DECISION_V3", "HOMINIS_DECISION_V2"))
            with self.assertRaisesRegex(RuntimeError, "README_HISTORIQUE"):
                native.FrozenDecisionAgent(path)

    def test_validation_workers_match_serial_evaluation(self):
        from multiprocessing import get_context
        from evaluate_decision import finish_validation, initialize_validation_worker, submit_validation
        args = DecisionCurrentTrainingTests().arguments()
        args.eval_episodes, args.eval_max_steps = 130, 5
        model, _, prior = initialize_models("cpu", REFERENCE)
        config = training_config(args, prior)
        with get_context("spawn").Pool(2, initializer=initialize_validation_worker) as pool:
            parallel = finish_validation(submit_validation(pool, model, config, args))
        serial, _ = evaluate_decision(model, range(1_000_000, 1_000_130), 5, "cpu",
                                     reward_shaping=True, gamma=args.gamma,
                                     vision_radius=args.vision_radius, visibility_weight=args.visibility_weight)
        self.assertEqual(parallel, serial)


if __name__ == "__main__":
    unittest.main()
