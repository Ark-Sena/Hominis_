#include "frozen_navigation.hpp"
#include "world.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <stdexcept>
#include <utility>

namespace py = pybind11;

PYBIND11_MODULE(hominis_navigation, module)
{
    module.attr("WIDTH") = hominis::World::width;
    module.attr("HEIGHT") = hominis::World::height;
    module.attr("STAY") = static_cast<int>(hominis::Action::Stay);

    py::class_<hominis::World>(module, "World")
        .def(py::init<std::uint32_t, int>(), py::arg("seed"), py::arg("target_count") = 1)
        .def("reset", &hominis::World::reset,
             py::arg("seed"), py::arg("max_target_distance") = 0)
        .def("reset_at", [](hominis::World &world, std::uint32_t seed, std::pair<int, int> agent, std::pair<int, int> target, int maxTargetDistance)
             { world.resetAt(seed, {agent.first, agent.second}, hominis::Position{target.first, target.second},
                             maxTargetDistance); }, py::arg("seed"), py::arg("agent_position"), py::arg("target_position"), py::arg("max_target_distance") = 0)
        .def("step", [](hominis::World &world, int action)
             {
            // Python utilise les indices 0, 1, 2, 3 pour haut, bas, gauche, droite.
            if (action < 0 || action > 3)
                throw std::invalid_argument("L'action doit etre comprise entre 0 et 3.");
            return world.step(static_cast<hominis::Action>(action)); })
        .def_property_readonly("agent_position", [](const hominis::World &world)
                               {
            const auto position = world.agentPosition();
            return py::make_tuple(position.x, position.y); })
        .def_property_readonly("target_position", [](const hominis::World &world)
                               {
            const auto position = world.targetPosition();
            return py::make_tuple(position.x, position.y); })
        .def_property_readonly("seed", &hominis::World::seed)
        .def_property_readonly("steps", &hominis::World::steps)
        .def("baseline_action", [](const hominis::World &world)
             { return static_cast<int>(hominis::baselineAction(world)); });

    py::class_<hominis::FoodSimulation>(module, "FoodSimulation")
        .def(py::init<std::uint32_t>(), py::arg("seed"))
        .def("reset", &hominis::FoodSimulation::reset, py::arg("seed"), py::arg("hunger") = 0,
             py::arg("thirst") = 0)
        .def("reset_at", [](hominis::FoodSimulation &simulation, std::uint32_t seed, std::pair<int, int> agent, const std::vector<std::pair<int, int>> &resources, int hunger, int thirst)
             {
                 std::vector<hominis::Position> positions;
                 for (const auto &[x, y] : resources)
                     positions.push_back({x, y});
                 simulation.resetAt(seed, {agent.first, agent.second}, positions, hunger, thirst);
             }, py::arg("seed"), py::arg("agent_position"), py::arg("resource_positions"), py::arg("hunger") = 0, py::arg("thirst") = 0)
        .def("wait", &hominis::FoodSimulation::wait)
        .def("observation", &hominis::FoodSimulation::observation)
        .def("step", [](hominis::FoodSimulation &simulation, int action)
             {
            if (action < 0 || action > 4)
                throw std::invalid_argument("L'action doit etre comprise entre 0 et 4.");
            return simulation.step(static_cast<hominis::Action>(action)); })
        .def_property_readonly("agent_position", [](const hominis::FoodSimulation &simulation)
                               {
            const auto position = simulation.world().agentPosition();
            return py::make_tuple(position.x, position.y); })
        .def_property_readonly("resource_positions", [](const hominis::FoodSimulation &simulation)
                               {
            std::vector<std::pair<int, int>> positions;
            for (int i = 0; i < simulation.world().targetCount(); ++i)
            {
                const auto position = simulation.world().targetPosition(i);
                positions.emplace_back(position.x, position.y);
            }
            return positions; })
        .def_property_readonly("respawn_timers", [](const hominis::FoodSimulation &simulation)
                               {
            std::vector<int> timers;
            for (int i = 0; i < simulation.world().targetCount(); ++i)
                timers.push_back(simulation.world().respawnRemaining(i));
            return timers; })
        .def_property_readonly("hunger", &hominis::FoodSimulation::hunger)
        .def_property_readonly("thirst", &hominis::FoodSimulation::thirst)
        .def_property_readonly("alive", &hominis::FoodSimulation::alive)
        .def_property_readonly("meals", &hominis::FoodSimulation::meals)
        .def_property_readonly("drinks", &hominis::FoodSimulation::drinks)
        .def_property_readonly("steps", &hominis::FoodSimulation::steps)
        .def_property_readonly("moves", &hominis::FoodSimulation::moves)
        .def_property_readonly("seed", [](const hominis::FoodSimulation &simulation)
                               { return simulation.world().seed(); })
        .def("baseline_action", [](const hominis::FoodSimulation &simulation, int foodIndex)
             { return static_cast<int>(hominis::baselineAction(simulation.world(), foodIndex)); },
             py::arg("food_index") = 0);
    module.attr("MAX_HUNGER") = hominis::FoodSimulation::maxHunger;
    module.attr("MAX_THIRST") = hominis::FoodSimulation::maxThirst;

    py::class_<hominis::FrozenNavigationAgent>(module, "FrozenNavigationAgent")
        .def(py::init<const std::filesystem::path &>())
        .def("values", &hominis::FrozenNavigationAgent::values)
        .def("choose_action", [](const hominis::FrozenNavigationAgent &agent, const hominis::World &world)
             { return static_cast<int>(agent.chooseAction(world)); })
        .def("choose_resource_action", [](const hominis::FrozenNavigationAgent &agent,
                                      const hominis::FoodSimulation &simulation, int resourceIndex)
             { return static_cast<int>(agent.chooseAction(simulation.world(), resourceIndex)); },
             py::arg("simulation"), py::arg("resource_index") = 0);

    py::class_<hominis::FrozenDecisionAgent>(module, "FrozenDecisionAgent")
        .def(py::init<const std::filesystem::path &>())
        .def("values", &hominis::FrozenDecisionAgent::values)
        .def("observation", &hominis::FrozenDecisionAgent::observation)
        .def("choose_decision", &hominis::FrozenDecisionAgent::chooseDecision,
             py::arg("simulation"), py::arg("previous_decision") = 0)
        .def_property_readonly("reading_count", &hominis::FrozenDecisionAgent::readingCount)
        .def_property_readonly("search_actions", &hominis::FrozenDecisionAgent::searchActions)
        .def_property_readonly("vision_radius", &hominis::FrozenDecisionAgent::visionRadius)
        .def_property_readonly("hysteresis_margin", &hominis::FrozenDecisionAgent::hysteresisMargin);
}
