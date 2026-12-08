#include "world.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace hominis
{
    World::World(std::uint32_t seed, int targetCount, int respawnDelay) : respawnDelay_(respawnDelay)
    {
        if (targetCount < 1 || targetCount > 4)
            throw std::invalid_argument("Le monde accepte entre une et quatre cibles.");
        if (respawnDelay < 0)
            throw std::invalid_argument("Le delai de reapparition doit etre positif ou nul.");
        targets_.resize(targetCount);
        respawnTimers_.resize(targetCount);
        reset(seed);
    }

    void World::reset(std::uint32_t seed, int maxTargetDistance)
    {
        resetState(seed, maxTargetDistance);
        agent_ = randomPosition();
        for (int i = 0; i < targetCount(); ++i)
            placeTarget(i);
    }

    void World::resetAt(std::uint32_t seed, Position agent, Position target,
                        int maxTargetDistance)
    {
        resetAt(seed, agent, std::vector<Position>{target}, maxTargetDistance);
    }

    void World::resetAt(std::uint32_t seed, Position agent, const std::vector<Position> &targets,
                        int maxTargetDistance)
    {
        if (!isInside(agent) || targets.size() != targets_.size())
            throw std::invalid_argument("Depart ou nombre de cibles invalide.");
        for (std::size_t i = 0; i < targets.size(); ++i)
        {
            const Position target = targets[i];
            if (!isInside(target) || agent == target)
                throw std::invalid_argument("Les cibles doivent etre dans la grille et hors de l'agent.");
            for (std::size_t j = 0; j < i; ++j)
                if (target == targets[j])
                    throw std::invalid_argument("Deux cibles ne peuvent pas occuper la meme case.");
            const int distance = std::abs(target.x - agent.x) + std::abs(target.y - agent.y);
            if (maxTargetDistance > 0 && distance > maxTargetDistance)
                throw std::invalid_argument("La cible depasse la distance maximale.");
        }
        resetState(seed, maxTargetDistance);
        agent_ = agent;
        targets_ = targets;
        for (const Position target : targets_)
            cells_[target.y][target.x] = Cell::Target;
    }

    void World::resetState(std::uint32_t seed, int maxTargetDistance)
    {
        if (maxTargetDistance < 0 || maxTargetDistance > width + height - 2)
        {
            throw std::invalid_argument("La distance maximale doit etre comprise entre 0 et 126.");
        }
        seed_ = seed;
        maxTargetDistance_ = maxTargetDistance;
        random_.seed(seed);
        steps_ = 0;
        targetsReached_ = 0;
        lastReached_ = -1;
        std::fill(respawnTimers_.begin(), respawnTimers_.end(), 0);

        for (auto &row : cells_)
        {
            row.fill(Cell::Empty);
        }

    }

    Position World::agentPosition() const
    {
        return agent_;
    }

    Position World::targetPosition(int index) const
    {
        return targets_.at(index);
    }

    Cell World::cellAt(Position position) const
    {
        if (!isInside(position))
        {
            throw std::out_of_range("Cette case est hors de la grille.");
        }
        return cells_[position.y][position.x];
    }

    bool World::step(Action action)
    {
        Position next = agent_;
        switch (action)
        {
        case Action::Up:    --next.y; break;
        case Action::Down:  ++next.y; break;
        case Action::Left:  --next.x; break;
        case Action::Right: ++next.x; break;
        case Action::Stay: break;
        default:
            throw std::invalid_argument("Action inconnue.");
        }

        if (isInside(next))
        {
            agent_ = next;
        }
        ++steps_;
        lastReached_ = -1;

        for (int i = 0; i < targetCount(); ++i)
        {
            if (targetAvailable(i) && agent_ == targets_[i])
            {
                cells_[agent_.y][agent_.x] = Cell::Empty;
                ++targetsReached_;
                lastReached_ = i;
                targets_[i] = {-1, -1};
                respawnTimers_[i] = respawnDelay_;
                if (respawnDelay_ == 0)
                    placeTarget(i);
                // La consommation ne retire pas un pas au nouveau compteur.
                advanceRespawns(i);
                return true;
            }
        }
        advanceRespawns();
        return false;
    }

    void World::wait()
    {
        lastReached_ = -1;
        advanceRespawns();
    }

    void World::advanceRespawns(int justConsumed)
    {
        for (int i = 0; i < targetCount(); ++i)
        {
            if (i != justConsumed && respawnTimers_[i] > 0 && --respawnTimers_[i] == 0)
                placeTarget(i);
        }
    }

    bool World::isInside(Position position)
    {
        return position.x >= 0 && position.x < width
            && position.y >= 0 && position.y < height;
    }

    Position World::randomPosition()
    {
        // 4096 divise exactement la plage de mt19937 : chaque case est equiprobable.
        const std::uint32_t cell = random_() % (width * height);
        return {static_cast<int>(cell % width), static_cast<int>(cell / width)};
    }

    void World::placeTarget(int index)
    {
        Position target;
        int distance;
        do
        {
            target = randomPosition();
            distance = std::abs(target.x - agent_.x) + std::abs(target.y - agent_.y);
        } while (distance == 0 || cells_[target.y][target.x] != Cell::Empty
                 || (maxTargetDistance_ > 0 && distance > maxTargetDistance_));

        targets_[index] = target;
        cells_[target.y][target.x] = Cell::Target;
    }

    Action baselineAction(const World &world, int targetIndex)
    {
        const Position agent = world.agentPosition();
        const Position target = world.targetPosition(targetIndex);

        // D'abord la bonne colonne, puis la bonne ligne.
        if (target.x < agent.x) return Action::Left;
        if (target.x > agent.x) return Action::Right;
        if (target.y < agent.y) return Action::Up;
        return Action::Down;
    }

    FoodSimulation::FoodSimulation(std::uint32_t seed) : world_(seed, 4, 50) {}

    namespace
    {
        void checkNeeds(int hunger, int thirst)
        {
            if (hunger < 0 || hunger >= FoodSimulation::maxHunger)
                throw std::invalid_argument("La faim initiale doit etre comprise entre 0 et 199.");
            if (thirst < 0 || thirst >= FoodSimulation::maxThirst)
                throw std::invalid_argument("La soif initiale doit etre comprise entre 0 et 199.");
        }
    }

    void FoodSimulation::reset(std::uint32_t seed, int initialHunger, int initialThirst)
    {
        checkNeeds(initialHunger, initialThirst);
        world_.reset(seed);
        hunger_ = initialHunger;
        thirst_ = initialThirst;
        drinks_ = 0;
        steps_ = 0;
    }

    void FoodSimulation::resetAt(std::uint32_t seed, Position agent,
                                 const std::vector<Position> &resources, int initialHunger, int initialThirst)
    {
        checkNeeds(initialHunger, initialThirst);
        world_.resetAt(seed, agent, resources);
        hunger_ = initialHunger;
        thirst_ = initialThirst;
        drinks_ = 0;
        steps_ = 0;
    }

    bool FoodSimulation::step(Action action)
    {
        if (!alive()) return false;

        const bool consumed = world_.step(action);
        ++steps_;
        ++hunger_;
        ++thirst_;
        // Les nourritures occupent les premiers indices, puis viennent les eaux.
        const bool ate = consumed && world_.lastReached() < 2;
        if (ate)
            hunger_ = 0;
        else if (consumed)
        {
            thirst_ = 0;
            ++drinks_;
        }
        return ate;
    }

    void FoodSimulation::wait()
    {
        if (!alive()) return;
        world_.wait();
        ++steps_;
        ++hunger_;
        ++thirst_;
    }

    std::vector<float> FoodSimulation::observation() const
    {
        const Position agent = world_.agentPosition();
        std::vector<float> values{
            static_cast<float>(agent.x / 63.0), static_cast<float>(agent.y / 63.0),
            static_cast<float>(hunger_ / 200.0), static_cast<float>(thirst_ / 200.0)};
        for (int i = 0; i < world_.targetCount(); ++i)
        {
            if (world_.targetAvailable(i))
            {
                const Position resource = world_.targetPosition(i);
                const int distance = std::abs(resource.x - agent.x) + std::abs(resource.y - agent.y);
                values.push_back(static_cast<float>(resource.x / 63.0));
                values.push_back(static_cast<float>(resource.y / 63.0));
                values.push_back(static_cast<float>(distance / 126.0));
            }
            else
                values.insert(values.end(), {0.0F, 0.0F, 0.0F});
        }
        for (int i = 0; i < 4; ++i)
            values.push_back(static_cast<float>(world_.respawnRemaining(i) / 50.0));
        return values;
    }
}
