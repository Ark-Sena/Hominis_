#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <vector>

namespace hominis
{
    struct Position
    {
        int x = 0;
        int y = 0;

        bool operator==(const Position &) const = default;
    };

    enum class Action
    {
        Up,
        Down,
        Left,
        Right,
        Stay
    };

    enum class Cell
    {
        Empty = 0,
        Target
    };

    class World
    {
    public:
        static constexpr int width = 64;
        static constexpr int height = 64;

        explicit World(std::uint32_t seed, int targetCount = 1, int respawnDelay = 0);
        // Une distance maximale de 0 autorise une cible sur toute la grille.
        void reset(std::uint32_t seed, int maxTargetDistance = 0);
        void resetAt(std::uint32_t seed, Position agent, Position target,
                     int maxTargetDistance = 0);
        void resetAt(std::uint32_t seed, Position agent, const std::vector<Position> &targets,
                     int maxTargetDistance = 0);

        Position agentPosition() const;
        Position targetPosition(int index = 0) const;
        int targetCount() const { return static_cast<int>(targets_.size()); }
        int respawnDelay() const { return respawnDelay_; }
        int respawnRemaining(int index) const { return respawnTimers_.at(index); }
        bool targetAvailable(int index) const { return respawnRemaining(index) == 0; }
        Cell cellAt(Position position) const;

        // Renvoie true si l'agent atteint la cible pendant ce deplacement.
        // La cible est remplacee tout de suite ou apres son delai de reapparition.
        bool step(Action action);
        void wait();

        std::uint32_t seed() const { return seed_; }
        std::uint64_t steps() const { return steps_; }
        std::uint64_t targetsReached() const { return targetsReached_; }
        int lastReached() const { return lastReached_; }

    private:
        void resetState(std::uint32_t seed, int maxTargetDistance);
        static bool isInside(Position position);
        Position randomPosition();
        void placeTarget(int index);
        void advanceRespawns(int justConsumed = -1);

        // Les cases contiennent les ressources ; l'agent a sa propre position.
        std::array<std::array<Cell, width>, height> cells_{};
        Position agent_;
        std::vector<Position> targets_;
        std::vector<int> respawnTimers_;
        int respawnDelay_ = 0;
        std::mt19937 random_;
        std::uint32_t seed_ = 0;
        int maxTargetDistance_ = 0;
        std::uint64_t steps_ = 0;
        std::uint64_t targetsReached_ = 0;
        int lastReached_ = -1;
    };

    class FoodSimulation
    {
    public:
        static constexpr int maxHunger = 200;
        static constexpr int maxThirst = 200;

        explicit FoodSimulation(std::uint32_t seed);
        void reset(std::uint32_t seed, int initialHunger = 0, int initialThirst = 0);
        void resetAt(std::uint32_t seed, Position agent, const std::vector<Position> &resources,
                     int initialHunger = 0, int initialThirst = 0);
        bool step(Action action);
        void wait();

        const World &world() const { return world_; }
        std::vector<float> observation() const;
        int hunger() const { return hunger_; }
        int thirst() const { return thirst_; }
        int foodCount() const { return 2; }
        bool alive() const { return hunger_ < maxHunger && thirst_ < maxThirst; }
        std::uint64_t meals() const { return world_.targetsReached() - drinks_; }
        std::uint64_t drinks() const { return drinks_; }
        std::uint64_t steps() const { return steps_; }
        std::uint64_t moves() const { return world_.steps(); }

    private:
        World world_;
        int hunger_ = 0;
        int thirst_ = 0;
        std::uint64_t drinks_ = 0;
        // Le temps compte aussi les attentes, qui ne deplacent pas le monde.
        std::uint64_t steps_ = 0;
    };

    Action baselineAction(const World &world, int targetIndex = 0);
}
