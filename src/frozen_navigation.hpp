#pragma once

#include "world.hpp"

#include <array>
#include <cstddef>
#include <filesystem>

namespace hominis
{
    template <std::size_t Inputs, std::size_t Outputs>
    struct DenseLayer
    {
        std::array<std::array<float, Inputs>, Outputs> weights{};
        std::array<float, Outputs> biases{};
    };

    class FrozenNavigationAgent
    {
    public:
        explicit FrozenNavigationAgent(const std::filesystem::path &path);
        std::array<float, 4> values(const std::array<float, 4> &observation) const;
        Action chooseAction(const World &world, int targetIndex = 0) const;

    private:
        DenseLayer<4, 32> first_;
        DenseLayer<32, 32> second_;
        DenseLayer<32, 4> last_;
    };

    class FrozenDecisionAgent
    {
    public:
        explicit FrozenDecisionAgent(const std::filesystem::path &path);
        std::vector<float> values(const std::vector<float> &observation) const;
        std::vector<float> observation(const FoodSimulation &simulation) const;
        int chooseDecision(const FoodSimulation &simulation, int previousDecision = 0) const;
        bool searchActions() const { return outputCount_ == 9; }
        int visionRadius() const { return visionRadius_; }
        int readingCount() const { return 8; }
        float hysteresisMargin() const { return 0.02F; }

    private:
        int inputCount_ = 20;
        int outputCount_ = 5;
        int visionRadius_ = 63;
        DenseLayer<24, 32> first_;
        DenseLayer<32, 32> second_;
        DenseLayer<32, 9> last_;
    };
}
