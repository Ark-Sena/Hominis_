#include "frozen_navigation.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>

namespace hominis
{
    namespace
    {
        template <std::size_t Inputs, std::size_t Outputs>
        void readLayer(std::istream &file, DenseLayer<Inputs, Outputs> &layer,
                       std::size_t inputCount = Inputs, std::size_t outputCount = Outputs)
        {
            const auto read = [&file](float &value)
            {
                if (!(file >> value) || !std::isfinite(value))
                    throw std::runtime_error("Poids du reseau manquant ou invalide.");
            };
            for (std::size_t neuron = 0; neuron < outputCount; ++neuron)
                for (std::size_t i = 0; i < inputCount; ++i)
                    read(layer.weights[neuron][i]);
            for (std::size_t neuron = 0; neuron < outputCount; ++neuron)
                read(layer.biases[neuron]);
        }

        template <std::size_t Inputs, std::size_t Outputs>
        std::array<float, Outputs> forward(const DenseLayer<Inputs, Outputs> &layer,
                                           const std::array<float, Inputs> &input, bool relu,
                                           std::size_t inputCount = Inputs)
        {
            std::array<float, Outputs> output{};
            for (std::size_t neuron = 0; neuron < Outputs; ++neuron)
            {
                float sum = layer.biases[neuron];
                for (std::size_t i = 0; i < inputCount; ++i)
                    sum += layer.weights[neuron][i] * input[i];
                output[neuron] = relu ? std::max(0.0F, sum) : sum;
            }
            return output;
        }
    }

    FrozenNavigationAgent::FrozenNavigationAgent(const std::filesystem::path &path)
    {
        std::ifstream file(path);
        file.imbue(std::locale::classic());
        if (!file)
            throw std::runtime_error("Impossible d'ouvrir le modele de navigation.");

        std::string format;
        std::array<int, 4> architecture{};
        file >> format;
        for (int &size : architecture)
            file >> size;
        if (!file || format != "HOMINIS_NAVIGATION_V2" ||
            architecture != std::array<int, 4>{4, 32, 32, 4})
        {
            throw std::runtime_error("Format du modele de navigation invalide.");
        }
        readLayer(file, first_);
        readLayer(file, second_);
        readLayer(file, last_);
        std::string extra;
        if (file >> extra)
            throw std::runtime_error("Le fichier contient des poids en trop.");
    }

    std::array<float, 4> FrozenNavigationAgent::values(const std::array<float, 4> &observation) const
    {
        const auto h1 = forward(first_, observation, true);
        const auto h2 = forward(second_, h1, true);
        return forward(last_, h2, false);
    }

    Action FrozenNavigationAgent::chooseAction(const World &world, int targetIndex) const
    {
        if (!world.targetAvailable(targetIndex))
            throw std::invalid_argument("La cible demandee est absente.");
        const Position agent = world.agentPosition();
        const Position target = world.targetPosition(targetIndex);
        const std::array<float, 4> observation{
            static_cast<float>(agent.x) / (World::width - 1),
            static_cast<float>(agent.y) / (World::height - 1),
            static_cast<float>(target.x) / (World::width - 1),
            static_cast<float>(target.y) / (World::height - 1)};
        const auto scores = values(observation);
        const auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
        return static_cast<Action>(best);
    }

    FrozenDecisionAgent::FrozenDecisionAgent(const std::filesystem::path &path)
    {
        std::ifstream file(path);
        file.imbue(std::locale::classic());
        if (!file)
            throw std::runtime_error("Impossible d'ouvrir le modele de decision.");

        std::string format;
        std::array<int, 4> architecture{};
        file >> format;
        for (int &size : architecture)
            file >> size;
        const bool searchFormat = (format == "HOMINIS_DECISION_V5");
        if (format != "HOMINIS_DECISION_V3" && !searchFormat)
            throw std::runtime_error("Format de modele de decision non supporte (V3 ou V5 attendu).");

        int delay = 0, maskAbsent = 0, meanScores = 0, needSymmetry = 0, edgeMask = 0;
        float margin = 0;
        file >> delay >> maskAbsent >> meanScores >> needSymmetry >> margin;
        if (searchFormat)
            file >> visionRadius_ >> edgeMask;

        inputCount_ = architecture[0];
        outputCount_ = architecture[3];
        const std::array<int, 4> expectedArch{searchFormat ? 24 : 20, 32, 32, searchFormat ? 9 : 5};
        if (!file || delay != 50 || maskAbsent != 1 || meanScores != 1 || needSymmetry != 1 ||
            margin != hysteresisMargin() || (searchFormat && edgeMask != 1) ||
            visionRadius_ < 0 || visionRadius_ > 63 || architecture != expectedArch)
        {
            throw std::runtime_error("En-tete du modele de decision incompatible.");
        }

        readLayer(file, first_, inputCount_);
        readLayer(file, second_);
        readLayer(file, last_, 32, outputCount_);
        std::string extra;
        if (file >> extra)
            throw std::runtime_error("Le fichier contient des poids en trop.");
    }

    std::vector<float> FrozenDecisionAgent::values(const std::vector<float> &observation) const
    {
        if (static_cast<int>(observation.size()) != inputCount_)
            throw std::invalid_argument("Nombre d'entrees du decideur incorrect.");

        // Colonnes par ressource : (x, y, distance, respawn, visibilite)
        constexpr std::array<std::array<int, 5>, 4> fields{{
            {4, 5, 6, 16, 20}, {7, 8, 9, 17, 21}, {10, 11, 12, 18, 22}, {13, 14, 15, 19, 23}}};
        constexpr std::array<int, 24> swapNeedsOrder{
            0, 1, 3, 2, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7, 8, 9, 18, 19, 16, 17, 22, 23, 20, 21};

        const int fieldsPerResource = searchActions() ? 5 : 4;
        std::array<double, 9> total{};

        // Moyenne des 8 lectures symetriques : (echange besoins) x (echange N1/N2) x (echange E1/E2)
        for (int swapNeeds = 0; swapNeeds < 2; ++swapNeeds)
        {
            for (int swapWater = 0; swapWater < 2; ++swapWater)
            {
                for (int swapFood = 0; swapFood < 2; ++swapFood)
                {
                    std::array<float, 24> input{};
                    for (int i = 0; i < inputCount_; ++i)
                        input[i] = observation[swapNeeds ? swapNeedsOrder[i] : i];
                    if (swapFood)
                        for (int i = 0; i < fieldsPerResource; ++i)
                            std::swap(input[fields[0][i]], input[fields[1][i]]);
                    if (swapWater)
                        for (int i = 0; i < fieldsPerResource; ++i)
                            std::swap(input[fields[2][i]], input[fields[3][i]]);

                    const auto h1 = forward(first_, input, true, inputCount_);
                    const auto h2 = forward(second_, h1, true);
                    auto scores = forward(last_, h2, false);

                    // Realigner les scores sur les ressources physiques d'origine
                    if (swapFood)
                        std::swap(scores[1], scores[2]);
                    if (swapWater)
                        std::swap(scores[3], scores[4]);
                    if (swapNeeds)
                    {
                        std::swap(scores[1], scores[3]);
                        std::swap(scores[2], scores[4]);
                    }
                    for (int i = 0; i < outputCount_; ++i)
                        total[i] += scores[i];
                }
            }
        }

        std::vector<float> output(outputCount_);
        for (int i = 0; i < outputCount_; ++i)
            output[i] = static_cast<float>(total[i] / readingCount());

        // Masquage des ressources indisponibles/invisibles et des sorties hors grille
        const float unavailable = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < 4; ++i)
            if (searchActions() ? observation[20 + i] <= 0 : observation[16 + i] > 0)
                output[i + 1] = unavailable;
        if (searchActions())
        {
            if (observation[1] <= 0) output[5] = unavailable;
            if (observation[1] >= 1) output[6] = unavailable;
            if (observation[0] <= 0) output[7] = unavailable;
            if (observation[0] >= 1) output[8] = unavailable;
        }
        return output;
    }

    std::vector<float> FrozenDecisionAgent::observation(const FoodSimulation &simulation) const
    {
        auto result = simulation.observation();
        if (!searchActions())
            return result;
        const auto &world = simulation.world();
        const Position agent = world.agentPosition();
        for (int i = 0; i < 4; ++i)
        {
            const Position target = world.targetPosition(i);
            const bool visible = world.targetAvailable(i) &&
                std::max(std::abs(target.x - agent.x), std::abs(target.y - agent.y)) <= visionRadius_;
            if (visionRadius_ < 63 && !visible)
            {
                std::fill(result.begin() + 4 + 3 * i, result.begin() + 7 + 3 * i, 0.0F);
                result[16 + i] = 0.0F;
            }
            result.push_back(visible ? 1.0F : 0.0F);
        }
        return result;
    }

    int FrozenDecisionAgent::chooseDecision(const FoodSimulation &simulation, int previousDecision) const
    {
        if (previousDecision < 0 || previousDecision >= outputCount_)
            throw std::invalid_argument("La decision precedente est invalide.");
        const auto scores = values(observation(simulation));
        const int best = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
        if (previousDecision > 0 && previousDecision <= 4 && best > 0 && best <= 4 &&
            std::isfinite(scores[previousDecision]) && scores[best] - scores[previousDecision] < hysteresisMargin())
            return previousDecision;
        return best;
    }
}
