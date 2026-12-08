#include "frozen_navigation.hpp"
#include "world.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_sdlrenderer3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hominis
{
    namespace
    {
        constexpr float cellSize = 10.0F;
        constexpr float boardX = 20.0F;
        constexpr float boardY = 20.0F;
        constexpr std::uint64_t defaultStepLimit = 10000;

        struct ViewerState
        {
            FoodSimulation food;
            int controller = 0; // 0: decideur appris, 1: navigation seule, 2: baseline
            int modelIndex = 0;
            int targetIndex = 0;
            int lastDecision = -1;
            int speed = 30;
            bool paused = false;
            bool limitEpisode = true;
            std::uint32_t requestedSeed = 0;
            std::uint64_t actualMoves = 0;
            std::uint64_t returns = 0;
            Position previousPosition{};
            bool previousMoved = false;
            double accumulator = 0.0;

            explicit ViewerState(std::uint32_t seed) : food(seed), requestedSeed(seed) {}

            bool reachedLimit() const
            {
                return limitEpisode && food.steps() >= defaultStepLimit;
            }

            void reset(std::uint32_t seed)
            {
                food.reset(seed);
                targetIndex = 0;
                lastDecision = -1;
                actualMoves = 0;
                returns = 0;
                previousMoved = false;
                accumulator = 0.0;
            }
        };

        void drawWorld(SDL_Renderer *renderer, const World &world, bool alive, int targetIndex,
                       int foodCount, int visionRadius)
        {
            SDL_SetRenderDrawColor(renderer, 19, 28, 35, 255);
            const SDL_FRect board{boardX, boardY, World::width * cellSize, World::height * cellSize};
            SDL_RenderFillRect(renderer, &board);

            SDL_SetRenderDrawColor(renderer, 40, 52, 62, 255);
            for (int x = 0; x <= World::width; ++x)
            {
                const float px = boardX + x * cellSize;
                SDL_RenderLine(renderer, px, boardY, px, boardY + World::height * cellSize);
            }
            for (int y = 0; y <= World::height; ++y)
            {
                const float py = boardY + y * cellSize;
                SDL_RenderLine(renderer, boardX, py, boardX + World::width * cellSize, py);
            }

            // Ressources (vert = nourriture, bleu = eau, contour blanc = cible choisie)
            for (int i = 0; i < world.targetCount(); ++i)
            {
                if (!world.targetAvailable(i))
                    continue;
                const Position target = world.targetPosition(i);
                if (i < foodCount)
                    SDL_SetRenderDrawColor(renderer, 111, 198, 139, 255);
                else
                    SDL_SetRenderDrawColor(renderer, 91, 172, 240, 255);
                const SDL_FRect goal{
                    boardX + (target.x + 0.1F) * cellSize,
                    boardY + (target.y + 0.1F) * cellSize,
                    cellSize * 0.8F, cellSize * 0.8F};
                SDL_RenderFillRect(renderer, &goal);
                if (i == targetIndex)
                {
                    SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255);
                    SDL_RenderRect(renderer, &goal);
                }
            }

            // Cadre de vision limitee autour de l'agent
            const Position agent = world.agentPosition();
            if (visionRadius < 63)
            {
                const int left = std::max(0, agent.x - visionRadius);
                const int top = std::max(0, agent.y - visionRadius);
                const int right = std::min(World::width - 1, agent.x + visionRadius);
                const int bottom = std::min(World::height - 1, agent.y + visionRadius);
                const SDL_FRect vision{boardX + left * cellSize, boardY + top * cellSize,
                                       (right - left + 1) * cellSize, (bottom - top + 1) * cellSize};
                SDL_SetRenderDrawColor(renderer, 160, 190, 210, 255);
                SDL_RenderRect(renderer, &vision);
            }

            // Agent (jaune = vivant, rouge = mort)
            if (alive)
                SDL_SetRenderDrawColor(renderer, 242, 190, 87, 255);
            else
                SDL_SetRenderDrawColor(renderer, 218, 88, 88, 255);
            const SDL_FRect human{
                boardX + (agent.x + 0.15F) * cellSize,
                boardY + (agent.y + 0.15F) * cellSize,
                cellSize * 0.7F, cellSize * 0.7F};
            SDL_RenderFillRect(renderer, &human);
        }

        void stepSimulation(ViewerState &state, const FrozenNavigationAgent &navigation,
                            const std::vector<FrozenDecisionAgent> &decisions)
        {
            if (!state.food.alive() || state.reachedLimit())
                return;

            const World &world = state.food.world();
            const Position before = world.agentPosition();
            const auto &decisionAgent = decisions[state.modelIndex];

            state.lastDecision = state.controller == 0
                                     ? decisionAgent.chooseDecision(state.food, std::max(state.lastDecision, 0))
                                     : state.targetIndex + 1;

            if (state.lastDecision == 0)
            {
                state.food.wait();
            }
            else if (state.lastDecision > world.targetCount())
            {
                state.food.step(static_cast<Action>(state.lastDecision - world.targetCount() - 1));
            }
            else
            {
                const int chosen = state.lastDecision - 1;
                const bool visible = state.controller != 0 || !decisionAgent.searchActions() ||
                                     decisionAgent.observation(state.food)[20 + chosen] > 0;
                if (!world.targetAvailable(chosen) || !visible)
                    state.food.step(Action::Stay);
                else
                    state.food.step(state.controller == 2 ? baselineAction(world, chosen)
                                                          : navigation.chooseAction(world, chosen));
            }

            const Position after = world.agentPosition();
            const bool moved = before != after;
            state.actualMoves += moved;
            if (moved && state.previousMoved && after == state.previousPosition)
                ++state.returns;
            state.previousPosition = before;
            state.previousMoved = moved;

            if (!state.food.alive() || state.reachedLimit())
            {
                state.paused = true;
                state.accumulator = 0.0;
            }
        }

        void drawSidebar(ViewerState &state, const FrozenNavigationAgent &navigation,
                         const std::vector<FrozenDecisionAgent> &decisions,
                         const std::vector<const char *> &modelNames, std::mt19937 &seedGenerator)
        {
            const World &world = state.food.world();
            ImGui::SetNextWindowPos({680, 20}, ImGuiCond_Always);
            ImGui::SetNextWindowSize({420, 780}, ImGuiCond_Always);
            ImGui::Begin("Simulation", nullptr,
                         ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);

            // Selection du controleur et du modele
            if (ImGui::Combo("Controleur", &state.controller,
                             "Decideur appris\0Navigation seule\0Baseline programmee\0"))
                state.reset(world.seed());

            if (state.controller == 0)
            {
                if (ImGui::Combo("Modele", &state.modelIndex, modelNames.data(),
                                 static_cast<int>(modelNames.size())))
                    state.reset(world.seed());
                const auto &decision = decisions[state.modelIndex];
                ImGui::TextWrapped("Le decideur choisit quand partir, manger ou boire.");
                ImGui::Text("Lectures : %d | Hysteresis : %.2f", decision.readingCount(),
                            decision.hysteresisMargin());
                if (decision.searchActions())
                    ImGui::Text("Vision : %d cases (cadre clair)", decision.visionRadius());
            }
            else
            {
                ImGui::RadioButton("Nourriture 1", &state.targetIndex, 0);
                ImGui::SameLine();
                ImGui::RadioButton("Nourriture 2", &state.targetIndex, 1);
                ImGui::RadioButton("Eau 1", &state.targetIndex, 2);
                ImGui::SameLine();
                ImGui::RadioButton("Eau 2", &state.targetIndex, 3);
            }

            ImGui::Text("Reapparition : %d pas", world.respawnDelay());
            if (state.lastDecision < 0)
                ImGui::TextUnformatted("Choix : aucun pas effectue");
            else if (state.lastDecision == 0)
                ImGui::TextUnformatted("Choix : attendre");
            else if (state.lastDecision > world.targetCount())
            {
                const char *directions[]{"haut", "bas", "gauche", "droite"};
                ImGui::Text("Choix : chercher vers %s",
                            directions[state.lastDecision - world.targetCount() - 1]);
            }
            else
            {
                const bool isFood = state.lastDecision <= state.food.foodCount();
                const int num = isFood ? state.lastDecision : state.lastDecision - state.food.foodCount();
                ImGui::Text("Choix : avancer vers %c%d", isFood ? 'N' : 'E', num);
            }

            // Controles de lecture et de seed
            ImGui::Separator();
            if (ImGui::Checkbox("Arret a 10 000 pas", &state.limitEpisode) && state.reachedLimit())
            {
                state.paused = true;
                state.accumulator = 0.0;
            }
            const bool limited = state.reachedLimit();
            ImGui::BeginDisabled(!state.food.alive() || limited);
            if (ImGui::Button(state.paused ? "Reprendre" : "Pause"))
            {
                state.paused = !state.paused;
                state.accumulator = 0.0;
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(!state.paused);
            if (ImGui::Button("1 pas"))
                stepSimulation(state, navigation, decisions);
            ImGui::EndDisabled();
            ImGui::EndDisabled();
            ImGui::SliderInt("Pas/s", &state.speed, 1, 200);

            ImGui::Separator();
            ImGui::InputScalar("Seed", ImGuiDataType_U32, &state.requestedSeed);
            if (ImGui::Button("Reinitialiser", {-1.0F, 0.0F}))
                state.reset(state.requestedSeed);
            if (ImGui::Button("Seed aleatoire", {-1.0F, 0.0F}))
            {
                do
                {
                    state.requestedSeed = static_cast<std::uint32_t>(seedGenerator());
                } while (state.requestedSeed == world.seed());
                state.reset(state.requestedSeed);
            }

            // Statistiques et etat des besoins
            ImGui::Separator();
            const Position agent = world.agentPosition();
            const auto steps = state.food.steps();
            ImGui::Text("Seed active : %u", static_cast<unsigned int>(world.seed()));
            ImGui::Text("Pas effectues : %llu", static_cast<unsigned long long>(steps));
            ImGui::Text("Tentatives : %llu | Attentes : %llu",
                        static_cast<unsigned long long>(state.food.moves()),
                        static_cast<unsigned long long>(steps - state.food.moves()));
            ImGui::Text("Deplacements reels : %llu (%.2f %%)",
                        static_cast<unsigned long long>(state.actualMoves),
                        steps ? 100.0 * state.actualMoves / steps : 0.0);
            ImGui::Text("Allers-retours : %llu (%.3f / 1000 deplacements)",
                        static_cast<unsigned long long>(state.returns),
                        state.actualMoves ? 1000.0 * state.returns / state.actualMoves : 0.0);
            ImGui::Text("Repas : %llu | Boissons : %llu",
                        static_cast<unsigned long long>(state.food.meals()),
                        static_cast<unsigned long long>(state.food.drinks()));

            char label[48];
            SDL_snprintf(label, sizeof(label), "Faim : %d / %d",
                         state.food.hunger(), FoodSimulation::maxHunger);
            ImGui::ProgressBar(static_cast<float>(state.food.hunger()) / FoodSimulation::maxHunger,
                               {-1, 0}, label);
            SDL_snprintf(label, sizeof(label), "Soif : %d / %d",
                         state.food.thirst(), FoodSimulation::maxThirst);
            ImGui::ProgressBar(static_cast<float>(state.food.thirst()) / FoodSimulation::maxThirst,
                               {-1, 0}, label);

            if (state.food.alive())
                ImGui::TextUnformatted(limited ? "Etat : vivant a 10 000 pas" : "Etat : vivant");
            else
            {
                const char *cause = state.food.hunger() >= FoodSimulation::maxHunger
                                        ? (state.food.thirst() >= FoodSimulation::maxThirst ? "faim et soif" : "faim")
                                        : "soif";
                ImGui::TextColored({1, 0.4F, 0.4F, 1}, "Mort : %s - reinitialiser", cause);
            }

            ImGui::Text("Agent : (%d, %d)", agent.x, agent.y);
            for (int i = 0; i < world.targetCount(); ++i)
            {
                const bool isFood = i < state.food.foodCount();
                const int num = isFood ? i + 1 : i - state.food.foodCount() + 1;
                if (!world.targetAvailable(i))
                {
                    ImGui::Text("%c%d : retour dans %d pas", isFood ? 'N' : 'E', num,
                                world.respawnRemaining(i));
                    continue;
                }
                const Position target = world.targetPosition(i);
                const int distance = std::abs(target.x - agent.x) + std::abs(target.y - agent.y);
                ImGui::Text("%c%d : (%d, %d), distance %d", isFood ? 'N' : 'E', num,
                            target.x, target.y, distance);
            }

            ImGui::Separator();
            ImGui::TextColored({242 / 255.0F, 190 / 255.0F, 87 / 255.0F, 1}, "Jaune : agent");
            ImGui::TextColored({111 / 255.0F, 198 / 255.0F, 139 / 255.0F, 1}, "Vert : nourriture");
            ImGui::TextColored({91 / 255.0F, 172 / 255.0F, 240 / 255.0F, 1}, "Bleu : eau");
            ImGui::TextUnformatted("Blanc : cible choisie");
            ImGui::TextWrapped("+1 par pas, meme en attendant. Consommer remet le besoin a 0. Mort a 200.");
            ImGui::End();
        }
    }

    void runViewer(std::uint32_t initialSeed, const FrozenNavigationAgent &navigation,
                   const std::filesystem::path &modelDirectory)
    {
        const std::array<std::pair<const char *, const char *>, 4> choices{{
            {"Reference globale", "decision-symetrie-reference.txt"},
            {"Reference rayon 62", "decision-recherche-reference.txt"},
            {"Essai rayon 60", "decision-recherche-rayon60.txt"},
            {"Double DQN - rayon 60", "decision-recherche-rayon60-double-dqn.txt"}}};

        std::vector<FrozenDecisionAgent> decisions;
        std::vector<const char *> modelNames;
        for (const auto &[name, filename] : choices)
        {
            const auto path = modelDirectory / filename;
            if (std::filesystem::exists(path))
            {
                decisions.emplace_back(path);
                modelNames.push_back(name);
            }
        }
        if (decisions.empty())
            throw std::runtime_error("Aucun modele de decision dans le dossier models.");
        if (!SDL_Init(SDL_INIT_VIDEO))
            throw std::runtime_error(SDL_GetError());

        SDL_Window *window = SDL_CreateWindow("Hominis - Faim, soif et navigation", 1120, 820, 0);
        SDL_Renderer *renderer = window ? SDL_CreateRenderer(window, nullptr) : nullptr;
        if (!window || !renderer)
        {
            const std::string error = SDL_GetError();
            if (renderer)
                SDL_DestroyRenderer(renderer);
            if (window)
                SDL_DestroyWindow(window);
            SDL_Quit();
            throw std::runtime_error(error);
        }
        SDL_SetRenderVSync(renderer, 1);

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::StyleColorsDark();
        ImGui_ImplSDL3_InitForSDLRenderer(window, renderer);
        ImGui_ImplSDLRenderer3_Init(renderer);

        ViewerState state(initialSeed);
        std::mt19937 seedGenerator(std::random_device{}());
        auto previousTime = std::chrono::steady_clock::now();
        bool running = true;

        while (running)
        {
            SDL_Event event;
            while (SDL_PollEvent(&event))
            {
                ImGui_ImplSDL3_ProcessEvent(&event);
                if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
                    running = false;
            }
            if (!running)
                break;

            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - previousTime).count();
            previousTime = now;

            if (!state.paused)
            {
                state.accumulator += std::min(elapsed, 0.25);
                const double delay = 1.0 / state.speed;
                while (!state.paused && state.accumulator >= delay)
                {
                    state.accumulator -= delay;
                    stepSimulation(state, navigation, decisions);
                }
            }

            ImGui_ImplSDLRenderer3_NewFrame();
            ImGui_ImplSDL3_NewFrame();
            ImGui::NewFrame();
            drawSidebar(state, navigation, decisions, modelNames, seedGenerator);
            ImGui::Render();

            SDL_SetRenderDrawColor(renderer, 12, 18, 24, 255);
            SDL_RenderClear(renderer);
            drawWorld(renderer, state.food.world(), state.food.alive(),
                      state.controller == 0 ? state.lastDecision - 1 : state.targetIndex,
                      state.food.foodCount(),
                      state.controller == 0 ? decisions[state.modelIndex].visionRadius() : 63);
            ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), renderer);
            SDL_RenderPresent(renderer);
            SDL_Delay(1);
        }

        ImGui_ImplSDLRenderer3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
    }
}

int main(int, char *[])
{
    try
    {
        const char *basePath = SDL_GetBasePath();
        if (!basePath)
            throw std::runtime_error(SDL_GetError());
        const std::string directory(basePath);
        const std::filesystem::path executableDirectory(std::u8string(directory.begin(), directory.end()));
        const hominis::FrozenNavigationAgent navigation(executableDirectory / "models" / "navigation-reference.txt");
        hominis::runViewer(42, navigation, executableDirectory / "models");
        return 0;
    }
    catch (const std::exception &error)
    {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Hominis", error.what(), nullptr);
        return 1;
    }
}
