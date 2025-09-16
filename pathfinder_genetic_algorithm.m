%% Genetic Algorithm for Pathfinding
%Finds optimal path through a binary obstacle map using a genetic
%algorithm. The algorithm evolves a population of candidate paths to
%minimise total cost.

%% Initialisation and user input
clear; clc; close all;

% Load map
try
    map = im2bw(imread('random_map.bmp'));
    fprintf("Map loaded successfully: %dx%d pixels \n", size(map));
catch ME
    error("Failed to load map file: %s", ME.message);
end

%Define start and finish points
start = [1,1];
finish = [500,500];

params = getUserParameters();

%% Main Genetic Algorithm
fprintf("\nRunning Genetic Algorithm...\n");
fprintf("Population size: %d, Generations %d\n", params.populationSize, params.generations);

% Initialise population
population = initialisePopulation(params.populationSize, params.pathPoints, start, finish, size(map));

% Evolution loop
bestFitnessHistory = zeros(params.generations, 1);
for g = 1:params.generations

    %Evaluate fitness of individuals
    fitnessValues = evaluatePopulation(population, map, params.penaltyWeight);
    bestFitnessHistory(g) = min(fitnessValues);

    %Create new generation
    newPopulation = createNewGeneration(population, fitnessValues, params);
    population = newPopulation;

    %Display progress
    if mod(g, 50) == 0
        fprintf("Generation %d: Best fitness = %.2f\n",g, bestFitnessHistory(g));
    end
end

%% Results and final evaluation

finalFitnessValues = evaluatePopulation(population, map, params.penaltyWeight);
[bestFitness, bestIndex] = min(finalFitnessValues);
bestPath = population(:,:,bestIndex);

fprintf("\nOptimisation complete\n");
fprintf("Best fitness: %.2f\n", bestFitness);
fprintf("Path length: %.2f pixels\n", calculatePathLength(bestPath));

figure(1);
imshow(map);
axis off;
hold on;
path = bestPath';
plot(path(:,1), path(:,2), "ro-", "LineWidth", 2, "MarkerSize", 6);
plot(path(1,1), path(1,2), "go", "MarkerSize", 10, "LineWidth", 2);
plot(path(end, 1), path(end, 2), "ro", "MarkerSize", 10, "LineWidth", 2);
title("Best path");


function params = getUserParameters()
    while true
       selectionChoice = input("Selection algorithm: 0=Roulette wheel; 1=Tournament; 2=Rank-based: ");
       if (~isnumeric(selectionChoice) || selectionChoice < 0 || selectionChoice > 2)
        disp("Input invalid");
        continue;
      else
        break;
      end
    end
    
    while true
       crossoverChoice = input("Crossover algorithm: 0.Single-point; 1.Uniform: ");
       if (~isnumeric(crossoverChoice) || crossoverChoice < 0 || crossoverChoice > 1)
        disp("Input invalid");
        continue;
      else
        break;
      end
    end
    
    while true
       mutationChoice = input("Mutation algorithm: 0.Random reset; 1.Swap: ");
       if (~isnumeric(mutationChoice) || mutationChoice < 0 || mutationChoice > 1)
        disp("Input invalid");
        continue;
      else
        break;
      end
    end

    params = struct( ...
        "populationSize", 100, ...
        "generations", 400, ...
        "mutationRate", 0.2, ...
        "crossoverRate", 0.8, ...
        "pathPoints", 10, ...
        "tournamentSize", 5, ...
        "penaltyWeight", 250, ...
        "selectionMethod", selectionChoice, ...
        "crossoverMethod", crossoverChoice, ...
        "mutationMethod", mutationChoice ...
        );
end

function population = initialisePopulation(population_size, n_p, start, finish, mapSize)
    %% Initialise population with random paths
    
    population = zeros(2,n_p,population_size);
    
    %create population 
    for i = 1:population_size
        % Generate random intermediate steps
        intermediate_steps = rand(n_p - 2, 2) .* [mapSize(2), mapSize(1)];
        intermediate_steps = max(intermediate_steps, 1);
        intermediate_steps = min(intermediate_steps, [mapSize(2), mapSize(1)]);

        path = [start; intermediate_steps; finish];
        population(:,:,i) = path';
    end
end

function fitnessValues = evaluatePopulation(population, map, penaltyWeight)
    %% Evaluate fitness for entire population

    popSize = size(population, 3);
    fitnessValues = zeros(1, popSize);

    for i = 1:popSize
        fitnessValues(i) = calculateFitness(population(:,:,i), map, penaltyWeight);
    end
end

function fitness = calculateFitness(chromosome, map, penaltyWeight)
    %% Calculate the fitness of a single chromosome
    %Fitness = path length + penalty for obstacles

    path = chromosome';
    pathLength = calculatePathLength(chromosome);
    penalty = calculatePenalty(path, map, penaltyWeight);

    fitness = penalty+pathLength;
end

function pathLength = calculatePathLength(chromosome)
    %% Calculate total Euclidean distance of the path

    path = chromosome';
    pathLength = 0;

    for i = 1:size(path, 1) - 1
        pathLength = pathLength + norm(path(i, :) - path(i + 1, :));
    end
end

function penalty = calculatePenalty(path, map, penaltyWeight)
    %% Calculate the penalty for path segments passing through obstacles

    penalty = 0;

    for i = 1:size(path, 1) - 1
        x1 = round(path(i, 1));
        y1 = round(path(i, 2));
        x2 = round(path(i + 1, 1));
        y2 = round(path(i + 1, 2));

        %Ensure coords are within bounds
        x1 = max(1, min(x1, size(map, 2)));
        y1 = max(1, min(y1, size(map, 1)));
        x2 = max(1, min(x2, size(map, 2)));
        y2 = max(1, min(y2, size(map, 1)));

        %Sample pixels along the line segment
        pixels = improfile(map, [x1, x2], [y1, y2]);

        %Add penalty for obstacle pixels (obstacle = 0)
        penalty = penalty + sum(pixels == 0) * penaltyWeight;
    end
end

function newPopulation = createNewGeneration(population, fitnessValues, params)
    %% Create new generation using selection, crossover and mutation

    popSize = size(population, 3);
    newPopulation = zeros(size(population));

    for i = 1:2:popSize
        %Select parents
        parent1Index = selectParents(fitnessValues, params.selectionMethod, params.tournamentSize);
        parent2Index = selectParents(fitnessValues, params.selectionMethod, params.tournamentSize);

        parent1 = population(:,:,parent1Index);
        parent2 = population(:,:,parent2Index);

        %Crossover
        [offspring1, offspring2] = crossoverFunc(parent1, parent2, params.crossoverMethod, params.crossoverRate);
        
        %Mutation
        offspring1 = mutate(offspring1, params.mutationMethod, params.mutationRate, params.pathPoints);
        offspring2 = mutate(offspring2, params.mutationMethod, params.mutationRate, params.pathPoints);

        %Add to a new population
        newPopulation(:,:,i) = offspring1;
        if i+1 <= popSize
            newPopulation(:,:,i+1) = offspring2;
        end
    end
end

function parentIndex = selectParents(fitnessValues, method, tournamentSize)
    %% Select a parent using a specified method

    if (method == 0)
        %Roulette: select indiviudals based on their fitness
        maxFitness = max(fitnessValues);
        adjustedFitness = maxFitness - fitnessValues + 1;
        probabilities = adjustedFitness / sum(adjustedFitness);
        cumulativeProbs = cumsum(probabilities);
        r = rand();
        parentIndex = find(cumulativeProbs >= r, 1, 'first');

    elseif (method == 1)
        %Tournament: holds a tournament between individuals
        candiates = randperm(length(fitnessValues), tournamentSize);
        [~, winnerIndex] = min(fitnessValues(candiates));
        parentIndex = candiates(winnerIndex);

    elseif (method == 2)
        %Rank-based: individuals are ranked based on their fitness, selection
        %probabilities are assigned based on their rank

        [~, rankOrder] = sort(fitnessValues, 'ascend');
        ranks = 1:length(fitnessValues);
        probabilities = ranks / sum(ranks);
        probabilities = probabilities(rankOrder);
        cumulativeProbs = cumsum(probabilities);
        r = rand();
        parentIndex = find(cumulativeProbs >= r, 1, 'first');
    end
end

function [offspring1, offspring2] = crossoverFunc(parent1, parent2, method, crossoverRate)

    if (method == 0 && rand() < crossoverRate)
        %single point crossover = crossover point is randomly selected
        
        crossoverPoint = randi(size(parent1,2) - 2) + 1;

        offspring1 = parent1;
        offspring1(:, crossoverPoint:end-1) = parent2(:, crossoverPoint:end-1);

        offspring2 = parent2;
        offspring2(:, crossoverPoint:end-1) = parent1(:, crossoverPoint:end-1);

    elseif (method == 1 && rand() < crossoverRate)
        %uniform crossover = each gene of the offspring is inherited from
        %either parent with equal probability

        mask = rand(size(parent1)) < 0.5;
        mask(:, 1) = false;
        mask(:, end) = false;

        offspring1 = parent1;
        offspring1(mask) = parent2(mask);

        offspring2 = parent2;
        offspring2(mask) = parent1(mask);
    else
        offspring1 = parent1;
        offspring2 = parent2;
    end
end

function mutatedChromosome = mutate(chromosome, method, mutationRate, pathPoints)
    mutatedChromosome = chromosome;

    if (method == 0 && rand() < mutationRate)
        %random reset mutation = a randomly selected gene is reset to a
        %random value
        geneIndex = randi(pathPoints - 2) + 1;

        mutatedChromosome(1, geneIndex) = rand() * 500 + 1;
        mutatedChromosome(2, geneIndex) = rand() * 500 + 1;

    elseif (method == 1 && rand() < mutationRate)
        %swap mutation, select two random intermediate points and swap them

        availableIndicies = 2:(pathPoints - 1);
        if length(availableIndicies) >= 2
            swapIndices = availableIndicies(randperm(length(availableIndicies), 2));
            temp = mutatedChromosome(:, swapIndices(1));
            mutatedChromosome(:, swapIndices(1)) = mutatedChromosome(:, swapIndices(2));
            mutatedChromosome(:, swapIndices(2)) = temp;
        end
    end
end
