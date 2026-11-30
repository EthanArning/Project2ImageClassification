// Perceptron.cpp
// Part 3: the Perceptron classifier.
//
// Idea: every class has a list of weights. The score of a class is the bias plus
// the weights of all the features that are 1. The class with the highest score wins.
// To train, we guess on each training image. When the guess is WRONG:
//    - add the image's features to the weights of the CORRECT class
//    - subtract them from the weights of the class we WRONGLY guessed
#include "Perceptron.h"
#include <algorithm>
#include <iostream>
#include <random>
using namespace std;

Perceptron::Perceptron(int epochs, unsigned seedValue, bool verboseOutput) {
    maxEpochs = epochs;
    seed = seedValue;
    verbose = verboseOutput;
    numClasses = 0;
    numFeatures = 0;
}

double Perceptron::score(int c, const FeatureVector& x) const {
    double total = weights[c][numFeatures];    // start with the bias
    for (int i = 0; i < numFeatures; i++) {
        if (x[i] == 1) {
            total += weights[c][i];
        }
    }
    return total;
}

int Perceptron::predict(const FeatureVector& x) const {
    int bestClass = 0;
    double bestScore = score(0, x);

    for (int c = 1; c < numClasses; c++) {
        double s = score(c, x);
        if (s > bestScore) {
            bestScore = s;
            bestClass = c;
        }
    }
    return bestClass;
}

void Perceptron::train(const vector<FeatureVector>& X, const vector<int>& y, int nClasses) {
    numClasses = nClasses;
    numFeatures = X[0].size();
    int numImages = X.size();

    // Start with every weight and bias equal to 0.
    weights.assign(numClasses, vector<double>(numFeatures + 1, 0.0));

    // "order" is the order we visit the training images in.
    // It starts as 0, 1, 2, ... and gets shuffled before every epoch.
    vector<int> order(numImages);
    for (int i = 0; i < numImages; i++) {
        order[i] = i;
    }
    mt19937 rng(seed);    // random number generator

    // One epoch = one full pass over the training images.
    for (int epoch = 1; epoch <= maxEpochs; epoch++) {
        shuffle(order.begin(), order.end(), rng);
        int mistakes = 0;

        for (int j = 0; j < numImages; j++) {
            int n = order[j];
            int guess = predict(X[n]);
            int truth = y[n];

            if (guess != truth) {
                mistakes++;

                // fix the weights of the correct class and the wrong class
                for (int i = 0; i < numFeatures; i++) {
                    if (X[n][i] == 1) {
                        weights[truth][i] += 1.0;
                        weights[guess][i] -= 1.0;
                    }
                }
                // and fix their biases too
                weights[truth][numFeatures] += 1.0;
                weights[guess][numFeatures] -= 1.0;
            }
        }

        if (verbose) {
            cout << "  epoch " << epoch << ": " << mistakes << " mistakes\n";
        }

        // no mistakes at all means we are done early
        if (mistakes == 0) {
            break;
        }
    }
}
