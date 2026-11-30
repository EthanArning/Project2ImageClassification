// Perceptron.h
// Part 3: the Perceptron classifier.
#pragma once
#include "Types.h"

class Perceptron {
public:
    Perceptron(int epochs = 10, unsigned seed = 1, bool verbose = false);

    // Learn from the training data.
    // X[i] is the feature list of image i, and y[i] is its correct label.
    void train(const vector<FeatureVector>& X, const vector<int>& y, int numClasses);

    // Guess the label of one image.
    int predict(const FeatureVector& x) const;

private:
    int maxEpochs;       // how many times to loop over the training data
    unsigned seed;       // makes the random shuffling repeatable
    bool verbose;        // if true, print the number of mistakes each epoch
    int numClasses;
    int numFeatures;

    // weights[c][i] is the weight of feature i for class c.
    // The LAST number in each row (index numFeatures) is the bias for that class.
    vector<vector<double>> weights;

    // The score of class c for image x
    double score(int c, const FeatureVector& x) const;
};
