// NaiveBayes.h
// Part 3: the Naive Bayes classifier.
#pragma once
#include "Types.h"

class NaiveBayes {
public:
    NaiveBayes(double smoothing = 1.0);

    // Learn from the training data.
    // X[i] is the feature list of image i, and y[i] is its correct label.
    void train(const vector<FeatureVector>& X, const vector<int>& y, int numClasses);

    // Guess the label of one image.
    int predict(const FeatureVector& x) const;

private:
    double k;            // smoothing amount (Laplace smoothing)
    int numClasses;
    int numFeatures;

    vector<double> logPrior;          // logPrior[c]  = log P(class c)
    vector<vector<double>> logOn;     // logOn[c][i]  = log P(feature i is 1 | class c)
    vector<vector<double>> logOff;    // logOff[c][i] = log P(feature i is 0 | class c)
};
