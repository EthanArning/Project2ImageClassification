// Evaluation.h
// Part 4: measuring accuracy and training time.
#pragma once
#include <string>
#include "NaiveBayes.h"
#include "Perceptron.h"

// The results for one training size (for example, 30% of the training data).
struct PercentResult {
    int percent;
    double meanAcc, stdAcc;           // accuracy over the trials (between 0 and 1)
    double meanTimeMs, stdTimeMs;     // training time in milliseconds
};

// What fraction of the images does the model label correctly?
// (There is one version for each classifier. They do the same thing.)
double accuracy(const NaiveBayes& model, const vector<FeatureVector>& X, const vector<int>& y);
double accuracy(const Perceptron& model, const vector<FeatureVector>& X, const vector<int>& y);

// For 10%, 20%, ..., 100% of the training data, repeat `trials` times:
//    pick random training images -> train (and time it) -> test on the test data.
// useNaiveBayes = true tests Naive Bayes, false tests the Perceptron.
vector<PercentResult> runExperiment(bool useNaiveBayes,
                                    const vector<FeatureVector>& Xtrain, const vector<int>& ytrain,
                                    const vector<FeatureVector>& Xtest,  const vector<int>& ytest,
                                    int numClasses, int trials);

void printResults(const string& title, const vector<PercentResult>& results);
void writeCsv(const string& path, const vector<PercentResult>& results);
