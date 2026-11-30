// NaiveBayes.cpp
// Part 3: the Naive Bayes classifier.
//
// Idea: for a new image, give every class a score and pick the class with the
// highest score. The score adds up how likely each feature is for that class.
// We use logs so we can ADD small probabilities instead of multiplying them
// (multiplying hundreds of tiny numbers would round down to 0).
#include "NaiveBayes.h"
#include <cmath>
using namespace std;

NaiveBayes::NaiveBayes(double smoothing) {
    k = smoothing;
    numClasses = 0;
    numFeatures = 0;
}

void NaiveBayes::train(const vector<FeatureVector>& X, const vector<int>& y, int nClasses) {
    numClasses = nClasses;
    numFeatures = X[0].size();
    int numImages = X.size();

    // ---- Step A: count things ----
    // classCount[c] = how many training images have label c
    // onCount[c][i] = how many of those images have feature i equal to 1
    vector<int> classCount(numClasses, 0);
    vector<vector<int>> onCount(numClasses, vector<int>(numFeatures, 0));

    for (int n = 0; n < numImages; n++) {
        int c = y[n];
        classCount[c]++;
        for (int i = 0; i < numFeatures; i++) {
            onCount[c][i] += X[n][i];    // adds 1 if the feature is on, 0 if off
        }
    }

    // ---- Step B: turn the counts into log probabilities ----
    logPrior.assign(numClasses, 0.0);
    logOn.assign(numClasses, vector<double>(numFeatures, 0.0));
    logOff.assign(numClasses, vector<double>(numFeatures, 0.0));

    for (int c = 0; c < numClasses; c++) {
        // how common is this class overall (smoothed so it is never 0)
        logPrior[c] = log((classCount[c] + k) / (numImages + k * numClasses));

        for (int i = 0; i < numFeatures; i++) {
            // chance that feature i is on, given class c.
            // Smoothing adds k pretend examples so we never get exactly 0 or 1.
            double pOn = (onCount[c][i] + k) / (classCount[c] + 2.0 * k);
            logOn[c][i] = log(pOn);
            logOff[c][i] = log(1.0 - pOn);
        }
    }
}

int NaiveBayes::predict(const FeatureVector& x) const {
    int bestClass = 0;
    double bestScore = -1e300;    // a very small number, so any real score beats it

    for (int c = 0; c < numClasses; c++) {
        // start with how common the class is, then add one number per feature
        double score = logPrior[c];
        for (int i = 0; i < numFeatures; i++) {
            if (x[i] == 1) {
                score += logOn[c][i];
            } else {
                score += logOff[c][i];
            }
        }

        if (score > bestScore) {
            bestScore = score;
            bestClass = c;
        }
    }
    return bestClass;
}
