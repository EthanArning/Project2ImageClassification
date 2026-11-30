// Evaluation.cpp
// Part 4: measuring accuracy and training time.
#include "Evaluation.h"
#include <algorithm>    // shuffle
#include <chrono>       // timing
#include <cmath>        // sqrt
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
using namespace std;

// ---------- accuracy ----------
double accuracy(const NaiveBayes& model, const vector<FeatureVector>& X, const vector<int>& y) {
    int correct = 0;
    for (int i = 0; i < (int)X.size(); i++) {
        if (model.predict(X[i]) == y[i]) {
            correct++;
        }
    }
    return (double)correct / X.size();
}

double accuracy(const Perceptron& model, const vector<FeatureVector>& X, const vector<int>& y) {
    int correct = 0;
    for (int i = 0; i < (int)X.size(); i++) {
        if (model.predict(X[i]) == y[i]) {
            correct++;
        }
    }
    return (double)correct / X.size();
}

// ---------- mean and standard deviation of a list of numbers ----------
void meanAndStd(const vector<double>& values, double& mean, double& stdDev) {
    double sum = 0;
    for (int i = 0; i < (int)values.size(); i++) {
        sum += values[i];
    }
    mean = sum / values.size();

    double sumSquares = 0;
    for (int i = 0; i < (int)values.size(); i++) {
        sumSquares += (values[i] - mean) * (values[i] - mean);
    }
    stdDev = sqrt(sumSquares / values.size());
}

// ---------- the main experiment ----------
vector<PercentResult> runExperiment(bool useNaiveBayes,
                                    const vector<FeatureVector>& Xtrain, const vector<int>& ytrain,
                                    const vector<FeatureVector>& Xtest,  const vector<int>& ytest,
                                    int numClasses, int trials) {
    mt19937 rng(42);                    // random numbers for picking subsets
    vector<PercentResult> results;

    for (int percent = 10; percent <= 100; percent += 10) {
        int n = Xtrain.size() * percent / 100;     // how many training images to use
        vector<double> accuracies;
        vector<double> times;

        for (int t = 0; t < trials; t++) {

            // ---- pick n random training images ----
            // shuffle the numbers 0..N-1 and take the first n of them
            vector<int> order(Xtrain.size());
            for (int i = 0; i < (int)order.size(); i++) {
                order[i] = i;
            }
            shuffle(order.begin(), order.end(), rng);

            vector<FeatureVector> Xsub;
            vector<int> ysub;
            for (int i = 0; i < n; i++) {
                Xsub.push_back(Xtrain[order[i]]);
                ysub.push_back(ytrain[order[i]]);
            }

            // ---- train (timing only the training), then test ----
            double acc;
            double ms;
            if (useNaiveBayes) {
                NaiveBayes model(1.0);
                auto start = chrono::steady_clock::now();
                model.train(Xsub, ysub, numClasses);
                auto stop = chrono::steady_clock::now();
                ms = chrono::duration<double, milli>(stop - start).count();
                acc = accuracy(model, Xtest, ytest);
            } else {
                Perceptron model(10, 1, false);
                auto start = chrono::steady_clock::now();
                model.train(Xsub, ysub, numClasses);
                auto stop = chrono::steady_clock::now();
                ms = chrono::duration<double, milli>(stop - start).count();
                acc = accuracy(model, Xtest, ytest);
            }
            accuracies.push_back(acc);
            times.push_back(ms);
        }

        // ---- average over the trials ----
        PercentResult r;
        r.percent = percent;
        meanAndStd(accuracies, r.meanAcc, r.stdAcc);
        meanAndStd(times, r.meanTimeMs, r.stdTimeMs);
        results.push_back(r);
    }
    return results;
}

// ---------- printing and saving ----------
void printResults(const string& title, const vector<PercentResult>& results) {
    cout << "\n=== " << title << " ===\n";
    cout << setw(7) << "Train%" << setw(11) << "MeanAcc%" << setw(10) << "StdAcc%"
         << setw(14) << "MeanTime(ms)" << setw(13) << "StdTime(ms)" << "\n";
    cout << fixed << setprecision(2);
    for (int i = 0; i < (int)results.size(); i++) {
        const PercentResult& r = results[i];
        cout << setw(7) << r.percent << setw(11) << 100 * r.meanAcc << setw(10) << 100 * r.stdAcc
             << setw(14) << r.meanTimeMs << setw(13) << r.stdTimeMs << "\n";
    }
}

// Saves the results in a .csv file that you can open in Excel to make graphs.
void writeCsv(const string& path, const vector<PercentResult>& results) {
    ofstream out(path);
    out << "percent,mean_accuracy,std_accuracy,mean_train_ms,std_train_ms\n";
    for (int i = 0; i < (int)results.size(); i++) {
        const PercentResult& r = results[i];
        out << r.percent << "," << r.meanAcc << "," << r.stdAcc << ","
            << r.meanTimeMs << "," << r.stdTimeMs << "\n";
    }
}
