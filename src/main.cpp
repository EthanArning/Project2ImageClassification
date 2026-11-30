// main.cpp
// Runs everything. How to use it:
//   test.exe digits         run the experiments on the digit data
//   test.exe faces          run the experiments on the face data
//   test.exe digits demo    interactive demo on digits
//   test.exe faces demo     interactive demo on faces
#include <iostream>
#include <string>
#include "DataLoader.h"
#include "Features.h"
#include "NaiveBayes.h"
#include "Perceptron.h"
#include "Evaluation.h"
#include "Demo.h"
using namespace std;

int main(int argc, char* argv[]) {
    // ---- read what was typed after the program name ----
    string dataName = "digits";    // default
    bool demo = false;
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "demo") {
            demo = true;
        } else {
            dataName = arg;
        }
    }

    // ---- Part 1: load the data ----
    Dataset train, val, test;
    if (!loadDatasets(dataName, train, val, test)) {
        cout << "Unknown dataset '" << dataName << "'. Use digits or faces.\n";
        return 1;
    }
    int numClasses = train.numClasses;
    cout << "Dataset: " << dataName << " (" << train.images.size() << " train, "
         << val.images.size() << " validation, " << test.images.size() << " test, "
         << train.height << "x" << train.width << " images)\n";

    // choose the density window size and threshold for this dataset
    chooseDensitySettings(dataName);

    // ---- demo mode ----
    if (demo) {
        runDemo(train, test);
        return 0;
    }

    // ---- experiments: do everything once with pixel features, once with density ----
    int trials = 5;
    for (int useDensity = 0; useDensity <= 1; useDensity++) {
        string featureName = "pixel";
        if (useDensity == 1) {
            featureName = "density";
        }

        // Part 2: extract features
        vector<FeatureVector> Xtrain = extractAll(train, useDensity);
        vector<FeatureVector> Xval   = extractAll(val,   useDensity);
        vector<FeatureVector> Xtest  = extractAll(test,  useDensity);

        // Check that the code works using the VALIDATION data.
        // (These numbers are not the final results in the report.)
        NaiveBayes nb(1.0);
        Perceptron perceptron(10, 1, false);
        nb.train(Xtrain, train.labels, numClasses);
        perceptron.train(Xtrain, train.labels, numClasses);
        cout << "[" << featureName << "] validation sanity check: NB "
             << 100 * accuracy(nb, Xval, val.labels) << "%, Perceptron "
             << 100 * accuracy(perceptron, Xval, val.labels) << "%\n";

        // Parts 3 and 4: the real experiments, using the TEST data
        vector<PercentResult> nbResults = runExperiment(true, Xtrain, train.labels,
                                                        Xtest, test.labels, numClasses, trials);
        printResults(dataName + ": Naive Bayes / " + featureName, nbResults);
        writeCsv(dataName + "_nb_" + featureName + ".csv", nbResults);

        vector<PercentResult> pResults = runExperiment(false, Xtrain, train.labels,
                                                       Xtest, test.labels, numClasses, trials);
        printResults(dataName + ": Perceptron / " + featureName, pResults);
        writeCsv(dataName + "_perceptron_" + featureName + ".csv", pResults);
    }
    return 0;
}
