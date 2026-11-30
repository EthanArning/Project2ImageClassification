// Demo.cpp
// The interactive demo: pick a test image and see what the classifier predicts.
#include "Demo.h"
#include <iostream>
#include "Features.h"
#include "NaiveBayes.h"
#include "Perceptron.h"
using namespace std;

void runDemo(const Dataset& train, const Dataset& test) {
    // ---- 1. choose the algorithm and the features ----
    int algorithm = 0;
    int featureChoice = 0;
    cout << "Algorithm  (1 = Naive Bayes, 2 = Perceptron): ";
    cin >> algorithm;
    cout << "Features   (1 = pixel, 2 = density): ";
    cin >> featureChoice;
    bool useDensity = (featureChoice == 2);

    // ---- 2. extract the features of every training image, then train ----
    vector<FeatureVector> Xtrain = extractAll(train, useDensity);

    NaiveBayes nb(1.0);
    Perceptron perceptron(10, 1, false);

    cout << "Training...\n";
    if (algorithm == 1) {
        nb.train(Xtrain, train.labels, train.numClasses);
    } else {
        perceptron.train(Xtrain, train.labels, train.numClasses);
    }
    cout << "Done.\n";

    // ---- 3. look at test images one at a time ----
    while (true) {
        cout << "\nTest image number (0 to " << test.images.size() - 1 << ", -1 to quit): ";
        int index;
        cin >> index;
        if (cin.fail() || index < 0) {
            break;
        }
        if (index >= (int)test.images.size()) {
            cout << "That number is too big.\n";
            continue;
        }

        // show the image
        const Image& img = test.images[index];
        for (int r = 0; r < (int)img.rows.size(); r++) {
            cout << img.rows[r] << "\n";
        }

        // extract its features, then predict its label
        FeatureVector features = extractOne(img, useDensity);
        int predicted;
        if (algorithm == 1) {
            predicted = nb.predict(features);
        } else {
            predicted = perceptron.predict(features);
        }

        cout << "Number of features: " << features.size() << "\n";
        cout << "Predicted label: " << predicted << "\n";
        cout << "True label:      " << test.labels[index] << "\n";
        if (predicted == test.labels[index]) {
            cout << "CORRECT\n";
        } else {
            cout << "WRONG\n";
        }
    }
}
