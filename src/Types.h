// Types.h
// The basic data structures that every other file uses.
#pragma once
#include <string>
#include <vector>
using namespace std;

// One picture, stored as a list of text rows.
// Example: a digit image is 28 rows, each row is a string 28 characters long.
// A space ' ' means background. Any other character ('+' or '#') means ink.
struct Image {
    vector<string> rows;
};

// One whole file of data (training, validation, or test).
// images[i] is a picture and labels[i] is its correct answer.
struct Dataset {
    vector<Image> images;
    vector<int> labels;
    int height = 0;       // number of rows in each image
    int width = 0;        // number of columns in each image
    int numClasses = 0;   // 10 for digits (0-9), 2 for faces (face / not face)
};

// The list of 0s and 1s that describes ONE image.
// This is what the classifiers actually look at.
using FeatureVector = vector<int>;
