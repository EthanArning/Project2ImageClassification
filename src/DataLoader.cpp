// DataLoader.cpp
// Part 1: reading the data files.
#include "DataLoader.h"
#include <fstream>
#include <stdexcept>
using namespace std;

Dataset loadDataset(const string& imagePath, const string& labelPath) {
    Dataset data;

    // Step 1: read the labels. The labels file has one number per image.
    ifstream labelFile(labelPath);
    if (!labelFile) {
        throw runtime_error("Cannot open " + labelPath);
    }
    int label;
    while (labelFile >> label) {
        data.labels.push_back(label);
    }

    // Step 2: read every line of the images file.
    // We use getline (not >>) because blank lines are real image rows.
    ifstream imageFile(imagePath);
    if (!imageFile) {
        throw runtime_error("Cannot open " + imagePath);
    }
    vector<string> lines;
    string line;
    while (getline(imageFile, line)) {
        // Windows files end lines with "\r\n", so remove the extra '\r'
        if (line.size() > 0 && line[line.size() - 1] == '\r') {
            line.erase(line.size() - 1);
        }
        lines.push_back(line);
    }

    // Step 3: figure out how big each image is.
    // Every image has the same number of rows, so:
    //   rows per image = total lines / number of images
    int numImages = data.labels.size();
    data.height = lines.size() / numImages;

    // The width is the length of the longest line.
    data.width = 0;
    for (int i = 0; i < (int)lines.size(); i++) {
        if ((int)lines[i].size() > data.width) {
            data.width = lines[i].size();
        }
    }

    // Step 4: cut the lines into separate images.
    // Image number i uses lines i*height up to (i+1)*height - 1.
    for (int i = 0; i < numImages; i++) {
        Image img;
        for (int r = 0; r < data.height; r++) {
            string row = lines[i * data.height + r];
            // some editors cut off trailing spaces, so put them back
            while ((int)row.size() < data.width) {
                row = row + " ";
            }
            img.rows.push_back(row);
        }
        data.images.push_back(img);
    }

    // The number of classes is the biggest label plus 1 (labels start at 0).
    int biggest = 0;
    for (int i = 0; i < (int)data.labels.size(); i++) {
        if (data.labels[i] > biggest) {
            biggest = data.labels[i];
        }
    }
    data.numClasses = biggest + 1;

    return data;
}

// This is the only place that knows where the data files are.
bool loadDatasets(const string& name, Dataset& train, Dataset& val, Dataset& test) {
    if (name == "digits") {
        train = loadDataset("data/digitdata/trainingimages",   "data/digitdata/traininglabels");
        val   = loadDataset("data/digitdata/validationimages", "data/digitdata/validationlabels");
        test  = loadDataset("data/digitdata/testimages",       "data/digitdata/testlabels");
        return true;
    }
    if (name == "faces") {
        train = loadDataset("data/facedata/facedatatrain",      "data/facedata/facedatatrainlabels");
        val   = loadDataset("data/facedata/facedatavalidation", "data/facedata/facedatavalidationlabels");
        test  = loadDataset("data/facedata/facedatatest",       "data/facedata/facedatatestlabels");
        return true;
    }
    return false;
}
