// Features.cpp
// Part 2: turning an image into a list of 0s and 1s.
#include "Features.h"
using namespace std;

// ---------- Method 1: raw pixel features ----------
FeatureVector extractPixel(const Image& img) {
    FeatureVector features;
    int height = img.rows.size();
    int width = img.rows[0].size();

    // go through the image row by row, left to right
    for (int r = 0; r < height; r++) {
        for (int c = 0; c < width; c++) {
            if (img.rows[r][c] != ' ') {
                features.push_back(1);   // '+' or '#' means ink
            } else {
                features.push_back(0);   // a space means blank
            }
        }
    }
    return features;
}

// ---------- Method 2: binary local density features ----------
FeatureVector extractDensity(const Image& img, int winH, int winW, int threshold) {
    FeatureVector features;
    int height = img.rows.size();
    int width = img.rows[0].size();

    // (top, left) is the top-left corner of the current window.
    // We jump by the window size each time, so windows do not overlap.
    for (int top = 0; top < height; top += winH) {
        for (int left = 0; left < width; left += winW) {

            // the window's bottom/right edge (don't go past the image)
            int bottom = top + winH;
            if (bottom > height) bottom = height;
            int right = left + winW;
            if (right > width) right = width;

            // count the ink characters inside this window
            int inkCount = 0;
            for (int r = top; r < bottom; r++) {
                for (int c = left; c < right; c++) {
                    if (img.rows[r][c] != ' ') {
                        inkCount++;
                    }
                }
            }

            // the window becomes one feature
            if (inkCount >= threshold) {
                features.push_back(1);
            } else {
                features.push_back(0);
            }
        }
    }
    return features;
}

// ---------- Density settings ----------
// These three numbers are used by extractOne below.
// I picked the values for each dataset by trying many combinations
// and comparing accuracy on the VALIDATION data.
static int densityWinH = 4;
static int densityWinW = 4;
static int densityThreshold = 3;

void chooseDensitySettings(const string& datasetName) {
    if (datasetName == "digits") {
        densityWinH = 2;
        densityWinW = 2;
        densityThreshold = 1;
    } else if (datasetName == "faces") {
        densityWinH = 4;
        densityWinW = 4;
        densityThreshold = 2;
    }
}

// ---------- Helpers ----------
FeatureVector extractOne(const Image& img, bool useDensity) {
    if (useDensity) {
        return extractDensity(img, densityWinH, densityWinW, densityThreshold);
    }
    return extractPixel(img);
}

vector<FeatureVector> extractAll(const Dataset& data, bool useDensity) {
    vector<FeatureVector> all;
    for (int i = 0; i < (int)data.images.size(); i++) {
        all.push_back(extractOne(data.images[i], useDensity));
    }
    return all;
}
