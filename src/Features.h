// Features.h
// Part 2: turning an image into a list of 0s and 1s.
#pragma once
#include "Types.h"

// Method 1 (raw pixels): one feature for every character in the image.
// 1 means there is ink there, 0 means it is blank.
FeatureVector extractPixel(const Image& img);

// Method 2 (local density): cut the image into small windows.
// A window's feature is 1 if it has at least `threshold` ink characters.
FeatureVector extractDensity(const Image& img, int winH, int winW, int threshold);

// Pick the density window size and threshold that work best for "digits" or "faces".
// Call this once, right after loading the data.
void chooseDensitySettings(const string& datasetName);

// Get the features of ONE image with whichever method we want.
// useDensity = false -> pixel features,  useDensity = true -> density features
FeatureVector extractOne(const Image& img, bool useDensity);

// Get the features of EVERY image in a dataset.
vector<FeatureVector> extractAll(const Dataset& data, bool useDensity);
