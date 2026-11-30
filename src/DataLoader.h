// DataLoader.h
// Part 1: reading the data files.
#pragma once
#include "Types.h"

// Reads one images file and one labels file and returns a Dataset.
Dataset loadDataset(const string& imagePath, const string& labelPath);

// Loads the training, validation, and test sets for "digits" or "faces".
// Returns false if the name is not "digits" or "faces".
bool loadDatasets(const string& name, Dataset& train, Dataset& val, Dataset& test);
