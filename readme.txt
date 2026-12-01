CS 4346 Project 2: Image Classification
Name: Ethan Arning

Compile (run in the folder that contains src and data):

  g++ -std=c++14 -O2 -o test src/main.cpp src/DataLoader.cpp src/Features.cpp src/NaiveBayes.cpp src/Perceptron.cpp src/Evaluation.cpp src/Demo.cpp

Run the experiments:

  .\test.exe digits
  .\test.exe faces

Run the interactive demo:

  .\test.exe digits demo
  .\test.exe faces demo

(On Mac or Linux use ./test instead of .\test.exe)
