#pragma once
#include "config.h"

// This file contains Machine Learning models.
// you can use by including " #include "models.h" "
// and creating a object of a required model class 
// call it's data members/member functions
// to perform the required job.

// Linear Regression model.
template <typename T>
class LinearRegression {
    public:
        std::vector<std::vector<T>> points; // data member to store data.
        void loss_function(const std::vector<std::vector<T>>& w, T b); // function to calculate MSE loss.
        std::pair<std::vector<std::vector<T>>, T> gradient_descent(const std::vector<std::vector<T>>& w_now, T b_now, T L);
};

// Logistic Regresion model.
template <typename T>
class LogisticRegression {
    public:
        std::vector<T> p; // probability
        std::vector<T> t; // logits
        std::vector<T> y; // label
        std::vector<T> X; // features
        float cross_entropy(std::vector<T>& loss, std::vector<T>& p, std::vector<T>& y);
        float sigmoid(float x) { return 1 / (1 + std::exp(x)); }
        std::pair<std::vector<std::vector<T>>, T> gradient_descent(const std::vector<std::vector<T>>& beta_0_now, const std::vector<std::vector<T>>& beta_1_now, T L);
};

// K-Nearest neighbor classifier.
template <typename T>
class KNearestNeighbor{
    public:
        std::vector<std::vector<std::vector<T>>> points;

        T predict(const std::vector<T>& A, T k = 3); 
};


#include "../src/logistic_regression.cpp"
#include "../src/linear_regression.cpp"
#include "../src/k_nearest_neighbor_classification.cpp"
