// Logistic Regression.
#pragma once
#include "models.h"
#include "matrices.h"

// function to calculate cross-entropy
template <typename T>
float Logistic_Regression<T>::cross_entropy(std::vector<T>& loss, std::vector<T>& p, std::vector<T>& y) {
  float total_loss = 0.0f;
  
  for(size_t k = 0 ; k < p.size() ; ++k) {
    loss[k] = -y[k] * std::log(p[k]) - (1 - y[k]) * std::log(1 - p[k]);
    total_loss += loss[k];
  }  
  
  return total_loss;    
}

template <typename T>
std::vector<std::vector<T>> LinearRegression<T>::gradient_descent(const std::vector<std::vector<T>>&  beta_now, T L) { // L - learning rate.
  std::vector<std::vector<T>> beta_slope(beta_now.size(), std::vector<T> (beta_now[0].size()));
  T n = static_cast<T> (beta_now.size());

  for (size_t i = 0 ; i < n ; i++) { // traversing all data points.
      p[i] = sigmoid(y[i]);
      // calculating beta slope by differentiating loss function wrt weight.
      beta_slope[i][0] += static_cast<T>(1 / n) * (p[i] - y[i]);       
      beta_slope[i][1] += static_cast<T>(1 / n) * (p[i] - y[i]) * X[i];
  }
  
  beta_now[i][0] -= L * beta_slope[i][0];
  beta_now[i][1] -= L * beta_slope[i][1];
  
  return beta;
}
