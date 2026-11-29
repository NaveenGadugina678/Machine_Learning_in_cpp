// Logistic Regression.
#pragma once
#include "models.h"
#include "matrices.h"
#include <cstddef>

// function to calculate cross-entropy
template <typename T>
float LogisticRegression<T>::cross_entropy(std::vector<T>& loss, std::vector<T>& p, std::vector<T>& y) {
  float total_loss = 0.0f;
  
  for(size_t k = 0 ; k < p.size() ; ++k) {
    loss[k] = -y[k] * std::log(p[k]) - (1 - y[k]) * std::log(1 - p[k]);
    total_loss += loss[k];
  }  
  
  return total_loss;    
}

template <typename T>
std::vector<T> LogisticRegression<T>::gradient_descent(std::vector<T>&  beta_now, std::vector<T>& X, std::vector<T>& y, T L) { // L - learning rate.
  std::vector<T> beta_slope(2);
  size_t sz = X.size();

  for (size_t i = 0 ; i < sz ; ++i) { // traversing all data points.
      T z = beta_now[0] + beta_now[1] * X[i];
      T p_i = sigmoid(z);
      // calculating beta slope by differentiating loss function wrt weight.
      beta_slope[0] +=  (p_i - y[i]) / static_cast<T>(sz);       
      beta_slope[1] +=  (p_i - y[i]) * X[i] / static_cast<T>(sz);
  }

  beta_now[0] -= L * beta_slope[0];
  beta_now[1] -= L * beta_slope[1];
  
  return beta_now;
}
