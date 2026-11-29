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

//   template <typename T>
//   std::pair<std::vector<std::vector<T>>, T> LinearRegression<T>::gradient_descent(const std::vector<std::vector<T>>&  beta_now, T L) { // L - learning rate.
//     std::vector<std::vector<T>> beta_slope(beta_now.size(), std::vector<T> (beta_now[0].size()));
//     T n = static_cast<T> (points.size());

//     for (size_t i = 0 ; i < n ; i++) { // traversing all data points.

//         std::vector<std::vector<T>> X; // features.
//         for (size_t k = 0 ; k < points[0].size() - 1 ; k++) {
//             X.push_back({points[i][k]});
//         }

//         T y = points[i].back(); // label.
//         std::vector<std::vector<T>> result = matrix::multiplication(beta_now, X); // storing W * X-transpose.
        
//         for (size_t j = 0 ; j < beta_now.size() ; j++) { // calculating beta slope by differentiating loss function wrt weight.
//             beta_slope[0][j] += 
//         }                                                                              
//     }
    
//     std::vector<std::vector<T>> weight = matrix::subtraction(weight_now, matrix::scalar_multiplication(L, beta_slope));
//     T bias = bias_now - (L * bias_slope);

//     return {weight, bias};
// }
//   return total_loss;    
// }




  
