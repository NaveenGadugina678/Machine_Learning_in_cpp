#include "config.h"
#include "models.h"
#include "matrices.h"

int main(void) {
  LogisticRegression<float> lr;

  int n;
  std::cout << "Enter the size : ";
  std::cin >> n;

  std::vector<float> features(n);
  std::cout << "Enter features : "; 
  for (size_t i = 0 ; i < n ; ++i) {
    std::cin >> features[i];  
  }

  std::vector<float> label(n);
  std::cout << "Enter labels : ";
  for (size_t i = 0 ;  i < n ; ++i) {
    std::cin >> label[i];
  }

  int epochs = 5000;
  float alpha = 1e-5;
  std::cout << "Enter epochs and learning rate : ";
  std::cin >> epochs >> alpha;

  std::vector<float> beta(2);

  for (size_t i = 0 ; i < epochs ; ++i) {
    beta = lr.gradient_descent(beta, features, label, alpha);
  }

  char yes_or_no;
  std::cout << "Do you want to test [y/n]? : ";
  std::cin >> yes_or_no;

  while (yes_or_no == 'y') {
      float X_test;
      std::cout << "X : ";
      std::cin >> X_test;

      float t_test, p_test;
      t_test = beta[0] + beta[1] * X_test;
      p_test = lr.sigmoid(t_test) >= 0.5 ? 1 : 0;
      std::cout << p_test << "\n";

      std::cout << "Do you want to test [y/n]? : ";
      std::cin >> yes_or_no;
  }

  return 0;
}
