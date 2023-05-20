// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

Stats::Stats(int ncols)
{

  this->n = 10;

  // Setting default to 100 rows
  this->nrows  = 0;
  this->ncols  = ncols;
  this->index  = 0;
  this->buffer = std::vector<rtype>(ncols);

  this->lm_x         = arma::vec(this->n);
  this->lm_y = arma::vec(this->n);

  std::vector<std::vector<rtype>> j;
  this->data = j;
}

void Stats::add(rtype val)
{
  // Assign the value to the relevent position in the index
  this->buffer.at(this->index) = val;
  // Increment the buffer index
  this->index++;

  // If we've reached the last column, reset the index, and push the row
  if (this->index >= this->ncols) {
    // Index reset
    this->index = 0;
    // Push the buffer
    this->data.push_back(this->buffer);
  }
}

rtype Stats::get(int col)
{
  return this->data.back().at(col);
}

NumericMatrix Stats::to_mat()
{
  NumericMatrix out(this->data.size(), this->ncols);
  for (int row = 0; row < this->data.size(); row++) {
    for (int col = 0; col < this->ncols; col++) {
      out.at(row, col) = this->data.at(row).at(col);
    }
  }
  return out;
}

int Stats::reg()
{

  int iter = this->data.size();
  int term = 2;

  // We don't do regression unless we have more than 100 elements
  if (iter < this->n) {
    return 0;
  } else if (iter == this->n) {
    for (int i = 0; i < this->n; i++) {
      this->lm_y.at(i) = this->data.at(i).at(term);
      this->lm_x.at(i) = i;
    }
  }

  // Fill in the new data, after much pain, I'm confident this is correct
  int i = (iter - 1) % this->n;
  this->lm_y.at(i) = this->data.at(iter - 1).at(term);
  this->lm_x.at(i) = iter - 1;

  Rcout << "iter  "  << iter << std::endl;
  Rcout << "index " << i << std::endl;
  Rcout << lm_x << std::endl;
  Rcout << lm_y << std::endl;

  // Averages of some variables
  rtype xbar  = arma::mean(this->lm_x);
  rtype ybar  = arma::mean(this->lm_x);

  arma::vec x2 = arma::pow(this->lm_x, 2.0);
  arma::vec y2 = arma::pow(this->lm_y, 2.0);

  rtype x2bar = arma::mean(x2);
  rtype y2bar = arma::mean(y2);

  rtype xybar = arma::mean(this->lm_x % this->lm_y);

  // The estimate of the coefficient on x
  // I'm confident this is correct too
  arma::mat bhat0 = arma::cor(this->lm_x, this->lm_y) * arma::stddev(this->lm_y) / arma::stddev(this->lm_x);
  rtype bhat = bhat0.at(0, 0);

  // The estimate of the intercept
  rtype ahat = ybar - bhat * xbar;

  // Error matrix
  arma::vec ehat    = this->lm_y - ahat - bhat * this->lm_x;
  arma::vec ehat20 = arma::pow(ehat, 2.0);
  rtype ehat2      = arma::accu(ehat20) / ((rtype)n - 2.0);

  arma::vec xmbar0 = this->lm_x - xbar;
  xmbar0           = arma::pow(xmbar0, 2.0);
  rtype xmbar      = arma::accu(xmbar0);
  
  rtype sb0 = (ehat2 ) / xmbar;

  sb0 = std::sqrt(sb0);

  Rcout << "xmbar " << xmbar << std::endl;
  Rcout << "sb0   " << sb0 << std::endl;

  rtype tval = std::abs(bhat) / sb0;


  Rcout << "bhat: " << bhat << std::endl;
  Rcout << "tval: " << tval << std::endl;


  return 0;
}
