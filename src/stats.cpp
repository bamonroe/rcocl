// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

Stats::Stats(int ncols)
{
  // Setting default to 100 rows
  this->ncols  = ncols;
  this->index  = 0;
  this->buffer = std::vector<rtype>(ncols);

  // How big is the regression lag
  this->n = 100;
  this->bhat_sign[0] = 0;
  this->bhat_sign[1] = 0;

  this->iter_min  = this->n;
  this->collect_signal = 0;
  this->collect_count = 0;
  this->collect_threshold = 10;

  this->lm_x  = arma::vec(this->n);
  this->lm_y0 = arma::vec(this->n);
  this->lm_y1 = arma::vec(this->n);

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

void Stats::reg()
{

  // Some early returns to avoid computation
  if (this->collect_signal == 1) {
    return;
  }
  int iter = this->data.size();
  // We don't do regression unless we have more than 100 elements
  if (iter < this->n) return;


  int term0 = 1;
  int term1 = 2;

  if (iter == this->n) {
    for (int i = 0; i < this->n; i++) {
      this->lm_y0.at(i) = this->data.at(i).at(term0);
      this->lm_y1.at(i) = this->data.at(i).at(term1);
      this->lm_x.at(i) = i;
    }
  }

  // Fill in the new data, after much pain, I'm confident this is correct
  int i = (iter - 1) % this->n;
  this->lm_y0.at(i) = this->data.at(iter - 1).at(term0);
  this->lm_y1.at(i) = this->data.at(iter - 1).at(term1);
  this->lm_x.at(i) = iter - 1;

  // Averages of some variables
  rtype xbar  = arma::mean(this->lm_x);
  rtype y0bar  = arma::mean(this->lm_y0);
  rtype y1bar  = arma::mean(this->lm_y1);

  arma::vec x2 = arma::pow(this->lm_x, 2.0);
  arma::vec y02 = arma::pow(this->lm_y0, 2.0);
  arma::vec y12 = arma::pow(this->lm_y1, 2.0);

  rtype x2bar = arma::mean(x2);
  rtype y02bar = arma::mean(y02);
  rtype y12bar = arma::mean(y12);

  rtype xy0bar = arma::mean(this->lm_x % this->lm_y0);
  rtype xy1bar = arma::mean(this->lm_x % this->lm_y1);

  // The estimate of the coefficient on x
  arma::mat bhat00 = arma::cor(this->lm_x, this->lm_y0) * arma::stddev(this->lm_y0) / arma::stddev(this->lm_x);
  arma::mat bhat10 = arma::cor(this->lm_x, this->lm_y1) * arma::stddev(this->lm_y1) / arma::stddev(this->lm_x);
  rtype bhat0 = bhat00.at(0, 0);
  rtype bhat1 = bhat10.at(0, 0);

  // The estimate of the intercept
  rtype ahat0 = y0bar - bhat0 * xbar;
  rtype ahat1 = y1bar - bhat1 * xbar;

  // Error term
  arma::vec ehat0    = this->lm_y0 - ahat0 - bhat0 * this->lm_x;
  arma::vec ehat1    = this->lm_y1 - ahat1 - bhat1 * this->lm_x;

  arma::vec ehat20 = arma::pow(ehat0, 2.0);
  rtype ehat02     = arma::accu(ehat20) / ((rtype)n - 2.0);

  ehat20           = arma::pow(ehat1, 2.0);
  rtype ehat12     = arma::accu(ehat20) / ((rtype)n - 2.0);

  arma::vec xmbar0 = this->lm_x - xbar;
  xmbar0           = arma::pow(xmbar0, 2.0);
  rtype xmbar      = arma::accu(xmbar0);
  
  // The standard deviation of the error term
  rtype sb0 = (ehat02 ) / xmbar;
  rtype sb1 = (ehat12 ) / xmbar;

  sb0 = std::sqrt(sb0);
  sb1 = std::sqrt(sb1);

  // The student's t value
  rtype tval0 = std::abs(bhat0) / sb0;
  rtype tval1 = std::abs(bhat1) / sb1;

  // The 2-sided probability of that value
  rtype p0 = 0.5 * Rf_pt(tval0, this->n - 2, 0, 0);
  rtype p1 = 0.5 * Rf_pt(tval1, this->n - 2, 0, 0);

  // What's the sign of this estimate
  int bh_positive[2] = {bhat0 > 0 ? 1 : 0, bhat1 > 0 ? 1 : 0};

  // Is this a sign change from the previous bhat?
  bool sign_change[2] = {
    bh_positive[0] != this->bhat_sign[0],
    bh_positive[1] != this->bhat_sign[1]
  };

  this->bhat_sign[0] = bh_positive[0];
  this->bhat_sign[1] = bh_positive[1];

  Rcout << "\tbhat0: " << bhat0 << " p0: " << p0 << std::endl;
  Rcout << "\tbhat1: " << bhat1 << " p1: " << p1 << std::endl;

  // If the sign changed from the previous 
  bool pbig  = p0 > 0.05 & p1 > 0.05;
  bool signc = sign_change[0] & sign_change[1];
  signc = true;
  bool iterl = iter > this->iter_min;

  if (pbig & signc & iterl) {
    this->collect_signal = 1;
  } 

}
