#include <Rcpp.h>
#include <unistd.h>
#include <omp.h>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

using namespace Rcpp;

void pt_calc(
	Ovec<double> &ll,
	Ovec<double> &prior,
	Ovec<double> &par,
	Ovec<double> &beta,
	std::vector<double> &beta_vec,
	bconf &cfg,
	NumericMatrix &samples,
	int iter,
	mbvec &mbv
)
{

	// Store the result of the chain associated with beta == 1 as the sample
	const int i = mbv.bm.at(cfg.POINTS - 1);
	// Prior
	double p0 = prior.at(i);
	// Likelihood
	double l0 = ll.at(i);
	// Parameter
	double *x0 = par.geti(i);
	// Store the posterior - without the tempering
	samples.at(iter, 0) = p0 + l0;
	for (int i = 0; i < cfg.NPARS; i++)
	{
		// Store the parameters
		samples.at(iter, i + 1) = *x0;
		x0++;
	}

	// Pre-generate the uniform numbers for resolving the communication phase
	NumericVector rvec = runif(cfg.POINTS);
	// Now we need to do the communication phase.
	// We need to alternate between evens and odds
	#pragma omp parallel for
	for (int i = iter % 2 == 0 ? 0 : 1; i < (cfg.POINTS  - 1); i += 2)
	{
		// Tempering parameter 'i'
		double b0 = beta_vec.at(i);
		double b1 = beta_vec.at(i + 1);

		// What machine is running the beta referring to 'i'
		int m0 = mbv.bm.at(i);
		int m1 = mbv.bm.at(i + 1);

		// Likelihood
		double l0 = -ll.at(m0);
		double l1 = -ll.at(m1);

		// Just adding these for clarity
		double a0 = b1 - b0;
		double a1 = l1 - l0;

		double alpha = a0 * a1;
		alpha = std::exp(alpha);
		alpha = std::min(1.0, alpha);

		// Resolve just needed to be independently done, there's no order
		// dependency here
		double resolve = rvec.at(i);
		// Check if we swap
		if (alpha > resolve)
		{
			// Swap only the beta parameter
			*mbv.bm.geti(i)     = m1;
			*mbv.bm.geti(i + 1) = m0;
		}
	}

	// Re-determine the tracking vectors
	for (int i = 0; i < cfg.POINTS; i++)
	{
			int j = mbv.bm.at(i);
			// Machine j gets beta i
			*mbv.mb.geti(j) = i;
			*beta.geti(j)   = beta_vec.at(i);
	}
};
