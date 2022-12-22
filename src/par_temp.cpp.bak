#include <Rcpp.h>
#include <unistd.h>
#include <omp.h>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

using namespace Rcpp;

void pt_calc(
	Ovec<float> &ll,
	Ovec<float> &prior,
	Ovec<float> &par,
	Ovec<float> &beta,
	std::vector<float> &beta_vec,
	std::vector<float> &beta_rrate,
	NumericMatrix &beta_samples,
	NumericMatrix &beta_r_samples,
	bconf &cfg,
	NumericMatrix &samples,
	int iter,
	mbvec &mbv,
	std::vector<cl_float> &jump,
	rvar &run_avg,
	OclHandler &ocl
)
{

	// Store the result of the chain associated with beta == 1 as the sample
	const int i = mbv.bm.at(cfg.POINTS - 1);
	// Prior
	float p0 = prior.at(i);
	// Likelihood
	float l0 = ll.at(i);
	// Parameter
	float *x0 = par.geti(i);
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
	int ival = iter % 2 == 0 ? 0 : 1;

	#pragma omp parallel for
	for (int i = ival; i < (cfg.POINTS  - 1); i += 2)
	{
		// Tempering parameter 'i'
		float b0 = beta_vec.at(i);
		float b1 = beta_vec.at(i + 1);

		// What machine is running the beta referring to 'i'
		int m0 = mbv.bm.at(i);
		int m1 = mbv.bm.at(i + 1);

		// Likelihood
		float l0 = -ll.at(m0);
		float l1 = -ll.at(m1);

		// Just adding these for clarity
		float a0 = b1 - b0;
		float a1 = l1 - l0;

		float alpha = a0 * a1;
		alpha = std::exp(alpha);
		alpha = std::min((float)1.0, alpha);

		// Resolve just needed to be independently done, there's no order
		// dependency here
		float resolve = rvec.at(i);
		// Check if we swap
		if (alpha > resolve)
		{
			// Swap only the beta parameter
			*mbv.bm.geti(i)     = m1;
			*mbv.bm.geti(i + 1) = m0;
		}

		// Running mean of rejection rates
		//beta_rrate.at(i) += (alpha - beta_rrate.at(i)) / iter;
		beta_rrate.at(i + 1) += 1.0 - alpha;

		int v = iter % 2 == 0 ? iter : iter - 1;

		beta_r_samples.at(v, i+1) = 1 - alpha;
		beta_samples.at(v, i)     = beta_vec.at(i);
	}

	// If we're at an even iteration, then every beta_rrate has had a chance to
	// be calculated
	if (iter % cfg.BROUNDS == 0 && iter > 0)
	{

		float frate = 0;
		Rcout << "rrates" << std::endl;
		for (int i = 1; i < cfg.POINTS; i++)
		{
			//Rcout << 2 * beta_rrate.at(i) / cfg.BROUNDS << "  ";
			frate = 2 * beta_rrate.at(i) / cfg.BROUNDS;
			beta_rrate.at(i) += beta_rrate.at(i - 1);
		}
		Rcout << std::endl;
		float blambda = 2 * beta_rrate.at(cfg.POINTS - 1) / cfg.BROUNDS / (cfg.POINTS - 1);

		Rcout << "Final:\t" << frate << std::endl;

		Rcout << "E(lambda):\t" << blambda << std::endl;

		if (beta_rrate.at(cfg.POINTS - 1) != 0 && false)
		{

			float lambda = beta_rrate.at(cfg.POINTS - 1) / (cfg.POINTS - 1);

			float x0, x1, y0, y1, ys, xs;
			x0 = 0.0;
			y0 = 0.0;
			ys = 0;

			int j = 0;
			y1 = beta_rrate.at(1);
			x1 = beta_vec.at(1);

			for (int i = 1; i < (cfg.POINTS - 1); i++)
			{
				ys += lambda;

				//Rcout << "\n\n" << std::endl;
				while (y1 < ys) {
					j++;
					y1 = beta_rrate.at(j);
					x1 = beta_vec.at(j);
					y0 = beta_rrate.at(j-1);
					x0 = beta_vec.at(j-1);
				}

				// This is the interpolated point
				xs = x0 + (x1 - x0) * (ys - y0) / (y1 - y0);
				beta_vec.at(i) = xs;
			}

			beta_vec.at(cfg.POINTS - 1) = 1;

		}

		Rcout << "Final vec" << std::endl;
		for (int i = 0; i < cfg.POINTS; i++)
		{
			if (i > (cfg.POINTS - 10))
			{
				Rcout << beta_vec.at(i) << "\t";
			}
			beta_rrate.at(i) = 0;
		}
		Rcout << std::endl;

	}


	// Re-determine the tracking vectors
	for (int i = 0; i < cfg.POINTS; i++)
	{
			int j = mbv.bm.at(i);
			// Machine j gets beta i
			*mbv.mb.geti(j) = i;
			*beta.geti(j)   = beta_vec.at(i);
	}

	// update jump vector
	//run_avg.update(par, jump, iter, cfg);
	//ocl.write_buffer<cl_float*>(jump.data(), 5, cfg.NPARS, false);

};
