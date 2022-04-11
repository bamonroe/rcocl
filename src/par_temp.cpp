#include <Rcpp.h>
#include <unistd.h>
#include <omp.h>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

using namespace Rcpp;

typedef NumericVector nvec;
typedef NumericMatrix nmat;

// Add points to the node
// I've separated this out from the get_tree function because this is kinda
// problem dependent.
void pt_points(
	Dvec &par0,
	Dvec &par1,
	nvec &jump_sd,
	bconf &cfg,
	rvar &ravg,
	int iter
)
{
	// Pointers to the current and proposed points
	double *v0, *v1;

	ravg.update(par0, jump_sd, iter, cfg);

	//double scale = ravg.m * 4.8 / sqrt(cfg.NPARS);
	double s;
	s = ravg.m;
	s = 2;
	double scale = s * 2.4 / (sqrt(cfg.NPARS) + sqrt(cfg.POINTS));
	//scale = 2.4 / sqrt(cfg.NPARS);
	//scale = 1;

	for (int j = 0; j < cfg.POINTS; j++)
	{
		// Get a pointer to the start of the work-item's range
		v0 = par0.geti(j);
		v1 = par1.geti(j);

		for (int i = 0; i < cfg.NPARS ; i++)
		{
			*v1 = Rf_rnorm(*v0, scale * jump_sd.at(i));
			v0++;
			v1++;
		}

	}
};

void pt_calc(
	Dvec &ll0,
	Dvec &ll1,
	Dvec &prior0,
	Dvec &prior1,
	Dvec &par0,
	Dvec &par1,
	std::vector<double> &beta,
	rvar &run_avg,
	bconf &cfg,
	NumericMatrix &samples,
	tracker &path,
	int iter
)
{
	int dbug = 0;

	// A vector to hold the cumulative some of the choice probabilities
	std::vector<double> aprobs(cfg.POINTS);
	std::vector<double> ratios(cfg.POINTS);

	// Which position do we end up at?
	int jump, j, wi;
	jump = 0;

	// There's only ever 1 jump with barker, we just hope it's a goodie
	double resolve;

	// Get the log-posterior of the current point
	double *l0, *l1, *p0, *p1, *x0, *x1, b;
	double denom, prev, nz;
	nz = 0;

	double post0, post1;
	double ratio;

	NumericVector resolve0 = runif(cfg.POINTS);
	NumericVector resolve1 = runif(cfg.POINTS);

	// The first loop, we advance the chain for the local exploration
	#pragma omp parallel for
	for (int loop = 0; loop < cfg.POINTS; loop++)
	{
		double resolve = resolve0.at(loop);
		double denom = 0;
		// Parameters
		double *x0 = par0.geti(loop);
		double *x1 = par1.geti(loop);

		// Prior
		double *p0 = prior0.geti(loop);
		double *p1 = prior1.geti(loop);

		// Likelihood
		double *l0 = ll0.geti(loop);
		double *l1 = ll1.geti(loop);

		// Tempering parameter
		double b = beta[loop];

		// We only temper the likelihood
		// Also, the likelihood and prior are logged - so we do multiplication,
		// not powers
		double post0 = b * *l0 + *p0;
		double post1 = b * *l1 + *p1;

		//Rcout << "Post0:  " << post0 << std::endl;
		//Rcout << "Post1:  " << post1 << std::endl;

		// The ratio
		double ratio = std::exp(post1 - post0);
		ratio = std::min(ratio, 1.0);

		//Rcout << "Ratio:  " << ratio << std::endl;

		// Very regular MHMC operation here
		if (ratio > resolve)
		{
			*p0 = *p1;
			*l0 = *l1;
				for (int i = 0; i < cfg.NPARS; i++)
				{
					*x0 = *x1;
					x0++;
					x1++;
				}
		}
	}

	// Store the result of the final point column as the sample taken
	// Prior
	p0 = prior0.geti(cfg.POINTS - 1);
	// Likelihood
	l0 = ll0.geti(cfg.POINTS - 1);
	// Parameter
	x0 = par0.geti(cfg.POINTS - 1);

	// Store the posterior - without the tempering
	samples.at(iter, 0) = *p0 + *l0;
	for (int i = 0; i < cfg.NPARS; i++)
	{
		// Store the parameters
		samples.at(iter, i + 1) = *x0;
		x0++;
	}


	// Now we need to do the communication phase.
	// We need to alternate between evens and odds
	#pragma omp parallel for
	for (int i = iter % 2 == 0 ? 0 : 1; i < (cfg.POINTS  - 1); i += 2)
	{
		double resolve = resolve1.at(i);

		// Prior
		double *p0 = prior0.geti(i);
		double *p1 = prior0.geti(i + 1);
		// Likelihood
		double *l0 = ll0.geti(i);
		double *l1 = ll0.geti(i + 1);
		// Parameter
		double *x0 = par0.geti(i);
		double *x1 = par0.geti(i + 1);

		// Tempering parameter
		double b0 = beta[i];
		double b1 = beta[i + 1];

		double a0  = b1 - b0;
		double a1 = (-*l1) - (-*l0);

		double alpha = a0 * a1;
		alpha = std::exp(alpha);
		alpha = std::min(1.0, alpha);

		//alpha = 0.0;

		// Check if we swap
		if (alpha > resolve)
		{

			// Swap the parameters
			for (int j = 0; j < cfg.NPARS; j++)
			{
				double xx0 = *x0;
				double xx1 = *x1;

				*x0 = xx1;
				*x1 = xx0;

				// Increment the pointers
				x0++;
				x1++;
			}

			// Swap the likelihoods
			double like0 = *l0;
			double like1 = *l1;
			*l0 = like1;
			*l1 = like0;


			// Swap the priors
			double pp0 = *p0;
			double pp1 = *p1;
			*p0 = pp1;
			*p1 = pp0;

		}
	}

};
