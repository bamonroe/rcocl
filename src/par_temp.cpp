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
	Dvec &beta,
	rvar &run_avg,
	bconf &cfg,
	NumericMatrix &samples,
	int iter,
	mbvec mbv
)
{

	// A vector to hold the cumulative some of the choice probabilities
	std::vector<double> aprobs(cfg.POINTS);
	std::vector<double> ratios(cfg.POINTS);

	// Get the log-posterior of the current point
	double *l0, *p0, *x0;

	NumericVector resolve0 = runif(cfg.POINTS);
	NumericVector resolve1 = runif(cfg.POINTS);

	// The first loop, we advance the chain for the local exploration
	// Hopefully this will go into OpenCL soon.
	#pragma omp parallel for
	for (int mach = 0; mach < cfg.POINTS; mach++)
	{
		double resolve = resolve0.at(mach);

		// Parameters
		double *x0 = par0.geti(mach);
		double *x1 = par1.geti(mach);

		// Prior
		double *p0 = prior0.geti(mach);
		double *p1 = prior1.geti(mach);

		// Likelihood
		double *l0 = ll0.geti(mach);
		double *l1 = ll1.geti(mach);

		// Tempering parameter
		double b = beta.at(mbv.mb.at(mach));

		// We only temper the likelihood
		// Also, the likelihood and prior are logged - so we do multiplication,
		// not powers
		double post0 = b * *l0 + *p0;
		double post1 = b * *l1 + *p1;

		// The ratio
		double ratio = std::exp(post1 - post0);
		ratio = std::min(ratio, 1.0);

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
	int i = mbv.bm.at(cfg.POINTS - 1);
	p0 = prior0.geti(i);
	// Likelihood
	l0 = ll0.geti(i);
	// Parameter
	x0 = par0.geti(i);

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
		// Resolve just needed to be independently done, there's no order
		// dependency here
		double resolve = resolve1.at(i);

		// Tempering parameter 'i'
		double b0 = beta.at(i);
		double b1 = beta.at(i + 1);

		// What machine is running the beta referring to 'i'
		int m0 = mbv.bm.at(i);
		int m1 = mbv.bm.at(i + 1);

		// Prior
		double *p0 = prior0.geti(m0);
		double *p1 = prior0.geti(m1);
		// Likelihood
		double *l0 = ll0.geti(m0);
		double *l1 = ll0.geti(m1);
		// Parameter
		double *x0 = par0.geti(m0);
		double *x1 = par0.geti(m1);

		double a0 = b1 - b0;
		double a1 = (-*l1) - (-*l0);

		double alpha = a0 * a1;
		alpha = std::exp(alpha);
		alpha = std::min(1.0, alpha);

		//Rcout << "Alpha: " << alpha << std::endl;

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
			*mbv.mb.geti(j) = i;
	}

	/*

	Rcout << "Mach to beta" << std::endl;
	for (int i = 0; i < cfg.POINTS; i++)
	{
			Rcout << mbv.mb.at(i) << ", ";
	}
	Rcout << std::endl;


	Rcout << "Beta to Mach" << std::endl;
	for (int i = 0; i < cfg.POINTS; i++)
	{
			Rcout << mbv.bm.at(i) << ", ";
	}
	Rcout << std::endl;

	*/


};
