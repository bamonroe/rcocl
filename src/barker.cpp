#include <Rcpp.h>
#include <unistd.h>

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
void barker_points(
	Dvec &par,
	nvec &jump_sd,
	bconf &cfg,
	rvar &ravg,
	int iter
)
{
	// Pointer to the current node for ease
	double *base = par.geti(0);
	double *vs, *vj;

	ravg.update(par, jump_sd, iter, cfg);

	//double scale = ravg.m * 4.8 / sqrt(cfg.NPARS);
	double scale = 1 * ravg.m;

	for (int j = 1; j < cfg.POINTS; j++)
	{
		// Every point in the barker mcmc jumps from the same position
		vs = base;

		// Get a point to the start of the work-item's range
		vj = par.geti(j);

		for (int i = 0; i < cfg.NPARS ; i++)
		{
			//*vj = Rf_runif(*vs - scale * jump_sd.at(i), *vs + scale * jump_sd.at(i));
			*vj = Rf_rnorm(*vs, scale * jump_sd.at(i));

			vj++;
			vs++;
		}

	}
};

void calc_barker(
	Dvec &ll,
	Dvec &par,
	rvar &run_avg,
	bconf &cfg,
	NumericMatrix &samples,
	tracker &path,
	int iter
)
{
	// Which position do we end up at?
	int jump = -1;

	// A vector to hold the cumulative some of the choice probabilities
	std::vector<double> aprobs(cfg.POINTS);
	std::vector<double> ratios(cfg.POINTS);

	// There's only ever 1 jump with barker, we just hope it's a goodie
	double resolve = Rf_runif(0, 1);

	// Get the log-posterior of the current point
	double l0 = *ll.geti(0);

	// Now get the sum of the ratios of the proposed to current
	// We need to grab _all_ the points so we actually need to loop over devices
	// Also, sum the ratios to get the denominator term
	int dev = 0;
	double *li;
	int j = 0;
	double denom = 0;
	for (int dev = 0; dev < ll.ndev; dev++)
	{
		int wi = ll.wi[dev];
		li = ll.getv(dev);
		for (int i = 0; i < wi; i++)
		{
			ratios.at(j) = exp(*li - l0);
			denom        += ratios.at(j);
			li++;
			j++;
		}
	}

	// Calculate the cumulative probabilities for each point
	// The first point is always 1 over the denominator
	double prev = 0;
	for (int i = 0; i < cfg.POINTS; i++)
	{
		aprobs.at(i) = prev + ratios.at(i) / denom;
		prev = aprobs.at(i);

		if (resolve < aprobs.at(i) && jump == -1)
		{
			jump = i;
			break;
		}
	}

	// Where did we jump
	path.path = jump;
	path.nz = 1 - aprobs.at(0);

	run_avg.unz(path.nz);

	// Update the samples, and par for the jumped to position
	samples.at(iter, 0) = *ll.geti(jump);

	double *p0 = par.geti(0);
	double *pj = par.geti(jump);

	for (int i = 0; i < cfg.NPARS; i++)
	{
		*p0 = *pj;
		samples.at(iter, i + 1) = *pj;

		p0++;
		pj++;
	}

};
