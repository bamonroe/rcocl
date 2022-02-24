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
	double scale = 2.4 / sqrt(cfg.NPARS) * ravg.m;
	//double scale = ravg.m;

	for (int j = 1; j < cfg.POINTS; j++)
	{
		// Every point in the barker mcmc jumps from the same position
		vs = base;

		// Get a point to the start of the work-item's range
		vj = par.geti(j);

		for (int i = 0; i < cfg.NPARS ; i++)
		{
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
	// A vector to hold the cumulative some of the choice probabilities
	std::vector<double> aprobs(cfg.POINTS);
	std::vector<double> ratios(cfg.POINTS);

	// Which position do we end up at?
	int jump, j, wi;
	jump = 0;

	// There's only ever 1 jump with barker, we just hope it's a goodie
	double resolve;

	// Get the log-posterior of the current point
	double l0, *li, denom, prev, nz;
	nz = 0;


	int lnum = cfg.POINTS;

	for (int loop = 0; loop < lnum; loop++)
	{

		resolve = Rf_runif(0, 1);
		denom = 0;
		l0 = *ll.geti(jump);

		// Now get the sum of the ratios of the proposed to current
		// We need to grab _all_ the points so we actually need to loop over devices
		// Also, sum the ratios to get the denominator term
		j = 0;
		for (int dev = 0; dev < ll.ndev; dev++)
		{
			wi = ll.wi[dev];
			li = ll.getv(dev);
			for (int i = 0; i < wi; i++)
			{
				ratios.at(j) = std::min(exp(*li - l0), 1.0) / double(cfg.POINTS - 1);
				denom        += ratios.at(j);
				li++;
				j++;
			}
		}

		// Remove the starting position from the denom
		denom -= ratios.at(jump);
		nz += denom / lnum;

		// Set the probability of staying equal to 1 minus the probability of going
		ratios.at(jump) = 1.0 - denom;

		// Calculate the cumulative probabilities for each point
		// The first point is always 1 over the denominator
		prev = 0.0;
		for (int i = 0; i < cfg.POINTS; i++)
		{
			aprobs.at(i) = prev + ratios.at(i);
			prev = aprobs.at(i);

			if (resolve < aprobs.at(i))
			{
				jump = i;
				break;
			}
		}

	}

	// Where did we jump
	path.path = jump;
	path.nz = nz;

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
