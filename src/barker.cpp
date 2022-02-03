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
	const bconf &cfg,
	rvar &ravg,
	int iter
)
{
	// Pointer to the current node for ease
	double *base = par.geti(0);
	double *vs, *vj;

	ravg.update(par, jump_sd, iter);

	for (int j = 1; j < cfg.POINTS; j++)
	{
		// Every point in the barker mcmc jumps from the same position
		vs = base;

		// Get a point to the start of the work-item's range
		vj = par.geti(j);

		for (int i = 0; i < cfg.NPARS ; i++)
		{
			*vj = Rf_rnorm(*vs, jump_sd.at(i));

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

	// now get the sum of the ratios of the proposed to current
	double *li = ll.geti(0);
	for (int i = 0; i < cfg.POINTS; i++)
	{
		ratios.at(i) = exp(*li - l0);
		li++;
	}

	// Sort the vector - for precision
	//std::sort(ratios.begin(), ratios.end());

	// Sum the ratios to get the denominato term
	double denom = 0;
	for (int i = 0; i < cfg.POINTS; i++)
	{
		denom += ratios.at(i);
	}

	// Calculate the cumulative probabilities for each point
	li = ll.geti(0);
	li++;

	// The first point is always 1 over the denominator
	double prev = 0;
	for (int i = 0; i < cfg.POINTS; i++)
	{
		aprobs.at(i) = prev + ratios.at(i) / denom;
		prev = aprobs.at(i);

		if (resolve < aprobs.at(i) && jump == -1)
		{
			jump = i;
		}
		li++;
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


	/*
	li = ll.geti(0);

	Rcout << std::endl;
	Rcout << "l0" << std::endl;
	Rcout << l0 << std::endl;
	Rcout << "Denom" << std::endl;
	Rcout << denom << std::endl;
	Rcout << "Resolve" << std::endl;
	Rcout << resolve << std::endl;
	Rcout << "Jump number" << std::endl;
	Rcout << jump << std::endl;
	Rcout << std::endl;
	Rcout << "Proposal ll" << std::endl;
	for (int i = 0; i < cfg.POINTS; i++)
	{
		Rcout << *li << std::endl;
		li++;
	}
	Rcout << std::endl;
	Rcout << "ratios" << std::endl;
	for (int i = 0; i < cfg.POINTS; i++)
	{
		Rcout << ratios.at(i) << std::endl;
		li++;
	}
	Rcout << std::endl;
	Rcout << "Proposal probs" << std::endl;
	for (int i = 0; i < (jump + 1); i++)
	{
		Rcout << aprobs.at(i) << std::endl;
	}
	Rcout << std::endl;
	Rcout << "pars at iteration " << iter << std::endl;
	for (int i = cfg.NPARS - 8; i < cfg.NPARS; i++)
	{
		Rcout << samples.at(iter, i + 1) << std::endl;
	}
	Rcout << std::endl;

	int jj = jump == 0 ? 1 : jump - 1;
	jj = 0;

	pj = par.geti(jj);
	if (iter > 0)
	{
		Rcout << "Iteration " << iter - 1 << std::endl;
		for (int i = cfg.NPARS - 8; i < cfg.NPARS; i++)
		{
			Rcout << samples.at(iter - 1, i + 1) << std::endl;
		}
		Rcout << std::endl;
		Rcout << "Proposal " << jj << std::endl;
		for (int i = cfg.NPARS - 8; i < cfg.NPARS; i++)
		{
			Rcout << *pj << std::endl;
			pj++;
		}
		Rcout << std::endl;
	}

	*/


};
