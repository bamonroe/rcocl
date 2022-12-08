#include <Rcpp.h>
#include <CL/opencl.hpp>
#include <unistd.h>
#include <limits>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

#define __CL_ENABLE_EXCEPTIONS

using namespace Rcpp;


void fmcmc_calc(
	Ovec<cl_float> &ll,
	Ovec<cl_float> &prior,
	Ovec<cl_float> &par,
	std::vector<cl_float> &jump,
	bconf &cfg,
	NumericMatrix &samples,
	int iter,
	OclHandler &ocl,
	rvar &run_avg
){

	cl_float *ll_p, *prior_p, *par_i;

	int rnum = iter * cfg.POINTS;

	std::vector<cl_float> m1(cfg.NPARS);
	std::vector<cl_float> m2(cfg.NPARS);


	// Assign the chosen pars to the full sample
	int n = 0;
	for (int d = 0; d < ocl.ndev ; d++) {
		ll_p    = ll.getv(d);
		prior_p = prior.getv(d);
		par_i   = par.getv(d);


		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			// Counter for the number of total items processed
			// needed for the standard dev calc.
			n++;

			// Then the posterior
			samples.at(rnum + wi, 0) = *ll_p + *prior_p;
			// First the chain
			samples.at(rnum + wi, 1) = wi;

			for (int p = 0; p < cfg.NPARS; p++) {
				// Live mean algorithm
				m1.at(p) = *par_i / cfg.POINTS;
				// Live variance
				m2.at(p) = (*par_i * *par_i) / cfg.POINTS;
				// Finally the parameters
				samples.at(rnum + wi, 2 + p) = *par_i;
				par_i++;
			}
			ll_p++;
			prior_p++;


		}
	}

	// Update jump after the burn_sd
	if (iter > cfg.BURNSD) {
		cl_float var;
		for (int p = 0; p < cfg.NPARS; p++) {
			var = m2.at(p) - (m1.at(p) * m1.at(p));
			jump.at(p) = sqrt(var) * 2.4 / sqrt(cfg.NPARS);
		}
		// Write the jump buffer
		ocl.write_buffer<cl_float*>(jump.data(), 4, cfg.NPARS, false);
		ocl.finish();
	}
}

//' @title Gather samples from _every_ chain
//' @param kernel_code The code for the kernel
//' @param config      A list of configuration items
//' @param init        The initial parameters
//' @param jump        The jump standard deviations
//' @param dat         cl_float precision data
// [[Rcpp::export]]
List full_mcmc
(
	String kernel_code,
	List config,
	NumericVector init,
	NumericVector jump,
	List          dat
)
{
	// Number of iterations
	int draws = config["draws"];
	// Fix a = 0.5 after this many iterations
	const int show_sd = config["show_sd"];
	// The device number
	List dlist = config["dlist"];
	// Now actually begin initializing the OpenCL stuff
	// Get all platforms (drivers)
	OclHandler ocl(dlist, kernel_code);

	// Some pieces need to be carried arround, so let's save them in a struct
	bconf cfg = {
		config["npar"],
		ocl.totalwi,
		config["beta_rounds"],
		config["burn_sd"],
		config["blank_sd"],
		config["jump_mult"],
	};

	// Keep track of running average of the acceptance ratio
	rvar run_avg(cfg);

	// Add the prior column
	ocl.make_buffer<cl_float>(CL_MEM_READ_WRITE, 1, true);
	// Add the likelihood column
	ocl.make_buffer<cl_float>(CL_MEM_READ_WRITE, 1, true);
	// Add column for parameters
	ocl.make_buffer<cl_float>(CL_MEM_READ_WRITE, cfg.NPARS, true);
	// Add column to hold the state for RNG
	ocl.make_buffer<cl_uint>(CL_MEM_READ_WRITE, 1, true);

	// Add column for the standard deviation of the proposal distributions
	// and write it to devices right away
	ocl.make_buffer<cl_float>(CL_MEM_READ_ONLY, cfg.NPARS, false);
	std::vector<cl_float> jvec = as<std::vector<cl_float>>(jump);
	ocl.write_buffer<cl_float*>(jvec.data(), ocl.bi(), cfg.NPARS, false);

	// Write in the data
	List tdat, ddat, idat;

	NumericVector dvec;
	IntegerVector ivec;

	std::string dtypes[2] = {"global", "local"};

	std::vector<std::vector<cl_float>> fvecs;

	for (std::string dtype : dtypes) {

		tdat = dat[dtype];
		ddat = tdat["double"];
		idat = tdat["int"];

		for (int i = 0; i < ddat.length(); i++) {
			// Get the List item into vectors
			dvec = ddat[i];
			std::vector<cl_float> sdvec (dvec.begin(), dvec.end());

			ocl.make_buffer<cl_float>(CL_MEM_READ_ONLY, sdvec.size(), false);
			ocl.write_buffer<cl_float*>(sdvec.data(), ocl.bi(), dvec.length(), false);
			ocl.finish();
		}

		for (int i = 0; i < idat.length(); i++) {
			// Get the List item into vectors
			ivec = idat.at(i);
			ocl.make_buffer<cl_int>(CL_MEM_READ_ONLY, ivec.length(), false);
			ocl.write_buffer<cl_int*>(ivec.begin(), ocl.bi(), ivec.length(), false);
		}
	}

	// Everything up to here needs to have finished
	ocl.finish();

	// Set the array that will hold the prior
	Ovec<cl_float> prior(&ocl, 1);
	// Set the array that will hold the likelihoods
	Ovec<cl_float> ll(&ocl, 1);
	// The arrary for the parameters
	Ovec<cl_float> par(&ocl, cfg.NPARS); // Initial
	// The arrays for the RNG states
	Ovec<cl_uint> rng(&ocl, 1);

	// Initialize the parameter vector
	cl_float *par_init, *like_init, *prior_init;
	cl_uint *rng_init;

	int counter = 0;
	// loop through all devices to initialize per-device
	for (int d = 0; d < ocl.ndev; d++)
	{
		// Parameter
		par_init  = par.getv(d);
		// likelihood
		like_init  = ll.getv(d);
		// prior
		prior_init = prior.getv(d);
		// rng
		rng_init = rng.getv(d);
		// Loop through the work-items per device
		for (int i = 0; i < ocl.work_items[d]; i++){
			// Initialize the parameters
			for (int j = 0; j < cfg.NPARS; j++)
			{
				*par_init = init[j];
				par_init++;
			}
			// Set prior and posterior to lowest possible values
			*like_init  = std::numeric_limits<cl_float>::lowest();
			*prior_init = std::numeric_limits<cl_float>::lowest();
			// Set the initial RNG state to be equal to the work item index
			*rng_init = (counter + 1) * 10 + (int)round(R::runif(0, 10)) ;
			// Increment pointers
			like_init++;
			prior_init++;
			rng_init++;
			counter++;
		}
	}

	// Write the prior buffer
	ocl.write_buffer<Ovec<cl_float>&>(prior, 0, 1, true);
	// Write the likelihood buffer
	ocl.write_buffer<Ovec<cl_float>&>(ll, 1, 1, true);
	// Write the parameter buffer
	ocl.write_buffer<Ovec<cl_float>&>(par, 2, cfg.NPARS, true);
	// Write the RNG states
	ocl.write_buffer<Ovec<cl_uint>&>(rng, 3, 1, true);

	// Set the numeric vector that will hold all the samples
	// Extra cols:
	//   posterior
	//   chain
	int extra_cols = 2;
	NumericMatrix samples(draws * cfg.POINTS, cfg.NPARS + extra_cols);

	Rcout << "@@full_mcmc: Staring iterations" << std::endl;

	int riter = 0;
	// And loop through the iterations
	for (int iter = 0; iter < draws; iter++)
{
		// Run the kernel on all devices
		ocl.run_kernel("mcmc");
		// Read result from GPU to here
		ocl.read_buffer<Ovec<cl_float>&>(prior, 0, 1, true);
		ocl.read_buffer<Ovec<cl_float>&>(ll,    1, 1, true);
		ocl.read_buffer<Ovec<cl_float>&>(par,   2, cfg.NPARS, true);
		// Kernel needs to have finished
		ocl.finish();

		fmcmc_calc(ll, prior, par, jvec, cfg, samples, iter, ocl, run_avg);

		riter = iter * cfg.POINTS;

		Rcout << "@@full_mcmc: iter " << iter;
		Rcout << " \tpost: " << samples.at(riter, 0)
		<< " \tpar["   << show_sd << "]: " << samples.at(riter, show_sd + extra_cols)
		<< " \tsd["    << show_sd << "]: " << jvec.at(show_sd)
		<< std::endl;

	}

	List out = List::create(samples);

	return out;
};

