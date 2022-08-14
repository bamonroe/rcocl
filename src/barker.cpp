#include <Rcpp.h>
#include <CL/opencl.hpp>
#include <unistd.h>
#include <limits>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

#define __CL_ENABLE_EXCEPTIONS


void barker_calc(
	Ovec<double> &ll,
	Ovec<double> &prior,
	Ovec<double> &par,
	bconf &cfg,
	NumericMatrix &samples,
	int iter,
	OclHandler &ocl
){

	int dbug = 0;


	double *ll_p, *prior_p;
	// Sum the denominator
	double denom   = 0.0;
	double val;
	double max_val = ll.at(0) + prior.at(0);

	// We actually want to find the maximum value first
	for (int d = 0; d < ocl.ndev ; d++) {
		ll_p    = ll.getv(d);
		prior_p = prior.getv(d);
		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			val =  *ll_p + *prior_p;
			if (val > max_val) {
				max_val = val;
			}
			ll_p++;
			prior_p++;
		}
	}

	// Vector to hold the probabilities
	std::vector<double> prob = std::vector<double>(cfg.POINTS);

	// Then we can calculate the denominator
	int i = 0;
	for (int d = 0; d < ocl.ndev ; d++) {
		ll_p    = ll.getv(d);
		prior_p = prior.getv(d);
		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			val =  exp(*ll_p + *prior_p - max_val);
			prob.at(i) = val;
			denom += val;
			i++;
			ll_p++;
			prior_p++;
		}
	}

	// Finally calculate the cumulative probabilities
	double res = Rf_runif(0, 1);
	prob.at(0) = prob.at(0) / denom;

	// Chosen has the chosen point. 
	int chosen;
	if (res < prob.at(0)) {
		chosen = 0;
	} else {
		for (int i = 1; i < cfg.POINTS; i++) {
			prob.at(i) =  prob.at(i) / denom;
			prob.at(i) += prob.at(i - 1);
			if ((res > prob.at(i - 1)) && (res < prob.at(i))) {
				chosen = i;
				break;
			}
		}
	}

	// Collect the sample
	double *pi = par.geti(chosen);
	samples.at(iter, 0) = ll.at(chosen) + prior.at(chosen);
	for (int i = 0; i < cfg.NPARS; i++) {
		samples.at(iter, i + 1) = *pi;
		pi++;
	}

	// Assign the chosen pars to the full sample
	double *par_i;
	for (int d = 0; d < ocl.ndev ; d++) {
		par_i   = par.getv(d);
		ll_p    = ll.getv(d);
		prior_p = prior.getv(d);
		dbug = 0;
		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			pi       = par.geti(chosen);
			*ll_p    = ll.at(chosen);
			*prior_p = prior.at(chosen);
			for (int p = 0; p < cfg.NPARS; p++) {
				*par_i = *pi;
				par_i++;
				pi++;
			}
		}
	}

}


//' @title Parallel Barker's Method
//' @param kernel_code The code for the kernel
//' @param config      A list of configuration items
//' @param init        The initial parameters
//' @param jump        The jump standard deviations
//' @param ddat        Double precision data
//' @param idat        Integer data
// [[Rcpp::export]]
NumericMatrix par_barker
(
	String kernel_code,
	List config,
	NumericVector init,
	NumericVector jump,
	NumericMatrix ddat,
	IntegerMatrix idat
)
{
	// Number of rows in the data
	int nrows = config["nrows"];
	// Number of parameters
	int npar = config["npar"];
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
		npar,
		ocl.totalwi,
	};

	// Keep track of running average of the acceptance ratio
	rvar run_avg(cfg);

	// Add the prior column
	ocl.make_buffer<cl_double>(CL_MEM_WRITE_ONLY, 1, true);
	// Add the likelihood column
	ocl.make_buffer<cl_double>(CL_MEM_WRITE_ONLY, 1, true);
	// Add column for parameters
	ocl.make_buffer<cl_double>(CL_MEM_READ_WRITE, cfg.NPARS, true);
	// Add the beta parameters for tempering
	ocl.make_buffer<cl_double>(CL_MEM_READ_ONLY, 1, true);
	// Add column to hold the state for RNG
	ocl.make_buffer<cl_uint>(CL_MEM_READ_WRITE, 1, true);

	// Add column for the standard deviation of the proposal distributions
	// and write it to devices right away
	ocl.make_buffer<cl_double>(CL_MEM_READ_ONLY, cfg.NPARS, false);
	ocl.write_buffer<cl_double*>(jump.begin(), ocl.bi(), cfg.NPARS, false);

	// Add the double vectors, and write them
	for (int i = 0; i < ddat.ncol(); i++)
	{
		ocl.make_buffer<cl_double>(CL_MEM_READ_ONLY, nrows, false);
		ocl.write_buffer<cl_double*>(ddat.column(i).begin(), ocl.bi(), nrows, false);
	}

	// Add the int vectors
	for (int i = 0; i < idat.ncol(); i++)
	{
		ocl.make_buffer<cl_int>(CL_MEM_READ_ONLY, nrows, false);
		ocl.write_buffer<cl_int*>(idat.column(i).begin(), ocl.bi(), nrows, false);
	}

	// Everything up to here needs to have finished
	ocl.finish();

	// Set the array that will hold the prior
	Ovec<cl_double> prior(&ocl, 1);
	// Set the array that will hold the likelihoods
	Ovec<cl_double> ll(&ocl, 1);
	// The arrary for the parameters
	Ovec<cl_double> par(&ocl, cfg.NPARS); // Initial
	// The arrays for the RNG states
	Ovec<cl_uint> rng(&ocl, 1);

	// Initialize the parameter vector
	cl_double *par_init, *like_init, *prior_init;
	cl_uint *rng_init;

	int counter = 0;
	double denom = (double)(cfg.POINTS - 1);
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
			*like_init  = sqrt(std::numeric_limits<double>::lowest());
			*prior_init = sqrt(std::numeric_limits<double>::lowest());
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
	ocl.write_buffer<Ovec<cl_double>&>(prior, 0, 1, true);
	// Write the likelihood buffer
	ocl.write_buffer<Ovec<cl_double>&>(ll, 1, 1, true);
	// Write the parameter buffer
	ocl.write_buffer<Ovec<cl_double>&>(par, 2, cfg.NPARS, true);
	// Write the RNG states
	ocl.write_buffer<Ovec<cl_uint>&>(rng, 3, 1, true);

	// Set the numeric vector that will hold all the samples
	NumericMatrix samples(draws, (cfg.NPARS + 1));

	Rcout << "@@main: Staring iterations" << std::endl;

	// And loop through the iterations
	for (int iter = 0; iter < draws; iter++)
	{
		// Run the kernel on all devices
		ocl.run_kernel("mcmc");
		// Read result from GPU to here
		ocl.read_buffer<Ovec<cl_double>&>(prior, 0, 1, true);
		ocl.read_buffer<Ovec<cl_double>&>(ll,    1, 1, true);
		ocl.read_buffer<Ovec<cl_double>&>(par,   2, cfg.NPARS, true);
		// Kernel needs to have finished
		ocl.finish();

		// Calculate the next point
		barker_calc(ll, prior, par, cfg, samples, iter, ocl);

		Rcout << "@@main: iter " << iter
		<< " \tpost: " << samples.at(iter, 0)
		<< " \tpar["   << show_sd << "]: " << samples.at(iter, show_sd + 1)
		<< " \tsd["    << show_sd << "]: " << jump.at(show_sd)
		<< std::endl;
	}

	return samples;
};

