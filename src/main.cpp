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

//' @title Parallel Tempering MCMC
//' @param kernel_code The code for the kernel
//' @param config      A list of configuration items
//' @param init        The initial parameters
//' @param jump        The jump standard deviations
//' @param ddat        Double precision data
//' @param idat        Integer data
//' @export par_temp
// [[Rcpp::export]]
NumericMatrix par_temp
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

	// The name of the kernel
	std::string kernel_name = config["kernel_name"];
	// Are we adjusting the jump_sd or not?
	bool adj_jump = config["adjust"];
	NumericVector adj_bounds = config["adj_bounds"];
	// Fix a = 0.5 after this many iterations
	const int show_sd = config["show_sd"];
	// The device number
	List dlist = config["dlist"];
	// wwhen to adjust the multiplier
	int miter = config["miter"];
	// How long before you adjust the jump vector to the standard deviation
	int burn_sd = config["burn_sd"];

	// Now actually begin initializing the OpenCL stuff
	// Get all platforms (drivers)
	OclHandler ocl(dlist, kernel_code);

	// Some pieces need to be carried arround, so let's save them in a struct
	bconf cfg = {
		npar,
		ocl.totalwi,
		miter,
		burn_sd,
	};

	// Keep track of running average of the acceptance ratio
	rvar run_avg(cfg);

	// Add the prior column
	ocl.make_buffer(CL_MEM_WRITE_ONLY, "double", 1, true);
	// Add the likelihood column
	ocl.make_buffer(CL_MEM_WRITE_ONLY, "double", 1, true);
	// Add column for parameters
	ocl.make_buffer(CL_MEM_READ_WRITE, "double", cfg.NPARS, true);
	// Add the beta parameters for tempering
	ocl.make_buffer(CL_MEM_READ_ONLY,  "double", 1, true);
	// Add column to hold the state for RNG
	ocl.make_buffer(CL_MEM_READ_WRITE, "uint", 1, true);

	// Add column for the standard deviation of the proposal distributions
	// and write it to devices right away
	ocl.make_buffer(CL_MEM_READ_ONLY, "double", cfg.NPARS, false);
	ocl.write_buffer<double*>(jump.begin(), ocl.bi(), cfg.NPARS, false);

	// Add the double vectors, and write them
	for (int i = 0; i < ddat.ncol(); i++)
	{
		ocl.make_buffer(CL_MEM_READ_ONLY, "double", nrows, false);
		ocl.write_buffer<double*>(ddat.column(i).begin(), ocl.bi(), nrows, false);
	}

	// Add the int vectors
	for (int i = 0; i < idat.ncol(); i++)
	{
		ocl.make_buffer(CL_MEM_READ_ONLY, "int", nrows, false);
		ocl.write_buffer<int*>(idat.column(i).begin(), ocl.bi(), nrows, false);
	}

	// Everything up to here needs to have finished
	ocl.finish();

	// Set the array that will hold the prior
	Dvec prior(&ocl, 1);
	// Set the array that will hold the likelihoods
	Dvec ll(&ocl, 1);
	// The arrary for the parameters
	Dvec par(&ocl, cfg.NPARS); // Initial

	// The arrays for the tempering parameters
	Dvec beta(&ocl, 1);
	// The arrays for the RNG states
	Uvec rng(&ocl, 1);

	// The arrays keeping track of the beta assigned to each machine
	mbvec mbv = {
		Ivec(&ocl, 1),
		Ivec(&ocl, 1)
	};

	// Initialize the parameter vector
	double *p0_init, *l0_init, *pr0_init, *beta_init;
	int  *mb, *bm;
	uint *rng_init;

	int counter = 0;
	double denom = (double)(cfg.POINTS - 1);
	// loop through all devices to initialize per-device
	for (int d = 0; d < ocl.ndev; d++)
	{
		// Parameter
		p0_init  = par.getv(d);
		// likelihood
		l0_init  = ll.getv(d);
		// prior
		pr0_init = prior.getv(d);
		// beta
		beta_init = beta.getv(d);
		// rng
		rng_init = rng.getv(d);

		// Machine to beta, beta to machine
		mb = mbv.mb.getv(d);
		bm = mbv.bm.getv(d);

		// Loop through the work-items per device
		for (int i = 0; i < ocl.work_items[d]; i++){
			// Initialize the parameters
			for (int j = 0; j < cfg.NPARS; j++)
			{
				*p0_init = init[j];
				p0_init++;
			}

			// Set prior and posterior to lowest possible values
			*l0_init  = std::numeric_limits<double>::lowest() / 2;
			*pr0_init = std::numeric_limits<double>::lowest() / 2;

			// Set the Beta parameters to a mesh grid
			*beta_init = (double) counter / denom;

			// Set the initial RNG state to be equal to the work item index
			*rng_init = (counter + 1) * 1000 + round(R::runif(0, 1000)) ;

			// Initialize at identity
			*mb = counter;
			*bm = counter;

			l0_init++;
			pr0_init++;
			beta_init++;
			mb++;
			bm++;
			counter++;
		}
	}

	// Write the prior buffer
	ocl.write_buffer<Dvec&>(prior, 0, 1, true);
	// Write the likelihood buffer
	ocl.write_buffer<Dvec&>(ll, 1, 1, true);
	// Write the parameter buffer
	ocl.write_buffer<Dvec&>(par, 2, cfg.NPARS, true);
	// Write the RNG states
	ocl.write_buffer<Uvec&>(rng, 4, 1, false);

	// Set the numeric vector that will hold all the samples
	const int col_extra = 1;
	NumericMatrix samples(draws, (cfg.NPARS + col_extra));

	Rcout << "@@main: Staring iterations" << std::endl;

	// And loop through the iterations
	for (int iter = 0; iter < draws; iter++)
	{
		// Set the Beta buffer
		ocl.write_buffer<Dvec&>(beta, 3, 1, true);
		// Run the kernel on all devices
		ocl.run_kernel(kernel_name);
		// Read result from GPU to here
		ocl.read_buffer<Dvec&>(prior, 0, 1, true);
		ocl.read_buffer<Dvec&>(ll,    1, 1, true);
		ocl.read_buffer<Dvec&>(par,   2, cfg.NPARS, true);

		// Kernel needs to have finished
		ocl.finish();

		// Calculate the next point
		pt_calc(ll,
				prior,
				par,
				beta, run_avg, cfg, samples, iter,
				mbv);

		if (adj_jump && iter > cfg.MITER)
		{
			run_avg.mult(adj_bounds);
		}

		Rcout << "@@main: iter " << iter
		<< " \tpost: " << samples.at(iter, 0)
		<< " \tpar["   << show_sd << "]: " << samples.at(iter, show_sd + 1)
		<< " \tsd["    << show_sd << "]: " << jump.at(show_sd)
		<< std::endl;
	}

	return samples;
};
