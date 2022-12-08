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
//' @param dat        Double precision data
// [[Rcpp::export]]
List par_temp
(
	String kernel_code,
	List config,
	NumericVector init,
	NumericVector jump,
	List          dat
)
{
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
		config["beta_rounds"],
		config["burn_sd"],
		config["blank_sd"],
		config["jump_mult"],
	};

	// Keep track of running average of the acceptance ratio
	rvar run_avg(cfg);

	// Add the prior column
	ocl.make_buffer<cl_float>(CL_MEM_WRITE_ONLY, 1, true);
	// Add the likelihood column
	ocl.make_buffer<cl_float>(CL_MEM_WRITE_ONLY, 1, true);
	// Add column for parameters
	ocl.make_buffer<cl_float>(CL_MEM_READ_WRITE, cfg.NPARS, true);
	// Add the beta parameters for tempering
	ocl.make_buffer<cl_float>(CL_MEM_READ_ONLY, 1, true);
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
	// The arrays for the tempering parameters
	Ovec<cl_float> beta(&ocl, 1);
	std::vector<cl_float> beta_vec(cfg.POINTS);
	// Also implement a vector to catch the rejection rate per beta
	std::vector<cl_float> beta_rrate(cfg.POINTS);
	std::fill(beta_rrate.begin(), beta_rrate.end(), 0.0);
	// The arrays for the RNG states
	Ovec<cl_uint> rng(&ocl, 1);
	// The arrays keeping track of the beta assigned to each machine
	mbvec mbv = {
		Ovec<cl_int>(&ocl, 1),
		Ovec<cl_int>(&ocl, 1)
	};

	// Initialize the parameter vector
	cl_float *par_init, *like_init, *prior_init, *beta_init;
	int     *mb, *bm;
	cl_uint *rng_init;

	int counter = 0;
	cl_float denom = (cl_float)(cfg.POINTS - 1);
	// loop through all devices to initialize per-device
	for (int d = 0; d < ocl.ndev; d++)
	{
		// Parameter
		par_init  = par.getv(d);
		// likelihood
		like_init  = ll.getv(d);
		// prior
		prior_init = prior.getv(d);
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
				*par_init = init[j];
				par_init++;
			}
			// Set prior and posterior to lowest possible values
			*like_init  = (std::numeric_limits<cl_float>::lowest());
			*prior_init = (std::numeric_limits<cl_float>::lowest());
			// Set the Beta parameters to a mesh grid
			*beta_init = (cl_float) counter / denom;
			beta_vec.at(counter) = *beta_init;
			// Set the initial RNG state to be equal to the work item index
			*rng_init = (counter + 1) * 10 + (int)round(R::runif(0, 10)) ;
			// Initialize at identity
			*mb = counter;
			*bm = counter;
			// Increment pointers
			like_init++;
			prior_init++;
			beta_init++;
			mb++;
			bm++;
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
	ocl.write_buffer<Ovec<cl_uint>&>(rng, 4, 1, true);

	// Set the numeric vector that will hold all the samples
	NumericMatrix samples(draws, (cfg.NPARS + 1));

	// Keep track of betas and rejection rates
	NumericMatrix beta_samples(draws, cfg.POINTS);
	NumericMatrix beta_r_samples(draws, cfg.POINTS);

	Rcout << "@@main: Staring iterations" << std::endl;
	// And loop through the iterations
	for (int iter = 0; iter < draws; iter++)
	{
		// Set the Beta buffer
		ocl.write_buffer<Ovec<cl_float>&>(beta, 3, 1, true);
		// Run the kernel on all devices
		ocl.run_kernel("mcmc");
		// Read result from GPU to here
		ocl.read_buffer<Ovec<cl_float>&>(prior, 0, 1, true);
		ocl.read_buffer<Ovec<cl_float>&>(ll,    1, 1, true);
		ocl.read_buffer<Ovec<cl_float>&>(par,   2, cfg.NPARS, true);
		// Kernel needs to have finished
		ocl.finish();

		// Calculate the next point
		pt_calc(ll,
				prior,
				par,
				beta,
				beta_vec,
				beta_rrate,
				beta_samples,
				beta_r_samples,
				cfg, samples, iter,
				mbv,
				jvec,
				run_avg,
				ocl
			);

		Rcout << "@@main: iter " << iter
		<< " \tpost: " << samples.at(iter, 0)
		<< " \tpar["   << show_sd << "]: " << samples.at(iter, show_sd + 1)
		<< " \tsd["    << show_sd << "]: " << jvec.at(show_sd)
		<< std::endl;
	}

	List out = List::create(beta_r_samples, beta_samples, samples);

	return out;
};
