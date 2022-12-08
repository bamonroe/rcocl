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


void max_calc(
	Ovec<cl_float> &ll,
	Ovec<cl_float> &prior,
	Ovec<cl_float> &par,
	std::vector<cl_float> &jump,
	bconf &cfg,
	NumericMatrix &samples,
	int iter,
	OclHandler &ocl,
	cl_float &prevmax
)
{
	// Store the pars associated with the maximum
	std::vector<cl_float> maxpars(cfg.NPARS);
	// Keep track of the maximum likelihood
	cl_float mlike = std::numeric_limits<cl_float>::lowest();
	// and prior
	cl_float mprior = std::numeric_limits<cl_float>::lowest();

	cl_float *ml, *mp, *wp, post;
	// Loop through all devices and work items
	int v = 0;
	for (int dev = 0; dev < ocl.ndev; dev++) {
		ml = ll.getv(dev);
		mp = prior.getv(dev);
		for (int w = 0; w < ocl.work_items[dev]; w++) {
			// Calculate the posterior
			post = *ml + *mp;
			// Get the maximum posterior
			if (post > (mlike + mprior)) {
				mlike  = *ml;
				mprior = *mp;
				wp = par.geti(v);
				for (int i = 0; i < cfg.NPARS; i++) {
					maxpars[i] = *wp;
					wp++;
				}
			}
			ml++;
			mp++;
			v++;
		}
	}

	// Adjust the jump size depending on advancement
	post = mlike + mprior;
	if (post > prevmax) {
		for (int i = 0; i < jump.size(); i++) {
			jump[i] = jump[i] * 1.0;
		}
		prevmax = post;
	} else {
		for (int i = 0; i < jump.size(); i++) {
			jump[i] = jump[i] * 1.0;
		}
	}
	ocl.write_buffer<cl_float*>(jump.data(), 4, cfg.NPARS, false);

	for (int dev = 0; dev < ocl.ndev; dev++) {
		ml = ll.getv(dev);
		mp = prior.getv(dev);
		wp = par.getv(dev);
		for (int w = 0; w < ocl.work_items[dev]; w++) {
			*ml = mlike;
			*mp = mprior;
			for (int i = 0; i < cfg.NPARS; i++) {
				*wp = maxpars[i];
				wp++;
			}
			ml++;
			mp++;
		}
	}

	// Write the prior buffer
	ocl.write_buffer<Ovec<cl_float>&>(prior, 0, 1, true);
	// Write the likelihood buffer
	ocl.write_buffer<Ovec<cl_float>&>(ll, 1, 1, true);
	// Write the parameter buffer
	ocl.write_buffer<Ovec<cl_float>&>(par, 2, cfg.NPARS, true);

	// Store the posterior - without the tempering
	samples.at(iter, 0) = mprior + mlike;
	for (int i = 0; i < cfg.NPARS; i++)
	{
		// Store the parameters
		samples.at(iter, i + 1) = maxpars[i];
	}
};

void barker_calc(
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

	cl_float *ll_p, *prior_p, *prob_i;
	// Sum the denominator
	cl_float denom   = 0.0;
	cl_float val;
	cl_float max_val = ll.at(0) + prior.at(0);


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
	std::vector<cl_float> prob(cfg.POINTS);

	// Then we can calculate the denominator
	int i = 0;
	for (int d = 0; d < ocl.ndev ; d++) {
		ll_p    = ll.getv(d);
		prior_p = prior.getv(d);

		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			val =  *ll_p + *prior_p - max_val;
			val = exp(val);
			prob[i] = val;
			denom += val;
			ll_p++;
			prior_p++;
			i++;
		}
	}

	// Finally calculate the cumulative probabilities
	cl_float res = Rf_runif(0, 1);
	prob.at(0) = prob.at(0) / denom;

	// Chosen has the chosen point. 
	int chosen = 0;
	if (res < prob.at(0)) {
		chosen = 0;
	} else {
		for (int i = 1; i < cfg.POINTS; i++) {
			prob.at(i) =  prob.at(i) / denom;
			prob.at(i) += prob.at(i - 1);
			// Rcout << "prob.at(" << i << ") = " << prob.at(i) << std::endl;
			if (
				((res > prob.at(i - 1)) && (res < prob.at(i))) ||
				i == (cfg.POINTS - 1)
			) {
				chosen = i;
				break;
			}
		}
	}

	/*
	Rcout << "points: " << cfg.POINTS << std::endl;
	Rcout << "chosen: " << chosen << std::endl;
	Rcout << "p at p: " << prob.at(cfg.POINTS - 1) << std::endl;
	*/

	// Collect the sample
	samples.at(iter, 0) = ll.at(chosen) + prior.at(chosen);

	cl_float *pi = par.geti(chosen);
	std::vector<cl_float> cpars(cfg.NPARS);

	for (int i = 0; i < cfg.NPARS; i++) {
		cpars[i] = *pi;
		samples.at(iter, i + 1) = *pi;
		pi++;
	}

	// Assign the chosen pars to the full sample
	cl_float *par_i;
	for (int d = 0; d < ocl.ndev ; d++) {
		par_i   = par.getv(d);
		ll_p    = ll.getv(d);
		prior_p = prior.getv(d);
		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			*ll_p    = ll.at(chosen);
			*prior_p = prior.at(chosen);
			for (int p = 0; p < cfg.NPARS; p++) {
				*par_i = cpars[p];
				par_i++;
			}
			ll_p++;
			prior_p++;
		}
	}

	run_avg.update(cpars);
	if (iter > run_avg.burn_sd) {
		run_avg.jwrite(jump);
	}
	for (int i = 0; i < cfg.NPARS; i++) {
		//Rcout << jump[i] << std::endl;
	}

	// Write the prior buffer
	ocl.write_buffer<Ovec<cl_float>&>(prior, 0, 1, true);
	// Write the likelihood buffer
	ocl.write_buffer<Ovec<cl_float>&>(ll, 1, 1, true);
	// Write the parameter buffer
	ocl.write_buffer<Ovec<cl_float>&>(par, 2, cfg.NPARS, true);
	// Write the jump buffer
	ocl.write_buffer<cl_float*>(jump.data(), 4, cfg.NPARS, false);

}

//' @title Random Walk Maximize Posterior
//' @param kernel_code The code for the kernel
//' @param config      A list of configuration items
//' @param init        The initial parameters
//' @param jump        The jump standard deviations
//' @param dat         cl_float precision data
//' @param use_barker  use barker maximization
// [[Rcpp::export]]
List max_post
(
	String kernel_code,
	List config,
	NumericVector init,
	NumericVector jump,
	List          dat,
	int           use_barker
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
	NumericMatrix samples(draws, (cfg.NPARS + 1));

	Rcout << "@@main: Staring iterations" << std::endl;

	cl_float prevmax = std::numeric_limits<cl_float>::lowest();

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

		// Calculate the next point
		if (use_barker == 1) {
			barker_calc(ll, prior, par, jvec, cfg, samples, iter, ocl, run_avg);
			Rcout << "@@barker: iter " << iter;
		} else {
			max_calc(ll, prior, par, jvec, cfg, samples, iter, ocl, prevmax);
			Rcout << "@@max: iter " << iter;
		}

		Rcout << " \tpost: " << samples.at(iter, 0)
		<< " \tpar["   << show_sd << "]: " << samples.at(iter, show_sd + 1)
		<< " \tsd["    << show_sd << "]: " << jvec.at(show_sd)
		<< std::endl;

	}

	List out = List::create(samples);

	return out;
};

