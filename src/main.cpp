// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <CL/opencl.hpp>
#include <unistd.h>
#include <limits>
#include <chrono>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

#define __CL_ENABLE_EXCEPTIONS

using namespace Rcpp;

// There are key vectors of values that need to be carried around, we
// store them in a struct
struct Odata {
	Ovec<rtype> prior;
	// Set the array that will hold the likelihoods
	Ovec<rtype> ll;
	// The arrary for the parameters
	Ovec<rtype> par;
	// The arrays for the RNG states
	Ovec<cl_uint> rng;
	// The arrays for the jumps
	Ovec<rtype> jump;
	// The arrays for the rejection statistics
	Ovec<rtype> accepts;
};

void showme(
  Odata &odat,
	OclHandler &ocl,
	bconf &cfg,
	int p
){

	rtype v;
	for (int d = 0; d < ocl.ndev ; d++) {
		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			v = odat.par.at(d, wi, p);
			// Increment the work item counter
			if (!std::isfinite(v)) {
					Rcout << "d: " <<d << " wi: " << wi << " par: " << v  << std::endl;
			}
		}
	}

}

void fmcmc_display(
  Odata &odat,
	bconf &cfg,
	int iter,
	List config,
	rtype &avg_accept
) {

	std::vector<rtype> drow(cfg.NPARS + 1);
	// The posterior
	drow.at(0) = odat.ll.at(0) + odat.prior.at(0);

	rtype *par_i;
	par_i   = odat.par.getv(0);
	for (int p = 0; p < cfg.NPARS; p++) {
		drow.at(p + 1) = *par_i;
		par_i++;
	}

	int show_sd = config["show_sd"];
	int iskip   = config["skip"];
	int ikeep   = config["keep_every"];

	if (iter >= iskip && ((iter - iskip) % ikeep) == 0) {
		Rcout  << "**iter: " << iter;
	} else {
		Rcout  << "@@iter: " << iter;
	}

	Rcout
	<< " \tpost: "   << drow.at(0)
	<< " \tpar["     << show_sd << "]: " << drow.at(show_sd + 1)
	<< " \tsd["      << show_sd << "]: " << odat.jump.at(0, 0, show_sd)
	<< " \taccept: " << avg_accept
	<< std::endl;

}

void collect_samples(
  Odata &odat,
	bconf &cfg,
	NumericMatrix &samples,
	OclHandler &ocl,
	int iter,
	int keep_row
)
{
	rtype *ll_p, *prior_p, *par_i;
	int rnum = keep_row * cfg.CHAINS;
	int irow = 0;
	int chain = 0;
	// Assign the chosen pars to the full sample
	for (int d = 0; d < ocl.ndev ; d++) {
		ll_p    = odat.ll.getv(d);
		prior_p = odat.prior.getv(d);
		par_i   = odat.par.getv(d);

		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			// First the posterior
			samples.at(rnum + irow, 0) = *ll_p + *prior_p;
			// Second the chain
			samples.at(rnum + irow, 1) = chain;
			// Third the iteration
			samples.at(rnum + irow, 2) = iter;

			for (int p = 0; p < cfg.NPARS; p++) {
				// Save the parameters
				samples.at(rnum + irow, 3 + p) = *par_i;
				par_i++;
			}
			irow++;
			ll_p++;
			prior_p++;
			chain++;
		}
	}

}

void fmcmc_calc(
  Odata &odat,
	bconf &cfg,
	NumericMatrix &samples,
	int iter,
	OclHandler &ocl,
	std::vector<std::vector<rtype>> &rm1,
	std::vector<std::vector<rtype>> &rm2,
	std::vector<rtype> &m1,
	std::vector<rtype> &m2,
	rtype &jump_mult,
	rtype &avg_accept,
	List config
){

	rtype *par_i, *rej_i;
	rtype *rm1_i, *rm2_i;

	int rnum = iter * cfg.CHAINS;

	// Set m1 and m2 to 0
	std::fill(m1.begin(), m1.end(), 0);
	std::fill(m2.begin(), m2.end(), 0);

	// Reset to 0
	avg_accept = 0;

	// Work item counter
	int wic = -1;
	for (int d = 0; d < ocl.ndev ; d++) {
		par_i   = odat.par.getv(d);
		rej_i   = odat.accepts.getv(d);
		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			// Increment the work item counter
			wic++;

			rm1_i = rm1.at(wic).data();
			rm2_i = rm2.at(wic).data();

			avg_accept += *rej_i / cfg.CHAINS;
			rej_i++;

			for (int p = 0; p < cfg.NPARS; p++) {

				// Winithin chain mean and variance
				*rm1_i = *rm1_i * ((iter - 1) / iter) + (*par_i / iter);
				*rm2_i = *rm2_i * ((iter - 1) / iter) + ((*par_i * *par_i) / iter);

				// Between chain mean and variance parameters
				// Live mean algorithm
				m1.at(p) += *par_i / cfg.CHAINS;
				// Live variance
				m2.at(p) += (*par_i * *par_i) / cfg.CHAINS;

				// Increment the iterators
				par_i++;
				rm1_i++;
				rm2_i++;
			}
		}
	}
	// Update jump after the burn_sd
	int sd_stop  = config["sd_stop"];
	int sd_every = config["sd_every"];
	rtype sd_mult = config["sd_mult"];

	if (iter >= cfg.BURNSD && iter < sd_stop && iter % sd_every == 0) {

		rtype bvar, wvar, *jump_i;

		// The fraction of the jump distribution given by between chain variance
		rtype bfactor = config["bfactor"];

		wic = 0;
		for (int d = 0; d < ocl.ndev ; d++) {
			jump_i = odat.jump.getv(d);
			for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
				rm1_i = rm1.at(wic).data();
				rm2_i = rm2.at(wic).data();
				for (int p = 0; p < cfg.NPARS; p++) {
					// Between_chain variance
					bvar = m2.at(p) - (m1.at(p) * m1.at(p));
					bvar = sqrt(bvar);

					// Within_chain variance
					wvar = *rm2_i - (*rm1_i * *rm1_i);
					wvar = sqrt(wvar);

					if (!std::isfinite(wvar)) {
						Rcout << "Non-finite within variance:" << std::endl;
						Rcout << "d: " <<d << " wi: " << wi << " p: " << p  << std::endl;
						Rcout << "wvar: " << *rm2_i - (*rm1_i * *rm1_i) << std::endl;
						Rcout << "bvar: " << m2.at(p) - (m1.at(p) * m1.at(p)) << std::endl;
						Rcout << "rm1: " << *rm1_i  << std::endl;
						Rcout << "rm2: " << *rm2_i  << std::endl;
						Rcout << "m1 " << m1.at(p) << std::endl;
						Rcout << "m2 " << m2.at(p) << std::endl;
						Rcout << "par(p) " << odat.par.at(d, wi, p) << std::endl;
						showme(odat, ocl, cfg, p);
						std::exit(1);
					}

					if (!std::isfinite(bvar)) {
						Rcout << "Non-finite between variance:" << std::endl;
						Rcout << "d: " <<d << " wi: " << wi << " p: " << p  << std::endl;
						Rcout << "bvar: " << m2.at(p) - (m1.at(p) * m1.at(p)) << std::endl;
						Rcout << "rm1 " << *rm1_i << std::endl;
						Rcout << "rm2 " << *rm2_i << std::endl;
						Rcout << "m1 " << m1.at(p) << std::endl;
						Rcout << "m2 " << m2.at(p) << std::endl;
						Rcout << "wvar(p) " << wvar << std::endl;

						showme(odat, ocl, cfg, p);
						std::exit(1);
					}

					// Average the between and within variance
					*jump_i = (bvar * bfactor) + (wvar * (1 - bfactor));
					// Adjust this by a scaling factor to keep acceptance rates in a good range
					*jump_i = *jump_i * sd_mult;

					rm1_i++;
					rm2_i++;
					jump_i++;
					//Rcout << var << std::endl;
				}
				wic++;
			}
		}

		// Write the jump buffer
		ocl.write_buffer<Ovec<rtype>&>(odat.jump, 4, cfg.NPARS, true);
		ocl.finish();
	}
}

Odata ocl_setup(
	OclHandler    &ocl,
	bconf         &cfg,
	List          &dat,
	NumericVector &init,
	NumericVector &jump
) {

	// Add the prior column
	ocl.make_buffer<rtype>(CL_MEM_READ_WRITE, 1, true);
	// Add the likelihood column
	ocl.make_buffer<rtype>(CL_MEM_READ_WRITE, 1, true);
	// Add column for parameters
	ocl.make_buffer<rtype>(CL_MEM_READ_WRITE, cfg.NPARS, true);
	// Add column to hold the state for RNG
	ocl.make_buffer<cl_uint>(CL_MEM_READ_WRITE, 1, true);
	// Add column for the standard deviation of the proposal distributions
	ocl.make_buffer<rtype>(CL_MEM_READ_ONLY, cfg.NPARS, true);

	// Add column to hold the average rejection states
	ocl.make_buffer<cl_uint>(CL_MEM_WRITE_ONLY, 1, true);
	std::vector<rtype> wzeros(cfg.CHAINS);
	std::fill(wzeros.begin(), wzeros.end(), 0.0);
	ocl.write_buffer<rtype*>(wzeros.data(), ocl.bi(), 1, true);

	// Write in the data
	List ddat, idat;

	NumericVector dvec;
	IntegerVector ivec;

	ddat = dat["double"];
	idat = dat["int"];

	for (int i = 0; i < ddat.length(); i++) {
		// Get the List item into vectors
		dvec = ddat[i];
		std::vector<rtype> sdvec (dvec.begin(), dvec.end());

		ocl.make_buffer<rtype>(CL_MEM_READ_ONLY, sdvec.size(), false);
		ocl.write_buffer<rtype*>(sdvec.data(), ocl.bi(), dvec.length(), false);
		ocl.finish();
	}

	for (int i = 0; i < idat.length(); i++) {
		// Get the List item into vectors
		ivec = idat.at(i);
		ocl.make_buffer<cl_int>(CL_MEM_READ_ONLY, ivec.length(), false);
		ocl.write_buffer<cl_int*>(ivec.begin(), ocl.bi(), ivec.length(), false);
	}

	// Everything up to here needs to have finished
	ocl.finish();

  // This struct will carry around these ovecs and be returned from this
  // setup
  Odata odat = {
		// Set the array that will hold the prior
		Ovec<rtype>(&ocl, 1),
		// Set the array that will hold the likelihoods
		Ovec<rtype>(&ocl, 1),
		// The arrary for the parameters
		Ovec<rtype>(&ocl, cfg.NPARS), // Initial
		// The arrays for the RNG states
		Ovec<cl_uint>(&ocl, 1),
		// The arrays for the jumps
		Ovec<rtype>(&ocl, cfg.NPARS),
		// The arrays for the rejection statistics
		Ovec<rtype>(&ocl, 1)
	};

	// Initialize the parameter vector
	rtype *par_init, *like_init, *prior_init, *rej_init, *jump_init;
	cl_uint *rng_init;

	int counter = 0;
	// loop through all devices to initialize per-device
	for (int d = 0; d < ocl.ndev; d++)
	{
		// Parameter
		par_init   = odat.par.getv(d);
		// likelihood
		like_init  = odat.ll.getv(d);
		// prior
		prior_init = odat.prior.getv(d);
		// rng
		rng_init   = odat.rng.getv(d);
		// rng
		jump_init  = odat.jump.getv(d);
		// rejects
		rej_init   = odat.accepts.getv(d);

		// Loop through the work-items per device
		for (int i = 0; i < ocl.work_items[d]; i++){
			// Initialize the parameters
			for (int j = 0; j < cfg.NPARS; j++)
			{
				*par_init  = init[j];
				*jump_init = jump[j];
				par_init++;
				jump_init++;
			}
			// Set prior and posterior to lowest possible values
			*like_init  = -90000;
			*prior_init = -10000;
			// Set the initial RNG state to be equal to the work item index
			*rng_init = (counter + 1) * 10 + (cl_uint)round(R::runif(0, 10)) ;
			// Initializing rejections at 0
			*rej_init = 0.0;
			// Increment pointers
			like_init++;
			prior_init++;
			rng_init++;
			rej_init++;
			counter++;
		}
	}

	// Write the prior buffer
	ocl.write_buffer<Ovec<rtype>&>(odat.prior,   0, 1, true);
	// Write the likelihood buffer
	ocl.write_buffer<Ovec<rtype>&>(odat.ll,      1, 1, true);
	// Write the parameter buffer
	ocl.write_buffer<Ovec<rtype>&>(odat.par,     2, cfg.NPARS, true);
	// Write the RNG states
	ocl.write_buffer<Ovec<cl_uint>&>(odat.rng,   3, 1, true);
	// Write the jump buffer
	ocl.write_buffer<Ovec<rtype>&>(odat.jump,    4, cfg.NPARS, true);
	// Write the rejection buffer
	ocl.write_buffer<Ovec<rtype>&>(odat.accepts, 5, 1, true);

	return odat;
}

//' @title Gather samples from _every_ chain
//' @param kernel_code The code for the kernel
//' @param config      A list of configuration items
//' @param init        The initial parameters
//' @param jump        The jump standard deviations
//' @param dat         rtype precision data
// [[Rcpp::export]]
NumericMatrix full_mcmc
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
	// Keep every ikeep iterations
	int ikeep = config["keep_every"];
	// Skip the first iskip iterations
	int iskip = config["skip"];
	// Total number of iterations to run
	int niter = iskip + ikeep * draws;
	// Which algorithm are we running
	std::string algo = config["algo"];

	// Fix a = 0.5 after this many iterations
	const int show_sd = config["show_sd"];
	// The device number
	List dlist = config["dlist"];
	// Some pieces need to be carried arround, and List types don't always
	// play well with others, so let's save them in a struct
	bconf cfg = {
		config["npar"],
		config["chains"],
		config["burn_sd"],
	};

	// Some variables for timekeeping
	double avg_time = 0, diff = 0, n;
	uint64_t now0 = timeSinceEpochMillisec(), now1;

	// We only keep a certain number of samples over all iterations. This
	// keeps track of the number of samples that have been kept thus far.
	int keep_row = 0;

	// Now actually begin initializing the OpenCL stuff
	// Get all platforms (devices)
	OclHandler ocl(dlist, kernel_code);
	// Initialize the buffers on the devices
	Odata odat = ocl_setup(ocl, cfg, dat, init, jump);

	// Set the numeric vector that will hold all the samples
	// Extra cols:
	//   posterior
	//   chain
	//   iteration
	int extra_cols = 3;
	NumericMatrix samples(draws * cfg.CHAINS, cfg.NPARS + extra_cols);

	// Within chain variance
	std::vector<std::vector<rtype>> rm1;
	std::vector<std::vector<rtype>> rm2;

	// Filly with vectors of zeros
	std::vector<rtype> zeros(cfg.NPARS);
	std::fill(zeros.begin(), zeros.end(), 0.0);
	for (int i = 0; i < cfg.CHAINS; i++) {
		rm1.push_back(zeros);
		rm2.push_back(zeros);
	}

	// Between chain variance
	std::vector<rtype> m1(cfg.NPARS);
	std::vector<rtype> m2(cfg.NPARS);

	rtype jump_mult = 1.0;
	rtype avg_accept = 1.0;

	Rcout << "@@full_mcmc: Staring iterations" << std::endl;

	// And loop through the iterations
	ocl.finish();


	for (int iter = 1; iter <= niter; iter++)
	{
		// Run the kernel on all devices
		ocl.run_kernel(algo);
		// Read result from GPU to here
		ocl.read_buffer<Ovec<rtype>&>(odat.prior,   0, 1, true);
		ocl.read_buffer<Ovec<rtype>&>(odat.ll,      1, 1, true);
		ocl.read_buffer<Ovec<rtype>&>(odat.par,     2, cfg.NPARS, true);
		ocl.read_buffer<Ovec<cl_uint>&>(odat.rng,   3, 1, true);
		ocl.read_buffer<Ovec<rtype>&>(odat.accepts, 5, 1, true);
		// Kernel needs to have finished
		ocl.finish();

		// Calculate the jump distribution
		fmcmc_calc(odat, cfg, samples, iter, ocl, rm1, rm2, m1, m2, jump_mult, avg_accept, config);

		// Collect the samples
		if (iter > iskip && ((iter - iskip) % ikeep) == 0) {
			collect_samples(odat, cfg, samples, ocl, iter, keep_row);
			keep_row++;
		}

		// Display some information
		fmcmc_display(odat, cfg, iter, config, avg_accept);
		ocl.finish();

		// Collect iteration times
		now1 = timeSinceEpochMillisec();
		diff = now1 - now0;
		n    = iter;
		avg_time =  avg_time * (n / (n + 1)) + (diff / (n + 1));
		now0 = now1;
	}

	Rcout << "Done with iterations" << std::endl;
	Rcout << "Average time per iteration: " << avg_time << "ms" <<std::endl;
	Rcout << "Total iteration time:       " << avg_time * niter / 1000 << "s" <<std::endl;

	return samples;
};
