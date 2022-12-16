#include <Rcpp.h>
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

uint64_t timeSinceEpochMillisec() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

void fmcmc_display(
	Ovec<cl_float> &ll,
	Ovec<cl_float> &prior,
	Ovec<cl_float> &par,
	Ovec<cl_float> &jump,
	std::vector<int> &rbvec,
	bconf &cfg,
	int iter,
	List config,
	cl_float &avg_accept
) {

	std::vector<cl_float> drow(cfg.NPARS + 1);
	// The posterior
	drow.at(0) = ll.at(0) + prior.at(0);

	cl_float *par_i;
	par_i   = par.getv(0);
	for (int p = 0; p < cfg.NPARS; p++) {
		drow.at(p + 1) = *par_i;
		par_i++;
	}

	// Average rubber bands per chain
	cl_float num_rb = 0.0;
	std::for_each(rbvec.begin(), rbvec.end(), [&] (cl_float n) {
			num_rb += n;
	});
	num_rb = num_rb / cfg.POINTS;

	int show_sd = config["show_sd"];
	int iskip = config["skip"];
	int ikeep = config["keep_every"];

	if (iter >= iskip && ((iter - iskip) % ikeep) == 0) {
		Rcout  << "**iter: " << iter;
	} else {
		Rcout  << "@@iter: " << iter;
	}

	Rcout
	<< " \tpost: "   << drow.at(0)
	<< " \tpar["     << show_sd << "]: " << drow.at(show_sd + 1)
	<< " \tsd["      << show_sd << "]: " << jump.at(show_sd)
	<< " \trb: "     << num_rb
	<< " \taccept: " << avg_accept
	<< std::endl;

}

int fmcmc_rubberband(
	Ovec<cl_float> &ll,
	Ovec<cl_float> &prior,
	Ovec<cl_float> &par,
	bconf &cfg,
	int iter,
	OclHandler &ocl,
	std::vector<cl_float> &m1,
	std::vector<cl_float> &m2,
	std::vector<int> &rbvec,
	List config
){

	// Clear the vector
	std::fill(rbvec.begin(), rbvec.end(), 0);

	int iskip = config["rubber_band"];
	int rb    = config["rb_bottom"];
	if (iter > iskip || iter < rb) {
		return(0);
	}

	cl_float *par_i, var;
	int rnum = iter * cfg.POINTS;

	// Assign the chosen pars to the full sample
	std::vector<cl_float> rb_bounds = Rcpp::as<std::vector<cl_float>>(config["rb_bounds"]);
	cl_float upper = rb_bounds[0], correct = rb_bounds[1];

	int b = 0, j = 0;;
	for (int d = 0; d < ocl.ndev ; d++) {
		par_i   = par.getv(d);
		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			b = 0;
			for (int p = 0; p < cfg.NPARS; p++) {
				// Calculate the standard deviation
				var = m2.at(p) - (m1.at(p) * m1.at(p));
				var = sqrt(var);
				// If the parameter is more than 5 standard deviations from the mean,
				// rubber band it to 3 deviations away
				if (*par_i > (m1.at(p) + upper * var)) {
					*par_i = m1.at(p) + correct * var;
					b++;
				} else if (*par_i < (m1.at(p) - upper * var)) {
					*par_i = m1.at(p) - correct * var;
					b++;
				}
				// Increment the iterator
				par_i++;
			}

			rbvec.at(j) = b;

			j++;
		}
	}

	// Write the parameter buffer
	ocl.write_buffer<Ovec<cl_float>&>(par, 2, cfg.NPARS, true);

	return(1);
}

void collect_samples(
	Ovec<cl_float> &ll,
	Ovec<cl_float> &prior,
	Ovec<cl_float> &par,
	bconf &cfg,
	NumericMatrix &samples,
	OclHandler &ocl,
	int iter,
	int keep_row
)
{
	cl_float *ll_p, *prior_p, *par_i;
	int rnum = keep_row * cfg.POINTS;
	// Assign the chosen pars to the full sample
	for (int d = 0; d < ocl.ndev ; d++) {
		ll_p    = ll.getv(d);
		prior_p = prior.getv(d);
		par_i   = par.getv(d);

		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			// First the posterior
			samples.at(rnum + wi, 0) = *ll_p + *prior_p;
			// Second the chain
			samples.at(rnum + wi, 1) = wi;
			// Third the iteration
			samples.at(rnum + wi, 2) = iter;

			for (int p = 0; p < cfg.NPARS; p++) {
				// Save the parameters
				samples.at(rnum + wi, 3 + p) = *par_i;
				par_i++;
			}
			ll_p++;
			prior_p++;
		}
	}

}

void fmcmc_calc(
	Ovec<cl_float> &ll,
	Ovec<cl_float> &prior,
	Ovec<cl_float> &par,
	Ovec<cl_float> &accepts,
	Ovec<cl_float> &jump,
	bconf &cfg,
	NumericMatrix &samples,
	int iter,
	OclHandler &ocl,
	std::vector<std::vector<cl_float>> &rm1,
	std::vector<std::vector<cl_float>> &rm2,
	std::vector<cl_float> &m1,
	std::vector<cl_float> &m2,
	cl_float &jump_mult,
	cl_float &avg_accept
){

	cl_float *par_i, *rej_i;
	cl_float *rm1_i, *rm2_i;

	int rnum = iter * cfg.POINTS;

	// Set m1 and m2 to 0
	std::fill(m1.begin(), m1.end(), 0);
	std::fill(m2.begin(), m2.end(), 0);

	// Reset to 0
	avg_accept = 0;

	// Assign the chosen pars to the full sample
	// Work item counter
	int wic = -1;
	for (int d = 0; d < ocl.ndev ; d++) {
		par_i   = par.getv(d);
		rej_i   = accepts.getv(d);
		for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
			// Increment the work item counter
			wic++;

			rm1_i = rm1.at(wic).data();
			rm2_i = rm2.at(wic).data();

			avg_accept += *rej_i / cfg.POINTS;
			rej_i++;

			for (int p = 0; p < cfg.NPARS; p++) {

				// Winithin chain mean and variance
				*rm1_i = *rm1_i * (iter / (iter + 1)) + (*par_i / (iter + 1));
				*rm2_i = *rm2_i * (iter / (iter + 1)) + ((*par_i * *par_i) / (iter + 1));

				// Between chain mean and variance parameters
				// Live mean algorithm
				m1.at(p) += *par_i / cfg.POINTS;
				// Live variance
				m2.at(p) += (*par_i * *par_i) / cfg.POINTS;

				// Increment the iterators
				par_i++;
				rm1_i++;
				rm2_i++;
			}
		}
	}
	// Update jump after the burn_sd
	if (iter > cfg.BURNSD) {

		if (avg_accept < .15) {
			jump_mult = jump_mult * .95;
		} else if (avg_accept > .5) {
			jump_mult = jump_mult * 1.01;
		}
		//jump_mult = 1;

		cl_float bvar, wvar, *jump_i;
		wic = 0;
		for (int d = 0; d < ocl.ndev ; d++) {
			jump_i = jump.getv(d);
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

					// Average the between and within variance
					*jump_i = ((bvar + wvar) / 2);
					// Adjust this by a scaling factor to keep acceptance rates in a good range
					*jump_i = *jump_i * (2.4 / sqrt(cfg.NPARS)) * jump_mult;

					rm1_i++;
					rm2_i++;
					jump_i++;
					//Rcout << var << std::endl;
				}
				wic++;
			}
		}

		// Write the jump buffer
		ocl.write_buffer<Ovec<cl_float>&>(jump, 4, cfg.NPARS, true);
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
	// Keep every ikeep iterations
	int ikeep = config["keep_every"];
	// Skip the first iskip iterations
	int iskip = config["skip"];

	// number of iterations
	int niter = iskip + ikeep * draws;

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
	ocl.make_buffer<cl_float>(CL_MEM_READ_ONLY, cfg.NPARS, true);

	// Add column to hold the average rejection states
	ocl.make_buffer<cl_uint>(CL_MEM_WRITE_ONLY, 1, true);
	std::vector<cl_float> wzeros(cfg.POINTS);
	std::fill(wzeros.begin(), wzeros.end(), 0.0);
	ocl.write_buffer<cl_float*>(wzeros.data(), ocl.bi(), 1, true);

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
	// The arrays for the jumps
	Ovec<cl_float> jvec(&ocl, cfg.NPARS);
	// The arrays for the rejection statistics
	Ovec<cl_float> accepts(&ocl, 1);

	// Initialize the parameter vector
	cl_float *par_init, *like_init, *prior_init, *rej_init, *jump_init;
	cl_uint *rng_init;

	int counter = 0;
	// loop through all devices to initialize per-device
	for (int d = 0; d < ocl.ndev; d++)
	{
		// Parameter
		par_init   = par.getv(d);
		// likelihood
		like_init  = ll.getv(d);
		// prior
		prior_init = prior.getv(d);
		// rng
		rng_init   = rng.getv(d);
		// rng
		jump_init  = jvec.getv(d);
		// rejects
		rej_init   = accepts.getv(d);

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
			*rng_init = (counter + 1) * 10 + (int)round(R::runif(0, 10)) ;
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
	ocl.write_buffer<Ovec<cl_float>&>(prior,   0, 1, true);
	// Write the likelihood buffer
	ocl.write_buffer<Ovec<cl_float>&>(ll,      1, 1, true);
	// Write the parameter buffer
	ocl.write_buffer<Ovec<cl_float>&>(par,     2, cfg.NPARS, true);
	// Write the RNG states
	ocl.write_buffer<Ovec<cl_uint>&>(rng,      3, 1, true);
	// Write the RNG states
	ocl.write_buffer<Ovec<cl_float>&>(jvec,    4, cfg.NPARS, true);
	// Write the rejection buffer
	ocl.write_buffer<Ovec<cl_float>&>(accepts, 5, 1, true);

	// Set the numeric vector that will hold all the samples
	// Extra cols:
	//   posterior
	//   chain
	//   iteration
	int extra_cols = 3;
	NumericMatrix samples(draws * cfg.POINTS, cfg.NPARS + extra_cols);

	// Within chain variance
	std::vector<std::vector<cl_float>> rm1;
	std::vector<std::vector<cl_float>> rm2;

	// Filly with vectors of zeros
	std::vector<cl_float> zeros(cfg.NPARS);
	std::fill(zeros.begin(), zeros.end(), 0.0);
	for (int i = 0; i < cfg.POINTS; i++) {
			rm1.push_back(zeros);
			rm2.push_back(zeros);
	}

	// Between chain variance
	std::vector<cl_float> m1(cfg.NPARS);
	std::vector<cl_float> m2(cfg.NPARS);
	// Rubber band weights
	std::vector<int> rbvec(cfg.POINTS);

	cl_float jump_mult = 1.0;
	cl_float avg_accept = 1.0;

	Rcout << "@@full_mcmc: Staring iterations" << std::endl;

	int riter = 0;
	int keep_row = 0;
	// And loop through the iterations
	ocl.finish();

	double avg_time = 0;
	uint64_t now0 = timeSinceEpochMillisec();
	uint64_t now1;
	double diff = 0, n;

	for (int iter = 0; iter < niter; iter++)
	{
		// Run the kernel on all devices
		ocl.run_kernel("mcmc");
		// Read result from GPU to here
		ocl.read_buffer<Ovec<cl_float>&>(prior,   0, 1, true);
		ocl.read_buffer<Ovec<cl_float>&>(ll,      1, 1, true);
		ocl.read_buffer<Ovec<cl_float>&>(par,     2, cfg.NPARS, true);
		ocl.read_buffer<Ovec<cl_float>&>(accepts, 5, 1, true);
		// Kernel needs to have finished
		ocl.finish();

		// Calculate the jump distribution
		fmcmc_calc(ll, prior, par, accepts, jvec, cfg, samples, iter, ocl, rm1, rm2, m1, m2, jump_mult, avg_accept);

		// Collect the samples
		if (iter > iskip && ((iter - iskip) % ikeep) == 0) {
			collect_samples(ll, prior, par, cfg, samples, ocl, iter, keep_row);
			riter = keep_row * cfg.POINTS;
			keep_row++;
		}
		fmcmc_rubberband(ll, prior, par, cfg, iter, ocl, m1, m2, rbvec, config);

		// Display some information
		fmcmc_display(ll, prior, par, jvec, rbvec, cfg, iter, config, avg_accept);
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

	List out = List::create(samples);

	return out;
};
