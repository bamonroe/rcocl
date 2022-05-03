#include <Rcpp.h>
#include <CL/opencl.hpp>
#include <unistd.h>
#include <limits>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

#define JAVG 100
#define __CL_ENABLE_EXCEPTIONS

using namespace Rcpp;

//' @title Parallel Tempering MCMC
//' @param kernel_code The code for the kernel
//' @param dat         The non-choice data
//' @param choice      The vector of choices
//' @param config      A list of configuration items
//' @param init        The initial parameters
//' @param jump        The jump standard deviations
//' @export par_temp
// [[Rcpp::export]]
NumericMatrix par_temp
(
	String kernel_code,
	NumericMatrix dat,
	IntegerVector choice,
	List config,
	NumericVector init,
	NumericVector jump
)
{

	int dbug = 0;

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

	// Make an array of the nodes that will be used
	std::vector<node> nodes(cfg.POINTS);

	// From here down is problem specific
	// How many buffers
	int n_buffers = 0;

	// The prior and posterior vectors
	n_buffers += 2;
	// The parameters vector
	n_buffers += 1;
	// The number of columns of the regular data
	n_buffers += dat.ncol();
	// We also have a separate integer choice vector
	n_buffers += 1;

	// Declare the array of buffers
	bvec buff(n_buffers);
	std::vector<bvec> buffers(ocl.ndev);

	// Initialize the buffers, j will keep track of the full index
	int j;

	for (int d = 0; d < ocl.ndev; d++)
	{
		j = -1;
		// Add the prior column
		buff[++j] = cl::Buffer(ocl.contexts[d], CL_MEM_WRITE_ONLY, sizeof(double) * ocl.work_items[d]);
		// Add the likelihood column
		buff[++j] = cl::Buffer(ocl.contexts[d], CL_MEM_WRITE_ONLY, sizeof(double) * ocl.work_items[d]);
		// Add column for parameters
		buff[++j] = cl::Buffer(ocl.contexts[d], CL_MEM_READ_ONLY, sizeof(double) * cfg.NPARS * ocl.work_items[d]);
		// Add the Dat vectors
		for (int i = 0; i < dat.ncol(); i++)
		{
			buff[++j] = cl::Buffer(ocl.contexts[d], CL_MEM_READ_ONLY, sizeof(double) * nrows);
		}
		// Add the choice column
		buff[++j] = cl::Buffer(ocl.contexts[d], CL_MEM_READ_ONLY, sizeof(int) * nrows);
		// Add this set of buffers to this device
		buffers[d] = buff;

		// Copy over some of the data
		// The regular data
		for (int i = 0; i < dat.ncol() ; i++)
		{
			j = i + 3;
			ocl.queues[d].enqueueWriteBuffer(buff[j], CL_FALSE, 0, sizeof(double) * nrows, dat.column(i).begin());
		}
		// The choice data
		ocl.queues[d].enqueueWriteBuffer(buff[++j], CL_FALSE, 0, sizeof(int) * nrows, choice.begin());
	}

	// Everything up to here needs to have finished
	for (int i = 0; i < ocl.ndev; i++)
	{
		ocl.queues[i].finish();
	}

	// Set the array that will hold the prior
	Dvec prior0(&ocl, 1);
	Dvec prior1(&ocl, 1);
	// Set the array that will hold the likelihoods
	Dvec ll0(&ocl, 1);
	Dvec ll1(&ocl, 1);
	// The arrary for the parameters
	Dvec par0(&ocl, cfg.NPARS); // Initial
	Dvec par1(&ocl, cfg.NPARS); // Proposed

	// The arrays for the tempering parameters
	Dvec beta(&ocl, 1);

	// Initialize the parameter vector
	double *p0_init, *l0_init, *pr0_init, *beta_init;

	for (int i = 0; i < cfg.POINTS; i++)
	{
		// Parameter
		p0_init  = par0.geti(i);
		// likelihood
		l0_init  = ll0.geti(i);
		// prior
		pr0_init = prior0.geti(i);
		// beta
		beta_init = beta.geti(i);

		// Initialize the parameters
		for (int j = 0; j < cfg.NPARS; j++)
		{
			*p0_init = init[j];
			p0_init++;
		}

		// Set prior and posterior to lowest possible values
		*l0_init  = std::numeric_limits<double>::lowest();
		*pr0_init = std::numeric_limits<double>::lowest();

		// Set the Beta parameters to a mesh grid
		*beta_init = (double)i / (double)(cfg.POINTS - 1);

		l0_init++;
		pr0_init++;
		beta_init++;
	}

	// Set the numeric vector that will hold all the samples
	const int col_extra = 1;
	NumericMatrix samples(draws, (cfg.NPARS + col_extra));

	Rcout << "@@main: Staring iterations" << std::endl;
	double *v0;

	tracker path;

	// And loop through the iterations
	for (int iter = 0; iter < draws; iter++)
	{
		// Add the points to the par vector
		pt_points(
			par0, par1,
			jump,
			cfg,
			run_avg,
			iter);

		// Set the parameter buffer
		for (int i = 0; i < ocl.ndev; i++)
		{
			v0 = par1.getv(i);
			ocl.queues[i].enqueueWriteBuffer(buffers[i][2], CL_FALSE, 0, sizeof(double) * cfg.NPARS * ocl.work_items[i], v0);
		}

		for (int i = 0; i < ocl.ndev; i++)
		{
			// Run the kernel
			ocl.kernels[i] = cl::Kernel(ocl.programs[i], kernel_name.c_str());
			for (int j = 0; j < (int)buffers[i].size() ; j++)
			{
				ocl.kernels[i].setArg(j, buffers[i][j]);
			}
			ocl.queues[i].enqueueNDRangeKernel(ocl.kernels[i],
				cl::NullRange,
				cl::NDRange(ocl.work_items[i]),
				cl::NullRange);
		}

		// Read result from GPU to here - blocking
		for (int i = 0; i < ocl.ndev; i++)
		{
			// First the prior
			ocl.queues[i].enqueueReadBuffer(buffers[i][0],
				CL_TRUE,
				0,
				sizeof(double) * ocl.work_items[i],
				prior1.getv(i));

			// Then the likelihood
			ocl.queues[i].enqueueReadBuffer(buffers[i][1],
				CL_TRUE,
				0,
				sizeof(double) * ocl.work_items[i],
				ll1.getv(i));
		}

		// Kernel needs to have finished
		for (int i = 0; i < ocl.ndev; i++)
		{
			ocl.queues[i].finish();
		}

		// Calculate the next point
		pt_calc(ll0, ll1,
				prior0, prior1,
				par0, par1,
				beta, run_avg, cfg, samples, path, iter);

		if (adj_jump && iter > cfg.MITER)
		{
			run_avg.mult(adj_bounds);
		}

		Rcout << "@@main: iter " << iter
		<< " \tpost: " << samples.at(iter, 0)
		<< " \tpar[" << show_sd << "]: " << samples.at(iter, show_sd + 1)
		<< " \tsd[" << show_sd << "]: " << jump.at(show_sd)
		<< std::endl;
	}

	return samples;
};
