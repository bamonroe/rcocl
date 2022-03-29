#include <Rcpp.h>
#include <CL/opencl.hpp>
#include <unistd.h>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

#define JAVG 100
#define __CL_ENABLE_EXCEPTIONS

typedef std::vector<cl::Buffer> bvec;

using namespace Rcpp;

//' @title Parallel Tempering MCMC
//' @param kernel_code The code for the kernel
//' @param plat_num    The platform to run on
//' @param dev_num     The device number to run on
//' @param dat         The non-choice data
//' @param choice      The vector of choices
//' @param config      A list of configuration items
//' @param pars        The initial list of directories
//' @param jump        The jump standard deviations
//' @param lfact       The log-factorial of the number of proposal points
//' @export par_temp
// [[Rcpp::export]]
NumericMatrix par_temp
(
	String kernel_code,
	NumericMatrix dat,
	IntegerVector choice,
	List config,
	NumericVector init,
	NumericVector jump,
	double lfact
)
{
	RNGScope scope;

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

	// The output vector
	n_buffers += 1;
	// The parameters vector
	n_buffers += 1;
	// The jump_sd vector
	n_buffers += 1;
	// The tempering vector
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
		// Add the likelihood column (results / output vector)
		buff[++j] = cl::Buffer(ocl.contexts[d], CL_MEM_WRITE_ONLY, sizeof(double) * ocl.work_items[d]);
		// Add 2 columns for parameters
		buff[++j] = cl::Buffer(ocl.contexts[d], CL_MEM_READ_WRITE, sizeof(double) * cfg.NPARS * ocl.work_items[d]);
		// Add column for jump standard deviations
		buff[++j] = cl::Buffer(ocl.contexts[d], CL_MEM_READ_ONLY,  sizeof(double) * cfg.NPARS * ocl.work_items[d]);
		// Add column for tempering parameters
		buff[++j] = cl::Buffer(ocl.contexts[d], CL_MEM_READ_ONLY,  sizeof(double) * ocl.work_items[d]);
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

	// Set the array that will hold the likelihoods
	Dvec ll(&ocl, 1);
	// The arrary for the parameters
	Dvec par0(&ocl, cfg.NPARS);
	// The arrays for the tempering parameters
	Dvec beta(&ocl, 1);
	Ivec ivec(&ocl, 1);
	Ivec jvec(&ocl, 1);

	// Initialize the parameter vector
	double *p0_init = par0.geti(0);
	for (int i = 0; i < cfg.NPARS; i++)
	{
		*p0_init = init[i];

		p0_init++;
	}

	// Initialize the i, j, and beta vectors
	double *b_init;
	int *i_init, *j_init;
	int count = 0;
	for (int i = 0; i < ocl.ndev; i++)
	{
		i_init = ivec.getv(i);
		j_init = jvec.getv(i);
		b_init = beta.getv(i);
		for (int j = 0; j < ivec.wi[i]; j++)
		{
			*b_init = (double)count / (double)(cfg.POINTS - 1);
			*i_init = count;
			*j_init = count;

			b_init++;
			i_init++;
			j_init++;
			count ++;
		}
	}

	// Set the numeric vector that will hold all the samples
	const int col_extra = 1;
	NumericMatrix samples(draws, (cfg.NPARS + col_extra));

	Rcout << "@@main: Staring iterations" << std::endl;
	double *v0, *b;

	tracker path;

	// And loop through the iterations
	for (int iter = 0; iter < draws; iter++)
	{
		// Add the points to the par vector
		pt_points(par0, jump, cfg, run_avg, iter);

		// Set the parameter, jump, and beta buffers
		for (int i = 0; i < ocl.ndev; i++)
		{
			v0 = par0.getv(i);
			b  = beta.getv(i);
			ocl.queues[i].enqueueWriteBuffer(buffers[i][1], CL_FALSE, 0, sizeof(double) * cfg.NPARS * ocl.work_items[i], v0);
			ocl.queues[i].enqueueWriteBuffer(buffers[i][2], CL_FALSE, 0, sizeof(double) * cfg.NPARS * ocl.work_items[i], jump.begin());
			ocl.queues[i].enqueueWriteBuffer(buffers[i][3], CL_FALSE, 0, sizeof(double) * cfg.NPARS * ocl.work_items[i], b);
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
			ocl.queues[i].enqueueReadBuffer(buffers[i][0],
				CL_TRUE,
				0,
				sizeof(double) * ocl.work_items[i],
				ll.getv(i));

			// The parameters chosen are int he par0 vector
			ocl.queues[i].enqueueReadBuffer(buffers[i][1],
				CL_TRUE,
				0,
				sizeof(double) * ocl.work_items[i],
				par0.getv(i));
		}

		// Kernel needs to have finished
		for (int i = 0; i < ocl.ndev; i++)
		{
			ocl.queues[i].finish();
		}

		// Calculate the next point
		pt_calc(ll, par0, beta, run_avg, cfg, samples, path, iter);

		if (adj_jump && iter > cfg.MITER)
		{
			run_avg.mult(adj_bounds);
		}

		Rcout << "@@main: iter " << iter
		<< " \tsd[" << show_sd << "]: " << jump.at(show_sd)
		<< " \tpath: " << path.path
		<< " \tnz: " << path.nz
		<< " \tnz_avg: " << run_avg.nz_avg
		<< " \tmult: " << run_avg.m
		<< std::endl;
	}

	return samples;
};
