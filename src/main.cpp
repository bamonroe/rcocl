#include <Rcpp.h>
#include <CL/opencl.hpp>
#include "main.hpp"
#include <unistd.h>

#define JAVG 100
#define __CL_ENABLE_EXCEPTIONS

typedef std::vector<cl::Buffer> bvec;

void set_sd(NumericVector *jump, NumericMatrix *samples, conf *cfg, int iter) {
	double m, s, v;

	for (int j = 0; j < cfg->NPARS; j++)
	{
		m = 0;
		s = 0;
		v = 0;
		for (int i = 0; i < (cfg->sd_reset_i); i++)
		{
			v = samples->at(iter - (cfg->sd_reset_i) + i, j + 1);
			m += v;
			s += v * v;
		}

		// E(X)^2
		m = m / (double)(cfg->sd_reset_i);
		m = m * m;

		// E(X^2)
		s = s / (double)(cfg->sd_reset_i);

		// Var(X) = E(X^2) - E(X)^2
		v = sqrt(s - m);
		jump->at(j) = v * cfg->sd_reset_m;
	}
};

using namespace Rcpp;

//' @title Prefetch MCMC algorithm
//' @param kernel_code The code for the kernel
//' @param plat_num    The platform to run on
//' @param dev_num     The device number to run on
//' @param dat         The non-choice data
//' @param choice      The vector of choices
//' @param config      A list of configuration items
//' @param pars        The initial list of directories
//' @param jump        The jump standard deviations
//' @param a           The assumed jump probability
//' @export prefetch_mcmc
// [[Rcpp::export]]
NumericMatrix prefetch_mcmc
(
	String kernel_code,
	NumericMatrix dat,
	IntegerVector choice,
	List config,
	NumericVector init,
	NumericVector jump,
	double a
)
{
	RNGScope scope;
	const int show = 0;


	// Number of rows in the data
	int nrows = config["nrows"];
	// Number of parameters
	int npar = config["npar"];
	// Number of iterations
	int draws = config["draws"];
	// Number of iterations
	int keep_every = config["keep_every"];

	keepiter kiter = {
		keep_every,
		draws,
		0,
		0,
		0,
	};

	NumericVector adj_bounds = config["adj_bounds"];

	// The name of the kernel
	std::string kernel_name = config["kernel_name"];
	// Are we adjusting the jump_sd or not?
	bool adj_jump = config["adjust"];
	// Fix a = 0.5 after this many iterations
	int afix = config["afix"];
	// Fix a = 0.5 after this many iterations
	const int show_sd = config["show_sd"];
	// Set the standard deviation of the parameters to their variance every
	// this many iterations
	NumericVector sdr  = config["sd_reset"];

	// The device number
	List dlist = config["dlist"];

	// Now actually begin initializing the OpenCL stuff
	// Get all platforms (drivers)
	OclHandler ocl(dlist, kernel_code);

	// Some pieces need to be carried arround, so let's save them in a struct
	conf cfg = {
		npar,
		ocl.totalwi,
		ocl.totalwi - 1,
		(int)sdr[0],
		sdr[1],
		(int)sdr[2],
		(int)sdr[3],
	};

	// Keep track of running average of the acceptance ratio
	ravg run_avg;
	run_avg.ratio = 0.0;
	run_avg.n     = 0;
	run_avg.N     = config["run_avg"];

	// Make an array of the nodes that will be used
	std::vector<node> nodes(cfg.POINTS1);

	// The path that was actually followed
	int path[3];


	// From here down is problem specific
	// How many buffers
	int n_buffers = 0;

	// The output vector
	n_buffers += 1;
	// The parameter vector
	n_buffers += 1;
	// The jump_sd vector
	n_buffers += 1;
	// The number of colums of the regular data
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
		// Add column for parameters
		buff[++j] = cl::Buffer(ocl.contexts[d], CL_MEM_READ_ONLY, sizeof(double) * cfg.NPARS * ocl.work_items[d]);
		// Add column for jump standard deviations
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


	// Set the array that will hold the likelihoods
	Dvec ll(&ocl, 1);
	Dvec par(&ocl, cfg.NPARS);

	// Initialize the parameter vector
	double *par_init = par.geti(0);
	for (int i = 0; i < cfg.NPARS; i++)
	{
		*par_init = init[i];
		par_init++;
	}

	// Set the numeric vector that will hold all the samples
	const int col_extra = 1;
	NumericMatrix samples(draws, (cfg.NPARS + col_extra));

	// This for for reporting
	int nj_avg[JAVG];
	for (int i = 0; i < JAVG ; i++)
	{
		nj_avg[i] = 0;
	}
	int avg_jump = 0;

	Rcout << "@@main: Staring iterations" << std::endl;

	// Keep track of the number of full iterations as well. May be useful as a diagnostic
	int iter = -1;

	double *v;
	double *p0, *p1;


	int skip_adj = -1;
	double display_ratio = 0.0;

	// And loop through the iterations
	while (kiter.row < draws)
	{
		// Incrememnt iterations for whenever it may be needed
		iter++;
		// Generate the tree of nodes
		gen_tree(show, a, nodes, &jump, &cfg);
		// Add the points to the par vector
		calc_points(nodes, par, &jump, &cfg);

		// Set the parameter and jump buffers
		for (int i = 0; i < ocl.ndev; i++)
		{
			v = par.getv(i);
			ocl.queues[i].enqueueWriteBuffer(buffers[i][1], CL_FALSE, 0, sizeof(double) * cfg.NPARS * ocl.work_items[i], v);
			ocl.queues[i].enqueueWriteBuffer(buffers[i][2], CL_FALSE, 0, sizeof(double) * cfg.NPARS * ocl.work_items[i], jump.begin());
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
		}

		// Kernel needs to have finished
		for (int i = 0; i < ocl.ndev; i++)
		{
			ocl.queues[i].finish();
		}

		// Calculate the real_path
		calc_path(nodes, ll, par, path, &run_avg, &cfg, &samples, kiter);

		// Get the jumber of jumps to calculate the running average
		nj_avg[iter % JAVG] = path[2];
		avg_jump = 0;
		for (int i = 0; i < JAVG ; i++)
		{
			avg_jump += nj_avg[i];
		}
		avg_jump = avg_jump / (double)JAVG;

		// Current node
		node *cn = &nodes[path[0]];

		// The node position for this node
		int xpos = (path[1] ? cn->X_j : cn->X_s) / cfg.NPARS;
		// Assign the final points to the beginning of the chain
		// for the next iteration
		p0 = par.geti(0);
		p1 = par.geti(xpos);
		for (int i = 0; i < cfg.NPARS; i++)
		{
			*p0 = *p1;
			p0++;
			p1++;
		}

		// Adjust 'a' if we've had at leas 50 steps
		if (run_avg.n == 0 && adj_jump)
		{
			if (run_avg.ratio > adj_bounds[1])
			{
				for (int jj = 0; jj < cfg.NPARS; jj++)
				{
					jump.at(jj) = jump.at(jj) * adj_bounds[3];
				}
			}
			if (run_avg.ratio < adj_bounds[0])
			{
				for (int jj = 0; jj < cfg.NPARS; jj++)
				{
					jump.at(jj) = jump.at(jj) * adj_bounds[2];
				}
			}
			if (iter < afix)
			{
				a = run_avg.ratio;
			}

			// Reset the ratio

			display_ratio = run_avg.ratio;
			run_avg.ratio = 0.0;

		}

		if (kiter.sd_reset &&
			kiter.row != skip_adj &&
			kiter.row >= cfg.sd_reset_start &&
			kiter.row <= cfg.sd_reset_stop
		)
		{
			Rcout << "\nAdjusting Jump SD\n" << std::endl;
			set_sd(&jump, &samples, &cfg, kiter.row);
			skip_adj = kiter.row;
		}

		kiter.sd_reset = 0;

		Rcout << "@@main: iter " << iter
		<< "  \ta:"             << a
		<< " \tsd[" << show_sd << "]: " << jump.at(show_sd)
		<< "  \tratio "       << (run_avg.n == 0 ? display_ratio : run_avg.ratio / run_avg.n)
		<< "  \tjumps "       << path[2]
		<< " \tavg_jmp "      << avg_jump
		<< " \tkiter.row "    << kiter.row
		<< " \tkiter.count "  << kiter.count
		<< std::endl;
	}

	return samples;
};
