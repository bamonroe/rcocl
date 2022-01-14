#include <Rcpp.h>
#include <CL/opencl.hpp>
#include "main.hpp"

#define JAVG 50
#define __CL_ENABLE_EXCEPTIONS

void set_sd(NumericVector *jump, NumericMatrix *par, conf *cfg, int iter) {
	double m, s, v;

	for (int j = 0; j < cfg->NPARS; j++)
	{
		m = 0;
		s = 0;
		v = 0;
		for (int i = 0; i < cfg->sd_reset_i; i++)
		{
			v = par->at(iter - cfg->sd_reset_i + i, j + 2);
			m += v;
			s += v * v;
		}

		// E(X)^2
		m = m / (double)cfg->sd_reset_i;
		m = m * m;

		// E(X^2)
		s = s / (double)cfg->sd_reset_i;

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
	NumericVector par,
	NumericVector jump,
	double a
)
{
	RNGScope scope;
	int dbug = 1;
	const int show = 0;

	// Number of rows in the data
	int nrows = config["nrows"];
	// Number of workers
	int work_items = config["work_items"];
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
	};

	// The name of the kernel
	std::string kernel_name = config["kernel_name"];
	// Are we adjusting the jump_sd or not?
	bool adj_jump = config["adjust"];
	// Fix a = 0.5 after this many iterations
	int afix = config["afix"];
	// Set the standard deviation of the parameters to their variance every
	// this many iterations
	NumericVector sdr  = config["sd_reset"];
	// The platform number
	int plat_num = config["plat_num"];
	// The device number
	int dev_num = config["dev_num"];

	// The device number
	List dlist = config["dlist"];


	// Some pieces need to be carried arround, so let's save them in a struct
	conf cfg = {
		npar,
		work_items,
		work_items - 1,
		(int)sdr[0],
		sdr[1],
	};

	// Keep track of running average of the acceptance ratio
	ravg run_avg;
	run_avg.ratio = 0.0;
	run_avg.n     = 0;

	// Make an array of the nodes that will be used
	std::vector<node> nodes(cfg.POINTS1);

	// Initialize all the elements
	for (int i = 0; i < cfg.POINTS1; i++)
	{
		nodes[i].id         = i;
		nodes[i].s_point    = 1;
		nodes[i].j_point    = 1;
		nodes[i].parent     = -1;
		nodes[i].parent_sj  = 0;
		nodes[i].child_s    = -1;
		nodes[i].child_j    = -1;
		nodes[i].stay       = 1.0 - a;
		nodes[i].jump       = a;
		nodes[i].X_s        = bi(0, 0, &cfg);
		nodes[i].X_j        = bi(1, 0, &cfg);
	}
	// The path that was actually followed
	int path[3];



	// Now actually begin initializing the OpenCL stuff
	// Get all platforms (drivers)
	clstuff ocl;
	ocl_init(dlist, ocl);

	std::vector<cl::Platform> all_platforms;
	cl::Platform::get(&all_platforms);

	if (all_platforms.size() == 0)
	{
		Rcout <<" No platforms found. Check OpenCL installation!" << std::endl;
		exit(1);
	}

	cl::Platform default_platform = all_platforms[plat_num];
	Rcout << "Using platform: "<< default_platform.getInfo<CL_PLATFORM_NAME>() << std::endl;

	//  Get default device (CPUs, GPUs) of the default platform
	std::vector<cl::Device> all_devices;
	default_platform.getDevices(CL_DEVICE_TYPE_ALL, &all_devices);
	if (all_devices.size() == 0)
	{
		Rcout <<" No devices found. Check OpenCL installation!" << std::endl;
		exit(1);
	}

	// uUe device[1] because that's a GPU; device[0] is the CPU
	cl::Device default_device = all_devices[dev_num];
	Rcout << "Using device: "<< default_device.getInfo<CL_DEVICE_NAME>() <<"\n";


	// A context is like a "runtime link" to the device and platform;
	// i.e. communication is possible
	cl::Context context({default_device});

	// create the program that we want to execute on the device
	cl::Program::Sources sources;

	// Add the kernel code to the sources
	std::string _k = kernel_code.get_cstring();
    sources.push_back({_k.c_str(), _k.length()});

	// Need to have a program built in the context
	cl::Program program(context, sources);
	if (program.build({default_device}) != CL_SUCCESS)
	{
		Rcout << "Error building: " << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(default_device) << std::endl;
		exit(1);
	}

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
	std::vector<cl::Buffer> buffers(n_buffers);

	// Initialize the buffers, j will keep track of the full index
	int j = -1;

	// Add the likelihood column (results / output vector)
	buffers[++j] = cl::Buffer(context, CL_MEM_WRITE_ONLY, sizeof(double) * work_items);
	// Add column for parameters
	buffers[++j] = cl::Buffer(context, CL_MEM_READ_ONLY, sizeof(double) * cfg.NPARS * work_items);
	// Add column for jump standard deviations
	buffers[++j] = cl::Buffer(context, CL_MEM_READ_ONLY, sizeof(double) * cfg.NPARS * work_items);
	// Add the Dat vectors
	for (int i = 0; i < dat.ncol(); i++)
	{
		buffers[++j] = cl::Buffer(context, CL_MEM_READ_ONLY, sizeof(double) * nrows);
	}
	// Add the choice column
	buffers[++j] = cl::Buffer(context, CL_MEM_READ_ONLY, sizeof(int) * nrows);

	// Create a queue (a queue of commands that the GPU will execute)
	cl::CommandQueue queue(context, default_device);


	// Copy over some of the data
	// The regular data
	for (int i = 0; i < dat.ncol() ; i++)
	{
		j = i + 3;
		queue.enqueueWriteBuffer(buffers[j], CL_FALSE, 0, sizeof(double) * nrows, dat.column(i).begin());
	}
	// The choice data
	queue.enqueueWriteBuffer(buffers[++j], CL_FALSE, 0, sizeof(int) * nrows, choice.begin());

	// Set the array that will hold the likelihoods
	double ll[work_items];
	// Set the numeric vector that will hold all the samples
	const int col_extra = 1;
	NumericMatrix samples(draws, (cfg.NPARS + col_extra));

	int nj_avg[JAVG];
	for (int i = 0; i < JAVG ; i++)
	{
		nj_avg[i] = 0;
	}
	int avg_jump = 0;

	// The adjust jump bounds
	double adj_bounds[2] = {
		(3.0 / (double)cfg.POINTS),
		(5.0 / (double)cfg.POINTS)
	};

	Rcout << "@@main: Staring iterations" << std::endl;

	// Keep track of the number of draws that have been completed.
	int draws_completed = 0;
	// Keep track of the number of full iterations as well. May be useful as a diagnostic
	int iter = -1;
	// And loop through the iterations
	while (kiter.row < draws)
	{
		dbug = 0;
		// Incrememnt iterations for whenever it may be needed
		iter++;
		// Everything up to here needs to have finished
		queue.finish();
		// Generate the tree of nodes
		gen_tree(show, a, nodes, &jump, &cfg);
		// Add the points to the par vector
		calc_points(nodes, &par, &jump, &cfg);

		if (show)
		{
			Rcout << "\npar:" << std::endl;
			for (int i = 0; i < cfg.POINTS ; i++)
			{
				Rcout << "i: " << i << std::endl;
				for (int j = 0; j < cfg.NPARS ; j++)
				{
					Rcout << "j: " << j << "\t" << par[i * cfg.NPARS + j] << std::endl;
				}
				Rcout << std::endl;
			}
		}

		// Set the parameter and jump buffers
		queue.enqueueWriteBuffer(buffers[1], CL_TRUE, 0, sizeof(double) * cfg.NPARS * work_items, par.begin());
		queue.enqueueWriteBuffer(buffers[2], CL_TRUE, 0, sizeof(double) * cfg.NPARS * work_items, jump.begin());

		// Everything needs to have been written to the GPU before the kernel is run.
		queue.finish();

		// Run the kernel
		cl::Kernel kern = cl::Kernel(program, kernel_name.c_str());
		for (int i = 0; i < buffers.size() ; i++)
		{
			kern.setArg(i, buffers[i]);
		}
		queue.enqueueNDRangeKernel(kern,
			cl::NullRange,
			cl::NDRange(work_items),
			cl::NullRange);

		// Kernel needs to have finished
		queue.finish();

		// Read result from GPU to here - blocking
		queue.enqueueReadBuffer(buffers[0], CL_TRUE, 0, sizeof(double)* work_items, ll);

		// Calculate the real_path
		calc_path(nodes, ll, path, &par, &run_avg, &cfg, &samples, kiter);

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

		// The buffer position for this node
		int xpos = path[1] ? cn->X_j : cn->X_s;
		// Assign the final points to the beginning of the chain
		// for the next iteration
		for (int i = 0; i < cfg.NPARS; i++)
		{
			par[i] = par[xpos + i];
		}

		// Adjust 'a' if we've had at leas 50 steps
		if (run_avg.n == 0 && adj_jump)
		{
			if (run_avg.ratio > adj_bounds[1])
			{
				for (int jj = 0; jj < cfg.NPARS; jj++)
				{
					jump.at(jj) = jump.at(jj) * 1.037139;
				}
			}
			if (run_avg.ratio < adj_bounds[0])
			{
				for (int jj = 0; jj < cfg.NPARS; jj++)
				{
					jump.at(jj) = jump.at(jj) * .96319;
				}
			}
			if (iter < afix)
			{
				a = run_avg.ratio;
			}
		}

		// This is to remove what I suspect might be an over-estimation of variance
		if (iter >= afix)
		{
			a = 0.5;
			adj_bounds[0] = 0.1;
			adj_bounds[1] = 0.4;
		}

		if (kiter.row % cfg.sd_reset_i == 0 && iter > 0)
		{
			set_sd(&jump, &samples, &cfg, kiter.row);
		}

		Rcout << "@@main: iter " << iter
		<< "\ta:"             << a
		<< " \tsd[0]: "       << jump.at(0)
		<< "  \tratio "       << (run_avg.n == 0 ? run_avg.ratio : run_avg.ratio / run_avg.n)
		<< "  \tjumps "       << path[2]
		<< " \tavg_jmp "      << avg_jump
		<< " \tkiter.row "    << kiter.row
		<< " \tkiter.count "  << kiter.count
		<< std::endl;
	}

	return samples;
};
