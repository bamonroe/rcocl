#include <Rcpp.h>
#include <CL/opencl.hpp>
#include "main.hpp"

#define __CL_ENABLE_EXCEPTIONS 

using namespace Rcpp;

// Get index for the buffer from the node id and parameter number
int bi(int nid, int i, const conf *cfg)
{
	return nid * cfg->NPARS + i;
};

//' @title Prefetch MCMC algorithm
//' @param kernel_code The code for the kernel
//' @param plat_num    The platform to run on
//' @param dev_num     The device number to run on
//' @param dat         The non-choice data
//' @param choice      The vector of choices
//' @param config      A list of configuration items
//' @param pars        The initial list of directories
//' @param jump        The jump standard deviations
//' @export prefetch_mcmc
// [[Rcpp::export]]
NumericVector prefetch_mcmc
(
	String kernel_code,
	int plat_num,
	int dev_num,
	NumericMatrix dat,
	IntegerVector choice,
	List config,
	NumericVector par,
	NumericVector jump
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
	int iterations = config["iterations"];
	// Number of iterations
	std::string kernel_name = config["kernel_name"];

	// Some pieces need to be carried arround, so let's save them in a struct
	conf cfg = {
		npar,
		work_items,
		work_items - 1,
	};

	// The probability of an accept
	double a;
	// Default to this
	a = 0.5;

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
	int path[2];






	// Now actually begin initializing the OpenCL stuff
	
	
	// Get all platforms (drivers)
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
		j = i + 2;
		queue.enqueueWriteBuffer(buffers[j], CL_FALSE, 0, sizeof(double) * nrows, dat.column(i).begin());
	}
	// The choice data
	queue.enqueueWriteBuffer(buffers[++j], CL_FALSE, 0, sizeof(int) * nrows, choice);

	// Set the array that will hold the likelihoods
	double ll[work_items];
	// Set the numeric vector that will hold all the samples
	NumericVector samples((cfg.NPARS + 1) * iterations);

	// And loop through the iterations
	for (int iter = 0; iter < iterations ; iter++) {

		Rcout << "@@main: iter" << iter << std::endl;
		// These both need to have finished
		queue.finish();

		//Rcout << "\npar:" << std::endl;
		//for (int i = 0; i < cfg.POINTS ; i++)
		//{
		//	Rcout << "i: " << i << std::endl;
		//	for (int j = 0; j < cfg.NPARS ; j++)
		//	{
		//		Rcout << "j: " << j << "\t" << par[i * cfg.NPARS + j] << std::endl;
		//	}
		//	Rcout << std::endl;
		//}

		// Generate the tree of nodes
		gen_tree(show, a, &par, nodes, &jump, &cfg);

		// Set the parameter and jump buffers 
		queue.enqueueWriteBuffer(buffers[1], CL_FALSE, 0, sizeof(double) * cfg.NPARS * work_items, par.begin());
		queue.enqueueWriteBuffer(buffers[2], CL_FALSE, 0, sizeof(double) * cfg.NPARS * work_items, jump.begin());

		// These both need to have finished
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
		calc_path(nodes, ll, path, &a, &cfg);

		// Current and parent nodes
		node *cn = &nodes[path[0]];
		node *pn = &nodes[cn->parent];

		// The buffer position for this node
		int xpos = path[1] ? cn->X_j : cn->X_s;

		// Save the posterior likelihood
		samples[iter * (cfg.NPARS + 1)] = ll[path[0]];

		int j;
		for (int i = 1; i < (cfg.NPARS + 1); i++)
		{
			j = i - 1;
			// Assign the final points to the beginning of the chain
			// for the next iteration
			par[j]           = par[xpos + j];
			// Save these points as the sample as well
			samples[(iter * (cfg.NPARS + 1)) + i] = par[xpos + j];
		}

	}

	// We're done
	NumericVector out(ll, &ll[work_items]);

	return out;
};
