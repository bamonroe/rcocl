#include <Rcpp.h>
#include <CL/opencl.hpp>

#define n 20

using namespace Rcpp;

//' @param kernel_code The code for the kernel
//' @param plat_num    The platform to run on
//' @param dev_num     The device number to run on
//' @param workers     the number of jobs to enqueue
//' @export testfun
// [[Rcpp::export]]
NumericVector testfun
(
String kernel_code,
int plat_num,
int dev_num,
NumericMatrix dat,
IntegerVector choice,
int dat_n,
List config
)
{
	int dbug = 0;

   //get all platforms (drivers)
	std::vector<cl::Platform> all_platforms;
	cl::Platform::get(&all_platforms);

	if (all_platforms.size() == 0)
	{
		Rcout <<" No platforms found. Check OpenCL installation!" << std::endl;
		exit(1);
	}

	cl::Platform default_platform = all_platforms[plat_num];
	Rcout << "Using platform: "<< default_platform.getInfo<CL_PLATFORM_NAME>() << std::endl;

	// get default device (CPUs, GPUs) of the default platform
	std::vector<cl::Device> all_devices;
	default_platform.getDevices(CL_DEVICE_TYPE_ALL, &all_devices);
	if (all_devices.size() == 0)
	{
		Rcout <<" No devices found. Check OpenCL installation!" << std::endl;
		exit(1);
	}

	// use device[1] because that's a GPU; device[0] is the CPU
	cl::Device default_device = all_devices[dev_num];

	Rcout << "Using device: "<< default_device.getInfo<CL_DEVICE_NAME>() <<"\n";

	// a context is like a "runtime link" to the device and platform;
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
	// The number of colums of the regular data
	n_buffers += dat.ncol();
	// We also have a separate integer choice vector
	n_buffers += 1;

	// Declare the array of buffers
	cl::Buffer buffers[n_buffers];

	// Initialize the buffers, j will keep track of the full index
	int j = 0;
	
	// Add the likelihood column (results / output vector)
	buffers[++j] = cl::Buffer(context, CL_MEM_WRITE_ONLY, sizeof(double) * dat_n);
	// Add column for parameters 
	buffers[++j] = cl::Buffer(context, CL_MEM_READ_ONLY, sizeof(double) * dat_n);
	// Add the Dat vectors
	for (int i = 0; i < dat.ncol(); i++) {
		buffers[++j] = cl::Buffer(context, CL_MEM_READ_ONLY, sizeof(double) * dat_n);
	}
	// Add the choice column
	buffers[++j] = cl::Buffer(context, CL_MEM_READ_ONLY, sizeof(int) * dat_n);

	// Create a queue (a queue of commands that the GPU will execute)
	cl::CommandQueue queue(context, default_device);

	// Number of rows in the data
	int nrows = config["nrows"];
	// Number of workers
	int workers = config["workers"];
	// Number of parameters
	int npar = config["npar"];
	// Number of iterations
	int iterations = config["iterations"];

	// Set the two arrays that will be continuously modified
	double ll[workers];
	double par[workers * npar];

	// Likelihood buffer
	queue.enqueueWriteBuffer(buffers[0], CL_TRUE, 0, sizeof(double) * workers, ll);
	// The regular data
	for (int i = 0; i < dat.ncol() ; i++) {
		j = i + 2;
		queue.enqueueWriteBuffer(buffers[j], CL_TRUE, 0, sizeof(double) * nrows, dat.column(i).begin());
	}
	// The choice data
	queue.enqueueWriteBuffer(buffers[++j], CL_TRUE, 0, sizeof(int) * nrows, choice);
	queue.finish();

	for (int iter = 0; iter < iterations ; iter++) {
		// Set the parameter buffer and go
		queue.enqueueWriteBuffer(buffers[1], CL_TRUE, 0, sizeof(double) * workers * npar, par);

		// Run the kernel
		cl::Kernel simple_add = cl::Kernel(program, "simple_add");
		for (int i = 0; i < j ; i++) {
			simple_add.setArg(i, buffers[i]);
		}

		queue.enqueueNDRangeKernel(simple_add,
			cl::NullRange,
			cl::NDRange(workers),
			cl::NullRange);

		// read result from GPU to here
		queue.enqueueReadBuffer(buffers[0], CL_TRUE, 0, sizeof(double)*n, ll);

		// Do something with ll now
		// Do something with par now
		
	}

	// We're done
	NumericVector out(ll, &ll[workers]);

	return out;
};
