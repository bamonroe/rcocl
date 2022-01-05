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
int workers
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
	std::string k = kernel_code.get_cstring();
	std::string kernel_code2 =
	"   void kernel simple_add(global const int* A, global const int* B, global int* C, "
	"                          global const int* N) {"
	"       int ID, Nthreads, n, ratio, start, stop;"
	""
	"       ID = get_global_id(0);"
	"       Nthreads = get_global_size(0);"
	"       n = N[0];"
	""
	"       ratio = (n / Nthreads);"  // number of elements for each thread
	"       start = ratio * ID;"
	"       stop  = ratio * (ID + 1);"
	""
	"       for (int i=start; i<stop; i++)"
	"           C[i] = A[i] + B[i];"
	"   }";
    sources.push_back({kernel_code2.c_str(), kernel_code2.length()});

	// Need to have a program built in the context
	cl::Program program(context, sources);
	if (program.build({default_device}) != CL_SUCCESS) 
	{
		Rcout << "Error building: " << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(default_device) << std::endl;
		exit(1);
	}

	// apparently OpenCL only likes arrays ...
	// N holds the number of elements in the vectors we want to add
	int N[1] = {n};

	// create buffers on device (allocate space on GPU)
	cl::Buffer buffer_A(context, CL_MEM_READ_WRITE, sizeof(int) * n);
	cl::Buffer buffer_B(context, CL_MEM_READ_WRITE, sizeof(int) * n);
	cl::Buffer buffer_C(context, CL_MEM_READ_WRITE, sizeof(int) * n);
	cl::Buffer buffer_N(context, CL_MEM_READ_ONLY,  sizeof(int));

	// create things on here (CPU)
	int A[n], B[n];
	for (int i = 0; i < n; i++)
	{
		A[i] = 3;
		B[i] = n - i - 1;
	}
	// create a queue (a queue of commands that the GPU will execute)
	cl::CommandQueue queue(context, default_device);

	// push write commands to queue
	queue.enqueueWriteBuffer(buffer_A, CL_TRUE, 0, sizeof(int)*n, A);
	queue.enqueueWriteBuffer(buffer_B, CL_TRUE, 0, sizeof(int)*n, B);
	queue.enqueueWriteBuffer(buffer_N, CL_TRUE, 0, sizeof(int),   N);

	// Run the kernel
	cl::Kernel simple_add = cl::Kernel(program, "simple_add");
	simple_add.setArg(0, buffer_A);
	simple_add.setArg(1, buffer_B);
	simple_add.setArg(2, buffer_C);
	simple_add.setArg(3, buffer_N);

	queue.enqueueNDRangeKernel(simple_add,
		cl::NullRange,
		cl::NDRange(workers),
		cl::NullRange);

	int result[n];

    // read result from GPU to here
    queue.enqueueReadBuffer(buffer_C, CL_TRUE, 0, sizeof(int)*n, result);

	queue.finish();
	NumericVector out(result, &result[n]);

	return out;
};
