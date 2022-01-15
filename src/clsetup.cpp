#include <Rcpp.h>
#include <CL/opencl.hpp>

#define __CL_ENABLE_EXCEPTIONS

using namespace Rcpp;

struct ocl_pairs
{
	int pnum;
	std::vector<int> dnum;
	std::vector<int> work_items;
};

class OclHandler {

private:
	std::vector<ocl_pairs>               pairs;
	std::vector<cl::Platform>            platforms;
	std::vector<std::vector<cl::Device>> all_devs;
	std::vector<cl::Device*>             devices;
	cl::Program::Sources                 sources;
	std::vector<cl::Program>             programs;
	std::vector<std::vector<cl::Buffer>> buffers;

public:
	std::vector<cl::Context>             contexts;
	std::vector<cl::CommandQueue>        queues;
	int                                  ndev;
	std::vector<int>                     work_items;
	OclHandler(List &dev, String &code)
	{
		// The current platform
		List plat;
		// The platform number
		int pnum;
		// The vector of device numbers for this platform
		std::vector<int> dnum;
		// A struct to hold the info per-platform
		ocl_pairs pair;
		for (int i = 0; i < (int)dev.length(); i++)
		{
			plat = dev[i];
			// Get the platform number
			pair.pnum = plat["plat_num"];
			// Get the vector of devices
			pair.dnum.push_back(plat["dev_num"]);
			// Get the number of wokers for each device
			pair.dnum.push_back(plat["work_items"]);
			// Add to vector
			pairs.push_back(pair);
		}
		// Add the kernel code to the sources
		std::string kcode = code.get_cstring();
		sources.push_back({kcode.c_str(), kcode.length()});
		// Get all platforms (drivers)
		std::vector<cl::Platform> all_platforms;
		cl::Platform::get(&platforms);
		if (platforms.size() == 0)
		{
			Rcout <<" No platforms found. Check OpenCL installation!" << std::endl;
			exit(1);
		}
		// Loop through all the Device pairs
		for (int i = 0; i < (int)pairs.size(); i++)
		{
			// Pointer to the i'th platform we care about
			cl::Platform *plat = &platforms[pairs[i].pnum];
			plat->getDevices(CL_DEVICE_TYPE_ALL, &all_devs[i]);
			// Every device passed as this list should exist, it's an error if it doesn't
			if (all_devs[i].size() == 0)
			{
				Rcout << "No devices found for platform "
				<< pairs[i].pnum
				<< ". Check OpenCL installation!"
				<< std::endl;
				exit(1);
			}
			// Get the pointers to the devices we'll actually use
			// And creat individual contexts with them
			int n, k, w;
			for (int j = 0; j < (int)pairs[i].dnum.size(); j++)
			{
				// Get the device number for this platform
				k = pairs[i].dnum[j];
				// Get the number of work items for this device
				w = pairs[i].work_items[j];
				work_items.push_back(w);
				// Hanging on to the pointers
				devices.push_back(&all_devs[i][k]);
				// How big is this list now?
				n = devices.size() - 1;
				// The individual contexts
				contexts.push_back(
					cl::Context({*devices[n]})
				);
				// Compile the program
				programs.push_back(
					cl::Program(
						contexts[n],
						sources)
				);
				if (programs[n].build() != CL_SUCCESS)
				{
					Rcout << "Error building for platform " << i << " device " << k << std::endl;
					exit(1);
				}
				// Make the queue for this device
				queues.push_back(
					cl::CommandQueue(contexts[n], *devices[n])
				);
			}
		}
		// Wrapping up
		// How many devices do we have?
		ndev = devices.size();
	}
};
