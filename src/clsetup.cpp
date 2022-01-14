#include <Rcpp.h>
#include <CL/opencl.hpp>
#include "main.hpp"

#define __CL_ENABLE_EXCEPTIONS

using namespace Rcpp;

void devlist(const List &dev, clstuff &ocl)
{
	// The current platform
	List plat;
	// The platform number
	int pnum;
	// The vector of device numbers for this platform
	std::vector<int> dnum;
	// A struct to hold the info per-platform
	ocl_pairs pairs;

	for (int i = 0; i < (int)dev.length(); i++)
	{
		plat = dev[i];
		// Get the platform number
		pairs.pnum = plat["plat_num"];
		// Get the vector of devices
		pairs.dnum.push_back(plat["dev_num"]);
		// Save this Platform / devices pair in the clstuff struct
		ocl.pairs.push_back(pairs);
	}

};

void ocl_init(List &dev, clstuff &ocl, String &code)
{
	// Save the devlist in the ocl struct
	devlist(dev, ocl);

	// Add the kernel code to the sources
	std::string kcode = code.get_cstring();
    ocl.sources.push_back({kcode.c_str(), kcode.length()});


	// Get all platforms (drivers)
	std::vector<cl::Platform> all_platforms;
	cl::Platform::get(&ocl.platforms);

	if (ocl.platforms.size() == 0)
	{
		Rcout <<" No platforms found. Check OpenCL installation!" << std::endl;
		exit(1);
	}

	// Loop through all the Device pairs
	for (int i = 0; i < (int)ocl.pairs.size(); i++)
	{
		// Pointer to the i'th platform we care about
		cl::Platform *plat = &ocl.platforms[ocl.pairs[i].pnum];
		plat->getDevices(CL_DEVICE_TYPE_ALL, &ocl.all_devs[i]);

		// Every device passed as this list should exist, it's an error if it doesn't
		if (ocl.all_devs[i].size() == 0)
		{
			Rcout << "No devices found for platform "
			<< ocl.pairs[i].pnum
			<< ". Check OpenCL installation!"
			<< std::endl;
			exit(1);
		}

		// Get the pointers to the devices we'll actually use
		// And creat individual contexts with them
		int n = 0;
		for (int j = 0; j < (int)ocl.pairs[i].dnum.size(); j++)
		{
			int k = ocl.pairs[i].dnum[j];
			// Hanging on to the pointers
			ocl.devices.push_back(&ocl.all_devs[i][k]);
			// How big is this list now?
			n = ocl.devices.size() - 1;
			// The individual contexts
			ocl.contexts.push_back(
				cl::Context({ocl.all_devs[i][k]})
			);

			// Compile the program
			ocl.programs.push_back(
				cl::Program(
					ocl.contexts[n],
					ocl.sources)
			);


			if (ocl.programs[n].build() != CL_SUCCESS)
			{
				Rcout << "Error building for platform " << i << " device " << k << std::endl;
				exit(1);
			}

		}

	}

};
