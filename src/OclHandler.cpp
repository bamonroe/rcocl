#ifndef maindef
#include "main.hpp"
#endif

#include <unistd.h>

OclHandler::OclHandler(List &device_list, List &codeinfo)
{
  // The current platform
  List plist;
  // The vector of device numbers for this platform
  std::vector<int> dnum;
  // A struct to hold the info per-platform
  ocl_pairs pair;

  std::string kcode = codeinfo["code"];


  pairs = std::vector<ocl_pairs>(device_list.length());

  for (int i = 0; i < (int)device_list.length(); i++)
  {
    plist = device_list[i];
    // Get the platform number
    pair.pnum = plist["plat_num"];
    // Get the vector of devices
    pair.dnum.push_back(plist["dev_num"]);
    // Get the number of wokers for each device
    pair.work_items.push_back(plist["work_items"]);
    // Add to vector
    pairs[i] = pair;

    pair.dnum.clear();
    pair.work_items.clear();
  }

  // Add the kernel code to the sources
  sources.push_back({kcode.c_str(), kcode.length()});
  // Get all platforms (drivers)
  cl::Platform::get(&platforms);
  if (platforms.size() == 0)
  {
    Rcout <<" No platforms found. Check OpenCL installation!" << std::endl;
    exit(1);
  }

  // Initialize the all devs vector size
  // This is the vector of devices we're compiling for, not all that exist
  all_devs = std::vector<std::vector<cl::Device>>(pairs.size());
  // Initialize the total work items to 0
  totalwi = 0;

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
    // And create individual contexts with them
    int n, k, w;
    for (int j = 0; j < (int)pairs[i].dnum.size(); j++)
    {
      // Get the device number for this platform
      k = pairs[i].dnum[j];
      // Get the number of work items for this device
      w = pairs[i].work_items[j];
      // Add this to the device specific vector
      work_items.push_back(w);
      // And add to the total work item count
      totalwi += w;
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

      int build_code = programs[n].build();
      if (build_code != CL_SUCCESS)
      {
        Rcout << "Error building for platform " << i << " device " << k << std::endl;
        Rcout << "Error Code: " << build_code << std::endl;

        std::string buildlog = programs[n].getBuildInfo<CL_PROGRAM_BUILD_LOG>(*devices[n]);
        Rcout << buildlog << std::endl;
        exit(1);
      } else {
        Rcout << "Kernel built successfully." << std::endl;
        Rcout << "Build Log" << std::endl;
        std::string buildlog = programs[n].getBuildInfo<CL_PROGRAM_BUILD_LOG>(*devices[n]);
        Rcout << buildlog << std::endl;
      }

      // Save the compiled binary
      
      // First figure out how big the binary is for this device
      std::vector<unsigned long> binSizes = programs[n].getInfo<CL_PROGRAM_BINARY_SIZES>();
      // calculate the total number of bytes...
      uint total_bytes = std::accumulate(binSizes.begin(), binSizes.end(), 0);

      Rcout << "total bytes: " << total_bytes << std::endl;
      // And make a char vector of the size of the total bytes
      std::vector<char> binData (total_bytes);
      // Make a vector pointing to these bytes
      std::vector<char*> binaries;

      // get the pointer to the first element of the binData
      char* binChunk = &binData[0];

      for (uint i = 0; i < binSizes.size(); i++) {
        binaries.push_back(binChunk);
        binChunk += binSizes[i];
      }

      programs[n].getInfo(CL_PROGRAM_BINARIES, &binaries[0]);

      std::ofstream binaryfile("kernels.bin");

      if(!binaryfile.good()) std::runtime_error("Failed to open kernels.bin for reading");
      for (size_t i = 0; i < binaries.size(); ++i) {
        binaryfile.write(binaries[i], binSizes[i]);
      }

      // Done making binaries

      // Make the queue for this device
      queues.push_back(
        cl::CommandQueue(contexts[n], *devices[n])
      );
    }
  }

  // Wrapping up
  // How many devices do we have?
  ndev = devices.size();
  // Make the vector of kernsl
  kernels = std::vector<cl::Kernel>(ndev);
}

void OclHandler::finish()
{
  for (int i = 0; i < this->ndev; i++)
  {
    this->queues[i].finish();
  }
}

void OclHandler::run_kernel(std::string kernel_name)
{

  std::vector<std::string> named_args {
    "post",
    "par",
    "rng",
    "aux_mean",
    "aux_invcov",
    "aux_chol",
    "aux_logdet",
    "accepts",
    "batches",
    "sampling_type"
  };

  int arg_index = 0;
  int buf_index = 0;

  // Loop through all the devices
  for (int device = 0; device < this->ndev; device++)
  {
    // Run the kernel
    this->kernels[device] = cl::Kernel(this->programs[device], kernel_name.c_str());

    arg_index = 0;
    // Add the named arguments
    for (std::string name : named_args) {
      buf_index = this->named_buffers[name];
      this->kernels[device].setArg(arg_index, buffers[device][buf_index]);
      arg_index++;
    }

    // Add the unnamed arguments - only for the main kernel
    for (int j = 0; j < (int)this->unnamed_buffers.size(); j++) {
      buf_index = unnamed_buffers[j];
      this->kernels[device].setArg(arg_index, buffers[device][buf_index]);
      arg_index++;
    }

    this->queues[device].enqueueNDRangeKernel(this->kernels[device],
                                         cl::NullRange,
                                         cl::NDRange(this->work_items[device]),
                                         cl::NullRange);
  }
}

void OclHandler::run_mean(bconf &cfg)
{

  std::string kernel_name = "calc_mean";

  std::vector<std::string> named_args {
    "par",
    "aux_mean",
    "accepts",
    "parinfo",
  };

  int arg_index = 0;
  int buf_index = 0;

  // Loop through all the devices
  for (int device = 0; device < this->ndev; device++)
  {
    // Run the kernel
    this->kernels[device] = cl::Kernel(this->programs[device], kernel_name.c_str());

    arg_index = 0;
    // Add the named arguments
    for (std::string name : named_args) {
      buf_index = this->named_buffers[name];
      this->kernels[device].setArg(arg_index, buffers[device][buf_index]);
      arg_index++;
    }

    // Set the number of chains specific to this device so that the loop doesn't overrun
    this->kernels[device].setArg(arg_index, this->work_items[device]);
    arg_index++;

    this->queues[device].enqueueNDRangeKernel(this->kernels[device],
                                         cl::NullRange,
                                         cl::NDRange(cfg.NPARS),
                                         cl::NullRange);
  }
}

void OclHandler::run_cov(bconf &cfg)
{

  std::string kernel_name = "calc_cov";

  std::vector<std::string> named_args {
    "par",
    "aux_invcov",
    "batches",
    "parinfo",
  };

  int arg_index = 0;
  int buf_index = 0;

  // Loop through all the devices
  for (int device = 0; device < this->ndev; device++)
  {
    // Run the kernel
    this->kernels[device] = cl::Kernel(this->programs[device], kernel_name.c_str());

    arg_index = 0;
    // Add the named arguments
    for (std::string name : named_args) {
      buf_index = this->named_buffers[name];
      this->kernels[device].setArg(arg_index, buffers[device][buf_index]);
      arg_index++;
    }

    // Set the number of chains specific to this device so that the loop doesn't overrun
    this->kernels[device].setArg(arg_index, this->work_items[device]);
    arg_index++;

    this->queues[device].enqueueNDRangeKernel(this->kernels[device],
                                         cl::NullRange,
                                         cl::NDRange(cfg.TOTAL_BATCHES),
                                         cl::NullRange);
  }
}

int OclHandler::bnum()
{
  return(this->buffers[0].size());
}

int OclHandler::bi()
{
  return(bnum() - 1);
}
