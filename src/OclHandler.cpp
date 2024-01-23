#ifndef maindef
#include "main.hpp"
#endif

#include <unistd.h>
#include <string>

OclHandler::OclHandler(List &device_list, List &codeinfo)
{
  // This is the acutal code
  std::string kcode = codeinfo["code"];
  // This is the md5sum of the code
  std::string code_md5 = codeinfo["md5"];

  // Add the kernel code to the sources
  sources.push_back({kcode.c_str(), kcode.length()});

  // Get all available platforms (drivers)
  cl::Platform::get(&all_platforms);
  if (all_platforms.size() == 0)
  {
    Rcout <<" No platforms found. Check OpenCL installation!" << std::endl;
    exit(1);
  }

  // This vector will hold all the devices on a given platform
  std::vector<cl::Device> plat_dev;
  // Initialize the total work items to 0
  totalwi = 0;

  // The current platform
  List plat_list;

  for (uint index = 0; index < device_list.length(); index++) {

    // This is the list for the platform-device pair
    plat_list = device_list[index];

    uint plat_num   = plat_list["plat_num"];
    uint device_num = plat_list["dev_num"];
    uint chains     = plat_list["work_items"];
   
    // Add this to the device specific vector
    work_items.push_back(chains);
    // And add to the total work item count
    totalwi += chains;

    // Get all the devices for this platform
    all_platforms[plat_num].getDevices(CL_DEVICE_TYPE_ALL, &plat_dev);

    // Every device passed as this list should exist, it's an error if it doesn't
    if ((plat_dev.size() + 1) < device_num)
    {
      Rcout << "Device "
        << device_num
        << " is not available on platform: "
        << plat_num
        << ". Check OpenCL installation!"
        << std::endl;
      exit(1);
    }
    // Keep track of the device that we care about
    devices.push_back(plat_dev[device_num]);

    // The context for this device
    contexts.push_back(
      cl::Context(devices[index])
    );

    // Make the progam object
    programs.push_back(
      cl::Program(
        contexts[index],
        sources)
    );

    // Actually build the program
    int build_code = programs[index].build();
    // Check that it worked, and print the build log
    if (build_code != CL_SUCCESS)
    {
      Rcout << "Error building for platform " << plat_num << " device " << device_num << std::endl;
      Rcout << "Error Code: " << build_code << std::endl;

      std::string buildlog = programs[index].getBuildInfo<CL_PROGRAM_BUILD_LOG>(devices[index]);
      Rcout << buildlog << std::endl;
      exit(1);
    } else {
      Rcout << "Kernel built successfully." << std::endl;
      Rcout << "Build Log" << std::endl;
      std::string buildlog = programs[index].getBuildInfo<CL_PROGRAM_BUILD_LOG>(devices[index]);
      Rcout << buildlog << std::endl;
    }

    // Save the compiled binary

    // First figure out how big the binary is for this device
    std::vector<unsigned long> binSizes = programs[index].getInfo<CL_PROGRAM_BINARY_SIZES>();
    // calculate the total number of bytes...
    uint total_bytes = std::accumulate(binSizes.begin(), binSizes.end(), 0);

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

    programs[index].getInfo(CL_PROGRAM_BINARIES, &binaries[0]);

    std::string filename = code_md5 + "_" + std::to_string(plat_num) + "_" + toString(device_num) + ".bin";
    std::ofstream binaryfile(filename);

    if(!binaryfile.good()) std::runtime_error("Failed to open kernels.bin for reading");
    for (size_t i = 0; i < binaries.size(); ++i) {
      binaryfile.write(binaries[i], binSizes[i]);
    }

    // Done making binaries

    // Make the queue for this device
    queues.push_back(
      cl::CommandQueue(contexts[index], devices[index])
    );
    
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
