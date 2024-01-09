// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <CL/opencl.hpp>
#include <unistd.h>

using namespace Rcpp;

typedef std::vector<cl::Device> DevVec;

struct DeviceInfo {
  std::string name;
  std::string type;

};

struct PlatformInfo {
  std::string name;
  std::string version;
  std::string vendor;
  int ndevices;
};

//' @title Get info about OpenCL Platforms and devices
//' @export clinfo
// [[Rcpp::export]]
void clinfo() {
  // Error code
  cl_int err;
  // Collect the platforms
  std::vector<cl::Platform> platforms;
  std::vector<DevVec> devices;
  // Collect the platforms
  err = cl::Platform::get(&platforms);
  // How many?
  Rcout << "Number of Platforms: " << platforms.size() << std::endl << std::endl;

  std::vector<PlatformInfo> pinfo_vec;

  for (int i = 0; i < platforms.size(); i++) {

    // Get the Devices
    DevVec dvec;
    platforms[i].getDevices(CL_DEVICE_TYPE_ALL, &dvec);
    devices.push_back(dvec);

    PlatformInfo pinfo;
    platforms[i].getInfo((cl_platform_info)CL_PLATFORM_NAME,    &pinfo.name);
    platforms[i].getInfo((cl_platform_info)CL_PLATFORM_VERSION, &pinfo.version);
    platforms[i].getInfo((cl_platform_info)CL_PLATFORM_VENDOR,  &pinfo.vendor);
    platforms[i].getInfo((cl_platform_info)CL_PLATFORM_SEMAPHORE_TYPES_KHR, &pinfo.vendor);

    pinfo.ndevices = devices[i].size();
    pinfo_vec.push_back(pinfo);

    Rcout << "Platform Name:     " << pinfo.name     << std::endl;
    Rcout << "Platform Version:  " << pinfo.version  << std::endl;
    Rcout << "Platform Vendor:   " << pinfo.vendor   << std::endl;
    Rcout << "Number of devices: " << pinfo.ndevices << std::endl;
    
    Rcout << std::endl;
  }

}
