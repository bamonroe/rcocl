// [[Rcpp::depends(RcppArmadillo)]]
#include <Rcpp.h>
using namespace Rcpp;
#include <CL/cl.hpp>

// [[Rcpp::export]]
int testfun() {

   //get all platforms (drivers)
	std::vector<cl::Platform> all_platforms;
	cl::Platform::get(&all_platforms);
	if(all_platforms.size()==0){
		Rcout <<" No platforms found. Check OpenCL installation!" << std::endl;
		exit(1);
	}

	cl::Platform default_platform=all_platforms[0];
	Rcout << "Using platform: "<< default_platform.getInfo<CL_PLATFORM_NAME>() << std::endl;

}
