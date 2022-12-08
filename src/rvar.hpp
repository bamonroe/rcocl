#include <Rcpp.h>
#include <CL/opencl.hpp>
#include <unistd.h>

using namespace Rcpp;

class bconf;

class rvar {
	std::vector<cl_float> m1;
	std::vector<cl_float> m2;
	int npar;
	int upcount;

	public:
	int burn_sd;
	int blank_sd;
	cl_float mult;
	rvar(bconf cfg);
	void update(std::vector<cl_float> &par);
	void jwrite(std::vector<cl_float> &jump);
};

