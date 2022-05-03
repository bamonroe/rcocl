#include <Rcpp.h>
#include <CL/opencl.hpp>
using namespace Rcpp;

#define maindef

typedef NumericVector nvec;
typedef NumericMatrix nmat;
typedef std::vector<cl::Buffer> bvec;
class Dvec;

// @struct A Node of the binary tree
// @var id Where this node sits in the nodes vector - potentially good to keep track of
// @var s_point true if the stay point has no subtrees
// @var j_point true if the jump point has no subtrees
// @var parent the number of the parent node
// @var parent_sj true if jumped from parent
// @var child_s the id node of the safe child, -1 if none
// @var child_j the id node of the jump child, -1 if none
// @var stay the probability of staying
// @var jump the probability of jumping
// @var X_s the point in the vector of parameters of the stay point
// @var X_j the point in the vector of parameters of the jump point
// @var path_s Has the path of "stay" been traversed when generating parameters
// @var path_j Has the path of "jump" been traversed when generating parameters
struct node
{
	int id;
	int s_point;
	int j_point;
	int parent;
	int parent_sj;
	int child_s;
	int child_j;
	double stay;
	double jump;
	int X_s;
	int X_j;
};

struct conf
{
	int NPARS;
	int POINTS;
	int POINTS1;
	int sd_reset_i;
	double sd_reset_m;
	int sd_reset_start;
	int sd_reset_stop;
};

struct bconf
{
	int NPARS;
	int POINTS;
	int MITER;
	int burn_sd;
};

struct ravg
{
	double ratio;
	int n;
	int N;
};

struct keepiter
{
	int every;
	int draws;
	int count;
	int row;
	int sd_reset;
};

struct ocl_pairs
{
	int pnum;
	std::vector<int> dnum;
	std::vector<int> work_items;
};

struct tracker {
	int path;
	double nz;
};

class OclHandler {

private:
	std::vector<ocl_pairs>               pairs;
	std::vector<cl::Platform>            platforms;
	std::vector<std::vector<cl::Device>> all_devs;
	std::vector<cl::Device*>             devices;
	cl::Program::Sources                 sources;
	int buf_num;

	// Functions to get pointers dynamically
	double* get_ptr(Dvec& in,   int d);
	double* get_ptr(double* in, int d);
	int*    get_ptr(int* in,    int d);
	// Functions to get sizes for read/writing to buffers dynamically
	int     get_size(Dvec& in);
	int     get_size(double* in);
	int     get_size(int* in);

public:
	std::vector<std::vector<cl::Buffer>> buffers;
	std::vector<cl::Context>             contexts;
	std::vector<cl::CommandQueue>        queues;
	std::vector<int>                     work_items;
	int                                  ndev;
	int                                  totalwi;
	std::vector<cl::Program>             programs;
	std::vector<cl::Kernel>              kernels;
	OclHandler(List &dev, String &code)
	{
		// The current platform
		List plat;
		// The vector of device numbers for this platform
		std::vector<int> dnum;
		// A struct to hold the info per-platform
		ocl_pairs pair;

		pairs = std::vector<ocl_pairs>(dev.length());

		for (int i = 0; i < (int)dev.length(); i++)
		{
			plat = dev[i];
			// Get the platform number
			pair.pnum = plat["plat_num"];
			// Get the vector of devices
			pair.dnum.push_back(plat["dev_num"]);
			// Get the number of wokers for each device
			pair.work_items.push_back(plat["work_items"]);
			// Add to vector
			pairs[i] = pair;

			pair.dnum.clear();
			pair.work_items.clear();

		}
		// Add the kernel code to the sources
		std::string kcode = code.get_cstring();
		sources.push_back({kcode.c_str(), kcode.length()});
		// Get all platforms (drivers)
		cl::Platform::get(&platforms);
		if (platforms.size() == 0)
		{
			Rcout <<" No platforms found. Check OpenCL installation!" << std::endl;
			exit(1);
		}

		// Initialize the all devs vector size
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
			// And creat individual contexts with them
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
		// Make the vector of kernsl
		kernels = std::vector<cl::Kernel>(ndev);
	}

	// Finish all queues
	void finish() 
	{
		for (int i = 0; i < (*this).ndev; i++)
		{
			(*this).queues[i].finish();
		}
	}

	void run_kernel(std::string kernel_name)
	{

		for (int i = 0; i < (*this).ndev; i++)
		{
			// Run the kernel
			(*this).kernels[i] = cl::Kernel((*this).programs[i], kernel_name.c_str());
			for (int j = 0; j < (int)buffers[i].size() ; j++)
			{
				(*this).kernels[i].setArg(j, buffers[i][j]);
			}
			(*this).queues[i].enqueueNDRangeKernel((*this).kernels[i],
				cl::NullRange,
				cl::NDRange((*this).work_items[i]),
				cl::NullRange);
		}
	}

	void make_buffer(int cl_mem, std::string type, int nelem, bool times_wi);
	template <typename T>void  read_buffer(T out, int bnum, int nelem, bool times_wi);
	template <typename T> void write_buffer(T in, int bnum, int nelem, bool times_wi);

	int bnum()
	{
		return((*this).buffers[0].size());
	}

	int bi()
	{
		return(bnum() - 1);
	}

};

class Dvec
{
	// The vector of vectors that will hold the actual values
	std::vector<std::vector<double>> val;
	// Keep track of the handler
	const OclHandler *ocl;
	// The multiplier. Basically 1 for the log-posterior, and NPARS for the
	// paramters
	int m;

	public:
		// How many elements are associated with each vector
		std::vector<int> wi;
		int ndev;
		Dvec(const OclHandler *ocl_in, int mult)
		{
			// keep track of the pointer and multiplier
			ocl = ocl_in;
			m = mult;
			ndev = ocl->ndev;
			// Initialize 'val'
			for (int i = 0; i < ocl->ndev; i++)
			{
				val.push_back(std::vector<double>(m * ocl->work_items[i]));
				wi.push_back(m * ocl->work_items[i]);
			}
		}
		// Get the pointer the position in the correct vector that corresponds
		// to work item 'wi'
		double *geti(int wi)
		{
			int w = 0, i;
			// Loop over the different devices
			for (i = 0; i < ocl->ndev; i++)
			{
				// Accumulate the number of work items for each device
				w += ocl->work_items[i];
				// If the work item 'wi' is less than the accumulated work
				// items, then it exists in device 'i'. Also, if we subtract
				// the latest device's work items from 'w', then we have the index of the first
				// work item for device 'i'. 'wi' minus this number times the multiplier is the
				// position in the i'th val vector of work item 'wi'.
				if (wi < w)
				{
					w -= ocl->work_items[i];
					break;
				}
			}
			// Return a pointer in the correct vector for the beginning of work item 'wi'
			return &val[i][(wi - w) * m];
		}

		// Get the pointer the position in the correct vector that corresponds
		// to work item 'wi'
		double at(int wi)
		{
			return(*geti(wi));
		}

		// Get the pointer to the beginning of the vector associated with device 'di'
		double *getv(int di)
		{
			return &val[di][0];
		}

};

class Ivec
{
	// The vector of vectors that will hold the actual values
	std::vector<std::vector<int>> val;
	// Keep track of the handler
	const OclHandler *ocl;
	// The multiplier. Basically 1 for the log-posterior, and NPARS for the
	// paramters
	int m;

	public:
		// How many elements are associated with each vector
		std::vector<int> wi;
		int ndev;
		Ivec(const OclHandler *ocl_in, int mult)
		{
			// keep track of the pointer and multiplier
			ocl = ocl_in;
			m = mult;
			ndev = ocl->ndev;
			// Initialize 'val'
			for (int i = 0; i < ocl->ndev; i++)
			{
				val.push_back(std::vector<int>(m * ocl->work_items[i]));
				wi.push_back(m * ocl->work_items[i]);
			}
		}
		// Get the pointer the position in the correct vector that corresponds
		// to work item 'wi'
		int *geti(int wi)
		{
			int w = 0, i;
			// Loop over the different devices
			for (i = 0; i < ocl->ndev; i++)
			{
				// Accumulate the number of work items for each device
				w += ocl->work_items[i];
				// If the work item 'wi' is less than the accumulated work
				// items, then it exists in device 'i'. Also, if we subtract
				// the latest device's work items from 'w', then we have the index of the first
				// work item for device 'i'. 'wi' minus this number times the multiplier is the
				// position in the i'th val vector of work item 'wi'.
				if (wi < w)
				{
					w -= ocl->work_items[i];
					break;
				}
			}
			// Return a pointer in the correct vector for the beginning of work item 'wi'
			return &val[i][(wi - w) * m];
		}

		// Get the pointer to the beginning of the vector associated with device 'di'
		int *getv(int di)
		{
			return &val[di][0];
		}

};

// Some additional method definitions
double* OclHandler::get_ptr(Dvec& in,   int d) {return (in.getv(d));}
double* OclHandler::get_ptr(double* in, int d) {return (in);}
int*    OclHandler::get_ptr(int* in,    int d) {return (in);}

int OclHandler::get_size(Dvec& in)   {return (sizeof(double));}
int OclHandler::get_size(double* in) {return (sizeof(double));}
int OclHandler::get_size(int* in)    {return (sizeof(int));}

void OclHandler::make_buffer(int cl_mem, std::string type, int nelem, bool times_wi)
{
	// Some are ints, some are doubles
	int size;
	if (type == "double")
	{
		size = sizeof(double);
	} else if (type == "int")
	{
		size = sizeof(int);
	}

	int twi;

	for (int d = 0; d < (*this).ndev; d++)
	{
		// Some buffers need dev-specific sizes
		twi = times_wi ? (*this).work_items[d] : 1;
		// Make the buffer
		(*this).buffers[d].push_back(
			cl::Buffer((*this).contexts[d], cl_mem, nelem * size * twi)
		);
	}

}

template <typename T>
void OclHandler::read_buffer(T out, int bnum, int nelem, bool times_wi)
{
	// Some are ints, some are doubles
	int size = get_size(out);

	int twi;
	for (int d = 0; d < (*this).ndev; d++)
	{
		// Some buffers need dev-specific sizes
		twi = times_wi ? (*this).work_items[d] : 1;
		(*this).queues[d].enqueueReadBuffer((*this).buffers[d][bnum],
			CL_TRUE,
			0,
			nelem * size * twi,
			get_ptr(out, d));
	}
}

template <typename T>
void OclHandler::write_buffer(T in, int bnum, int nelem, bool times_wi)
{
	// Some are ints, some are doubles
	int size = get_size(in);

	int twi;
	for (int d = 0; d < (*this).ndev; d++)
	{
	// Some buffers need dev-specific sizes
		twi = times_wi ? (*this).work_items[d] : 1;
		(*this).queues[d].enqueueWriteBuffer((*this).buffers[d][bnum],
			CL_FALSE,
			0,
			nelem * size * twi,
			get_ptr(in, d));
	}
}


void gen_tree(
	const int show,
	const double a,
	std::vector<node>  &nodes,
	const nvec *jump_sd,
	const conf  *cfg
);

void calc_path(
	std::vector<node> &nodes,
	Dvec &ll,
	Dvec &par,
	int *path,
	ravg *run_avg,
	conf *cfg,
	NumericMatrix *out,
	keepiter &kiter
);

void calc_points(
	std::vector<node> &nodes,
	Dvec &par,
	const nvec *jump_sd,
	const conf *cfg
);

class rvar {
	std::vector<double> m1;
	std::vector<double> m2;
	int npar;

	std::vector<double> nz;

	double lstd;

	public:
	int    nz_count;
	double nz_avg;
	int    nz_num;
	double m;

	rvar(bconf cfg) {
		m1 = std::vector<double>(cfg.NPARS);
		m2 = std::vector<double>(cfg.NPARS);
		npar = cfg.NPARS;
		m = 1;
		nz_num = cfg.MITER;

		nz = std::vector<double>(nz_num);
		nz_count = 0;
		nz_avg = 0;

		for (int i = 0; i < npar; i++)
		{
			m1.at(i) = 0;
			m2.at(i) = 0;
		}
	};

	void mult(nvec &adj_bounds) {
			if (nz_avg < adj_bounds[0])
			{
				m = m * adj_bounds[2];
			} else if (nz_avg > adj_bounds[1]) {
				m = m * adj_bounds[3];
			}

	};

	void update(Dvec &par, NumericVector &jump, int iter, bconf &cfg) {

		double *pi = par.geti(0);

		double n = (double)iter + 1;

		double std_dev;

		if (n == 1) {
			for (int i = 0; i < npar; i++)
			{
				m1.at(i) = *pi;
				m2.at(i) = *pi * *pi;
				pi++;
			}
		} 
		else if (iter < cfg.burn_sd)
		{
			for (int i = 0; i < npar; i++)
			{
				m1.at(i) = m1.at(i) * ((n - 1) / n) + (*pi / n);
				m2.at(i) = m2.at(i) * ((n - 1) / n) + (*pi * *pi / n);
				pi++;
			}
		}
		else
		{
			for (int i = 0; i < npar; i++)
			{
				//Rcout << *pi << " ";
				m1.at(i) = m1.at(i) * ((n - 1) / n) + (*pi / n);
				m2.at(i) = m2.at(i) * ((n - 1) / n) + (*pi * *pi / n);
				// Population variance
				std_dev = m2.at(i) - (m1.at(i) * m1.at(i));
				// Sample size correction
				//std_dev = std_dev * (n / (n - 1));
				// Standard deviation - not variance
				std_dev = sqrt(std_dev);

				jump.at(i) = std_dev; // * 2.4 / sqrt(npar);

				pi++;
			}
		}

	};

	void unz(double in_nz) {
		nz.at(nz_count % nz_num) = in_nz;

		if (nz_count >= (nz_num - 1)) {
			nz_avg = 0;
			for (int i = 0; i < nz_num; i++)
			{
				nz_avg += nz.at(i);
			}
			nz_avg = nz_avg / nz_num;
		}

		nz_count++;

	}
};

void calc_barker(
	Dvec &ll,
	Dvec &par,
	rvar &run_avg,
	bconf &cfg,
	NumericMatrix &samples,
	tracker &path,
	int iter
);

void barker_points(
	Dvec &par,
	nvec &jump_sd,
	bconf &cfg,
	rvar &ravg,
	int iter
);

void pt_points(
	Dvec &par0,
	Dvec &par1,
	nvec &jump_sd,
	bconf &cfg,
	rvar &ravg,
	int iter
);

void pt_calc(
	Dvec &ll0,
	Dvec &ll1,
	Dvec &prior0,
	Dvec &prior1,
	Dvec &par0,
	Dvec &par1,
	Dvec &beta,
	rvar &run_avg,
	bconf &cfg,
	NumericMatrix &samples,
	tracker &path,
	int iter
);
