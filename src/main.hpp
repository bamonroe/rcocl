#include <Rcpp.h>
#include <CL/opencl.hpp>
using namespace Rcpp;

#define maindef
#define rtype cl_float

typedef NumericVector nvec;
typedef NumericMatrix nmat;

template <typename T> class Ovec;
class OclHandler;
class rvar;

struct bconf
{
	int NPARS;
	int POINTS;
	int BROUNDS;
};

struct ravg
{
	cl_float ratio;
	int n;
	int N;
};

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
		int buf_num;

		// Functions to get pointers dynamically
		template <typename T> T* get_ptr(Ovec<T>& in, int d) {return (in.getv(d));}
		template <typename T> T* get_ptr(T* in, int d)       {return (in);}

		// Functions to get sizes for read/writing to buffers dynamically
		template <typename T> T get_size(Ovec<T>& in) {return (sizeof(T));}
		template <typename T> T get_size(T* in)       {return (sizeof(T));}

	public:
		std::vector<std::vector<cl::Buffer>> buffers;
		std::vector<cl::Context>             contexts;
		std::vector<cl::CommandQueue>        queues;
		std::vector<cl::Program>             programs;
		std::vector<cl::Kernel>              kernels;
		std::vector<int>                     work_items;
		int                                  ndev;
		int                                  totalwi;
		OclHandler(List &dev, String &code);
		void finish();
		void run_kernel(std::string kernel_name);
		int bnum();
		int bi();

		template <typename T>
		void make_buffer(int cl_mem, int nelem, bool times_wi)
		{
			// Some are ints, some are doubles
			int size = sizeof(T);

			// Instantiate the buffers vector if it doesn't already exist
			if (this->buffers.size() != this->ndev) {
				for (int d = 0; d < this->ndev; d++)
				{
					this->buffers.push_back(std::vector<cl::Buffer>());
				}
			}

			int twi;
			for (int d = 0; d < this->ndev; d++)
			{
				// Some buffers need dev-specific sizes
				twi = times_wi ? this->work_items[d] : 1;
				// Make the buffer
				this->buffers[d].push_back(
					cl::Buffer(this->contexts[d], cl_mem, nelem * size * twi)
				);
			}
		}

		template <typename T>
		void read_buffer(T out, int bnum, int nelem, bool times_wi)
		{
			// Some are ints, some are doubles
			int size = get_size(out);

			int twi;
			for (int d = 0; d < this->ndev; d++)
			{
				// Some buffers need dev-specific sizes
				twi = times_wi ? this->work_items[d] : 1;
				this->queues[d].enqueueReadBuffer(this->buffers[d][bnum],
					CL_FALSE,
					0,
					nelem * size * twi,
					get_ptr(out, d));
			}
		}

		template <typename T>
		void write_buffer(T in, int bnum, int nelem, bool times_wi)
		{
			// Some are ints, some are doubles
			int size = get_size(in);
			int twi;
			for (int d = 0; d < this->ndev; d++)
			{
				// Some buffers need dev-specific sizes
				twi = times_wi ? this->work_items[d] : 1;
				// Actually do the writing
				this->queues[d].enqueueWriteBuffer(this->buffers[d][bnum],
					CL_FALSE,
					0,
					nelem * size * twi,
					get_ptr(in, d)
				);
			}
		}
};

template <typename T>
class Ovec {
	private:
		// The vector of vectors that will hold the actual values
		std::vector<std::vector<T>> val;
		// Keep track of the handler
		const OclHandler *ocl;
		// The multiplier. Basically 1 for the log-posterior, and NPARS for the
		// paramters
		int m;

	public:
		std::vector<int> wi;
		int ndev;

	Ovec(const OclHandler *ocl_in, int mult)
	{
		// keep track of the pointer and multiplier
		ocl = ocl_in;
		m = mult;
		ndev = ocl->ndev;
		// Initialize 'val'
		for (int i = 0; i < ocl->ndev; i++)
		{
			val.push_back(std::vector<T>(m * ocl->work_items[i]));
			wi.push_back(m * ocl->work_items[i]);
		}
	}

	// Get the pointer the position in the correct vector that corresponds
	// to work item 'wi'
	T* geti(int wi)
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
	T at(int wi)
	{
		return(*geti(wi));
	}

	// Get the pointer to the beginning of the vector associated with device 'di'
	T* getv(int di)
	{
		return &val[di][0];
	}
};

class rvar {
	std::vector<cl_float> m1;
	std::vector<cl_float> m2;
	int npar;
	std::vector<cl_float> nz;
	cl_float lstd;
	int burn_sd;

	public:
	int    nz_count;
	cl_float nz_avg;
	int    nz_num;
	cl_float m;
	rvar(bconf cfg);
	void mult(nvec &adj_bounds);
	void update(Ovec<cl_float> &par, NumericVector &jump, int iter, bconf &cfg);
	void unz(cl_float in_nz);
};

struct mbvec {
	Ovec<int> mb;
	Ovec<int> bm;
};

void pt_calc(
	Ovec<cl_float> &ll,
	Ovec<cl_float> &prior,
	Ovec<cl_float> &par,
	Ovec<cl_float> &beta,
	std::vector<cl_float> &beta_vec,
	std::vector<cl_float> &beta_rrate,
	NumericMatrix &beta_samples,
	NumericMatrix &beta_r_samples,
	bconf &cfg,
	NumericMatrix &samples,
	int iter,
	mbvec &mbv
);
