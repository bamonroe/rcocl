#include <Rcpp.h>
#include <CL/opencl.hpp>
using namespace Rcpp;

#define maindef

typedef NumericVector nvec;
typedef NumericMatrix nmat;

class Dvec;
class Ivec;
class Uvec;
class OclHandler;
class rvar;

// @struct A Node of the binary tree
// @var id Where his node sits in the nodes vector - potentially good to keep track of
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

struct bconf
{
	int NPARS;
	int POINTS;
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

class Dvec {
	private:
		// The vector of vectors that will hold the actual values
		std::vector<std::vector<double>> val;
		// Keep track of the handler
		const OclHandler *ocl;
		// The multiplier. Basically 1 for the log-posterior, and NPARS for the
		// paramters
		int m;
	public:
		std::vector<int> wi;
		int ndev;
		Dvec(const OclHandler *ocl_in, int mult);
		double *geti(int wi);
		double at(int wi);
		double *getv(int di);
};

class Ivec {
	private:
		// The vector of vectors that will hold the actual values
		std::vector<std::vector<int>> val;
		// Keep track of the handler
		const OclHandler *ocl;
		// The multiplier. Basically 1 for the log-posterior, and NPARS for the
		// paramters
		int m;
	public:
		std::vector<int> wi;
		int ndev;
		Ivec(const OclHandler *ocl_in, int mult);
		int *geti(int wi);
		int at(int wi);
		int *getv(int di);
};

class Uvec {
	private:
		// The vector of vectors that will hold the actual values
		std::vector<std::vector<uint>> val;
		// Keep track of the handler
		const OclHandler *ocl;
		// The multiplier. Basically 1 for the log-posterior, and NPARS for the
		// paramters
		int m;
	public:
		std::vector<int> wi;
		int ndev;
		Uvec(const OclHandler *ocl_in, int mult);
		uint *geti(int wi);
		uint at(int wi);
		uint *getv(int di);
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
		double* get_ptr(Dvec& in,   int d) { return (in.getv(d)); }
		double* get_ptr(double* in, int d) { return (in); }
		int*    get_ptr(Ivec& in,   int d) { return (in.getv(d)); }
		int*    get_ptr(int* in,    int d) { return (in); }
		uint*   get_ptr(Uvec& in,   int d) { return (in.getv(d)); }
		uint*   get_ptr(uint* in,   int d) { return (in); }
		// Functions to get sizes for read/writing to buffers dynamically
		int get_size(Dvec& in)   { return (sizeof(double)); }
		int get_size(Ivec& in)   { return (sizeof(int)); }
		int get_size(Uvec& in)   { return (sizeof(uint)); }
		int get_size(double* in) { return (sizeof(double)); }
		int get_size(int* in)    { return (sizeof(int)); }
		int get_size(uint* in)   { return (sizeof(uint)); }

	public:
		std::vector<std::vector<cl::Buffer>> buffers;
		std::vector<cl::Context>             contexts;
		std::vector<cl::CommandQueue>        queues;
		std::vector<int>                     work_items;
		int                                  ndev;
		int                                  totalwi;
		std::vector<cl::Program>             programs;
		std::vector<cl::Kernel>              kernels;
		OclHandler(List &dev, String &code);
		void finish();
		void run_kernel(std::string kernel_name);
		int bnum();
		int bi();

		void make_buffer(int cl_mem, std::string type, int nelem, bool times_wi)
		{
			// Some are ints, some are doubles
			int size;
			if (type == "double")
			{
				size = sizeof(double);
			} else if (type == "int")
			{
				size = sizeof(int);
			} else if (type == "uint")
			{
				size = sizeof(uint);
			} else if (type == "float")
			{
				size = sizeof(float);
			}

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
					CL_TRUE,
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

class rvar {
	std::vector<double> m1;
	std::vector<double> m2;
	int npar;
	std::vector<double> nz;
	double lstd;
	int burn_sd;

	public:
	int    nz_count;
	double nz_avg;
	int    nz_num;
	double m;
	rvar(bconf cfg);
	void mult(nvec &adj_bounds);
	void update(Dvec &par, NumericVector &jump, int iter, bconf &cfg);
	void unz(double in_nz);
};

struct mbvec {
	Ivec mb;
	Ivec bm;
};

void pt_points(
	Dvec &par0,
	Dvec &par1,
	nvec &jump_sd,
	bconf &cfg,
	rvar &ravg,
	int iter
);

void pt_calc(
	Dvec &ll,
	Dvec &prior,
	Dvec &par,
	Dvec &beta,
	std::vector<double> &beta_vec,
	bconf &cfg,
	NumericMatrix &samples,
	int iter,
	mbvec &mbv
);
