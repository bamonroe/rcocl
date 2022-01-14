#include <Rcpp.h>
using namespace Rcpp;

typedef NumericVector nvec;
typedef NumericMatrix nmat;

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
typedef struct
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
} node;

typedef struct
{
	int NPARS;
	int POINTS;
	int POINTS1;
	int sd_reset_i;
	double sd_reset_m;
} conf;

typedef struct
{
	double ratio;
	int n;
} ravg;

typedef struct
{
	int every;
	int draws;
	int count;
	int row;
} keepiter;

void gen_tree(
	const int show,
	const double a,
	std::vector<node>  &nodes,
	const nvec *jump_sd,
	const conf  *cfg
);

void calc_path(
	std::vector<node> &nodes,
	double *ll,
	int *path,
	NumericVector *par,
	ravg *run_avg,
	conf *cfg,
	NumericMatrix *out,
	keepiter &kiter
);

void calc_points(
	std::vector<node> &nodes,
	nvec *par,
	const nvec *jump_sd,
	const conf *cfg
);



int bi(int nid, int i, const conf *cfg);

