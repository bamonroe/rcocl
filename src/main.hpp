#include <Rcpp.h>
using namespace Rcpp;

typedef NumericVector nvec;
typedef NumericMatrix nmat;

// @struct A Node of the binary tree
// @var id Where this node sits in the nodes vector - potentially good to keep track of
// @var s_point true if the stay point has no subtrees
// @var j_point true if the jump point has no subtrees
// @var parent the number of the parent node
// @var parent_sj true if the parent is a jump point, false otherwise
// @var stay the probability of staying
// @var jump the probability of jumping
// @var X_s the vector of parameters at the stay point
// @var X_j the vector of parameters at the jump point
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
} conf;

void gen_tree(
	const int show,
	const double a,
	nvec *par,
	std::vector<node>  &nodes,
	const nvec *jump_sd,
	const conf  *cfg
);

void calc_path(
	std::vector<node>   &nodes,
	double *ll,
	int    *path,
	double *a,
	conf   *cfg
);
int bi(int nid, int i, const conf *cfg);

