#include <Rcpp.h>
#include <CL/opencl.hpp>
#include "main.hpp"

using namespace Rcpp;

typedef NumericVector nvec;
typedef NumericMatrix nmat;

// Get index for the buffer from the node id and parameter number
int bi(int nid, int i, const conf *cfg)
{
	return nid * cfg->NPARS + i;
};

// @description Find the next child node to calculate
// @param nvec The vector of nodes to search through
// @param ni The number of elements that have been initialized
int gnode(std::vector<node> &nvec, int ni)
{
	// The maximum open node probability
	double max = -1.0;
	// The node with the maximum
	int mnode = 0;

	for (int i = 0; i < ni; i++)
	{
		// Get the max
		if (nvec.at(i).stay > max && nvec.at(i).s_point)
		{
			max = nvec.at(i).stay;
			mnode = i;
		}
		if (nvec.at(i).jump > max && nvec.at(i).j_point)
		{
			max = nvec.at(i).jump;
			mnode = i;
		}
	}
	return mnode;
};

// @description Generate the tree
// @param show Show the output
// @param a    The probability of acceptance
void gen_tree(
	const int   show,
	const double a,
	std::vector<node>  &nodes,
	const nvec  *jump_sd,
	const conf  *cfg
)
{
	// Initialize all the elements
	for (int i = 0; i < cfg->POINTS1; i++)
	{
		nodes.at(i).id         = i;
		nodes.at(i).s_point    = 1;
		nodes.at(i).j_point    = 1;
		nodes.at(i).parent     = -1;
		nodes.at(i).parent_sj  = 0;
		nodes.at(i).child_s    = -1;
		nodes.at(i).child_j    = -1;
		nodes.at(i).stay       = 1.0 - a;
		nodes.at(i).jump       = a;
		nodes.at(i).X_s        = bi(0, 0, cfg);
		nodes.at(i).X_j        = bi(1, 0, cfg);

	}

	// The parent node
	int parent_node = 0;

	// Pointer to the parent and current node
	node *np, *nc;
	// Stay and jump probabilities
	double s, j;
	// The parent probability
	double pp;
	// Parent node is stay or jump
	int p_sj;
	for (int i = 1; i < cfg->POINTS1; i++)
	{
		// Pointer to the parent node, and the current child
		np = &nodes.at(parent_node);
		nc = &nodes.at(i);
		// The stay prob
		s = np->s_point ? np->stay : -999;
		// The jump prob
		j = np->j_point ? np->jump : -999;
		// Did we jump from parent to child?
		p_sj = j > s ? 1 : 0;
		// The probability of reaching the parent
		pp = p_sj ? j : s;

		// Assign the stuff for this node
		nc->id        = i;
		nc->s_point   = 1;
		nc->j_point   = 1;
		nc->parent    = parent_node;
		nc->parent_sj = p_sj;
		nc->stay      = pp * (1 - a);
		nc->jump      = pp * a;

		// Turn the parent node into a tree, and save where in the buffer the
		// child parameters are
		if (p_sj)
		{
			np->child_j = i;
			np->j_point = 0;
			nc->X_s     = np->X_j;
			nc->X_j     = cfg->NPARS * (i + 1);
		}
		else
		{
			np->child_s = i;
			np->s_point = 0;
			nc->X_s     = np->X_s;
			nc->X_j     = cfg->NPARS * (i + 1);
		}

		parent_node = gnode(nodes, i + 1);
	}

}

// @description Calculate the path that will actually be followed.
// @param nodes vector of nodes
// @param ll  buffer to store the calculated probabilities
void calc_path(
	std::vector<node> &nodes,
	Dvec &ll,
	Dvec &par,
	int *path,
	ravg *run_avg,
	conf *cfg,
	nmat *out,
	keepiter &kiter
)
{
	// The ratio of this step
	double ratio;
	// A random number to resolve the ratio
	double resolve;

	// Check the acceptance probability
	//*a = 0;
	double lravg = 0.0;

	// The current node
	int  cnode = 0;
	node cn = nodes.at(cnode);
	// Set default cnode
	path[0] = cnode;
	path[1] = 0;

	// Index of the proposed node
	int pi, ci;

	double ll_stay, ll_jump;

	double *vs;

	int jmp = 0;
	for (int i = 0; i < cfg->POINTS1; i++)
	{

		// Random uniform number
		resolve = Rf_runif(0, 1);
		// Where in the LL buffer is the LL for the point jumping form the current point

		pi = cn.X_j / cfg->NPARS;
		ci = cn.X_s / cfg->NPARS;

		ll_stay = *ll.geti(ci);
		ll_jump = *ll.geti(pi);

		// Save the posterior likelihood
		kiter.count++;
		if (kiter.count == kiter.every && kiter.row < kiter.draws)
		{
			kiter.count = 0;
			out->at(kiter.row, 0) = *ll.geti(ci);

			vs = par.geti(cn.X_s / cfg->NPARS);

			for (int j = 0; j < cfg->NPARS; j++)
			{
				out->at(kiter.row, j + 1) = *vs;
				vs++;
			}
			kiter.row++;

			if (kiter.row % cfg->sd_reset_i == 0) {
				kiter.sd_reset = 1;
			}

		}

		// Calculate the ratio
		ratio = exp(ll_jump - ll_stay);
		// Bound it to [0, 1]
		ratio  = fmin(1.0, ratio);

		lravg += ratio;
		jmp++;

		// Check if jumping or staying
		if (ratio > resolve)
		{
			path[1] = 1;
			// If there is no child to this node, break
			if (cn.child_j == -1) {
				break;
			}
			cnode = cn.child_j;
			// Set the current node
			cn = nodes.at(cnode);
		}
		else
		{
			path[1] = 0;
			if (cn.child_s == -1) {
				break;
			}
			cnode = cn.child_s;
			// Set the current node
			cn = nodes.at(cnode);
			// If there is no child to this node, break
		}
		path[0] = cnode;



	}
	// Record the number of jumps done
	path[2] = jmp;

	// Running averages of acceptance ratios
	run_avg->n     = run_avg->n     + jmp;
	run_avg->ratio = run_avg->ratio + lravg;

	if (run_avg->n > run_avg->N)
	{
		run_avg->ratio = run_avg->ratio / (double)run_avg->n;
		run_avg->n = 0;
	}

};

// Add points to the node
// I've separated this out from the get_tree function because this is kinda
// problem dependent.
void calc_points(
	std::vector<node> &nodes,
	Dvec &par,
	const nvec *jump_sd,
	const conf *cfg
)
{
	// Pointer to the current node for ease
	node *cn;
	for (int j = 0; j < cfg->POINTS1; j++)
	{
		cn = &nodes[j];

		// Get a point to the start of the work-item's range
		double *vj = par.geti(cn->X_j / cfg->NPARS);
		double *vs = par.geti(cn->X_s / cfg->NPARS);

		for (int i = 0; i < cfg->NPARS ; i++)
		{
			*vj = Rf_rnorm(*vs, jump_sd->at(i));

			vj++;
			vs++;
		}

	}
};
