#include <Rcpp.h>
#include <CL/opencl.hpp>
#include "main.hpp"

using namespace Rcpp;

typedef NumericVector nvec;
typedef NumericMatrix nmat;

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

// Add points to the node
// I've separated this out from the get_tree function because this is kinda
// problem dependent.
void add_points(
	const node* child,
	nvec *buffer,
	const nvec *jump_sd,
	const conf *cfg
)
{
	// Now we need to add the new jump points to the buffer
	// The right hand side of the equality here should be replaced with some
	// random number generater that is dependent on the child's stay point
	for (int j = 0; j < cfg->NPARS; j++)
	{
		buffer->at(child->X_j + j) = Rf_rnorm(buffer->at(child->X_s + j), jump_sd->at(j));
	}
};

// @description Generate the tree
// @param show Show the output
// @param a    The probability of acceptance
void gen_tree(
	const int   show,
	const double a,
	nvec  *par,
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

	// The current node
	int cnode = 0;

	// Pointer to the current node
	node *np, *nc;
	// Stay and jump probabilities
	double s, j;
	// The parent probability
	double pp;
	// Parent node is stay or jump
	int p_sj;
	for (int i = 1; i < cfg->POINTS1; i++)
	{
		// Pointer to the current node, and the current child
		np = &nodes.at(cnode);
		nc = &nodes.at(i);
		// The stay prob
		s = np->s_point ? np->stay : -999;
		// The jump prob
		j = np->j_point ? np->jump : -999;
		// Is the parent a jump or stay?
		p_sj = s > j ? 0 : 1;
		// The probability of reaching the parent
		pp = p_sj ? j : s;

		// Assign the stuff for this node
		nc->id        = i;
		nc->s_point   = 1;
		nc->j_point   = 1;
		nc->parent    = cnode;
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
			nc->X_j     = bi(i + 1, 0, cfg);
		}
		else
		{
			np->child_s = i;
			np->s_point = 0;
			nc->X_s     = np->X_s;
			nc->X_j     = bi(i + 1, 0, cfg);
		}

		// Add points to the buffer
		add_points(nc, par, jump_sd, cfg);

		cnode = gnode(nodes, i + 1);
	}

}

// @description Calculate the path that will actually be followed.
// @param nodes vector of nodes
// @param ll  buffer to store the calculated probabilities
void calc_path(std::vector<node> &nodes, double *ll, int *path, double *a, conf *cfg)
{
	// The ratio of this step
	double ratio;
	// A random number to resolve the ratio
	double resolve;
	int cnode = 0;

	// Index of the current and proposed
	int pi;

	int i;
	// Reset the ratio
	//*a = 0;
	double ravg = 0;

	for (i = 0; i < cfg->POINTS1; i++)
	{
		// Random uniform number
		resolve = Rf_runif(1, 1);
		// Where in the LL buffer is the LL for the point jumping form the current point
		pi = nodes.at(nodes.at(cnode).child_j).id;
		// Calculate the ratio
		ratio = exp(ll[pi] - ll[cnode]);
		// Bound it to [0, 1]
		ratio  = fmin(1.0, ratio);
		ravg += ratio;

		if (ratio > resolve)
		{
			// If the jumping position is a point, not a node, break
			if (nodes.at(cnode).j_point)
			{
				path[0] = cnode;
				path[1] = 1;
				break;
			}
			// Otherwise, go to the child
			cnode = nodes.at(cnode).child_j;
		}
		else
		{
			// If the stay position is a point, not a node, break
			if (nodes.at(cnode).s_point)
			{
				path[0] = cnode;
				path[1] = 0;
				break;
			}
			// Otherwise, go to the child
			cnode = nodes.at(cnode).child_s;
		}

	}
	printf("i: %d\tr: %f\tnode %d\tratio: %f\n", i, resolve, cnode, ravg / (i + 1));

	//*a = *a / i;

};
