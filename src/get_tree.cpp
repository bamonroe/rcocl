#include <Rcpp.h>
#include <CL/opencl.hpp>
#include "structs.hpp"

using namespace Rcpp;

// @description Find the next child node to calculate
// @param nvec The vector of nodes to search through
// @param ni The number of elements that have been initialized
int gnode(node* nvec, int ni)
{
	// The maximum open node probability
	double max = -1.0;
	// The node with the maximum
	int mnode = 0;

	for (int i = 0; i < ni; i++)
	{
		// Get the max
		if (nvec[i].stay > max && nvec[i].s_point)
		{
			max = nvec[i].stay;
			mnode = i;
		}
		if (nvec[i].jump > max && nvec[i].j_point)
		{
			max = nvec[i].jump;
			mnode = i;
		}
	}
	return mnode;
};


// Add points to the node
// I've separated this out from the get_tree function because this is kinda
// problem dependent.
void add_points(node* child, double* buffer, double *jump_sd, int NPARS)
{
	// Now we need to add the new jump points to the buffer
	// The right hand side of the equality here should be replaced with some
	// random number generater that is dependent on the child's stay point
	int lid = get_local_id(0);

	if (lid == 0) {
		for (int j = 0; j < NPARS; j++)
		{
			buffer[child->X_j + j] = Rf_rnorm(buffer[child->X_s + j], jump_sd[j]);
		}
	}

};

// @description Generate the tree
// @param show Show the output
// @param a    The probability of acceptance
void gen_tree(
	int show,
	const double a,
	double *buffer,
	node* nodes,
	double *jump_sd,
	int NPARS,
	int POINTS1
)
{
	int lid = get_local_id(0);

	int dbug = 0;

	// Initialize all the elements
	for (int i = 0; i < POINTS1; i++)
	{
		nodes[i].id         = i;
		nodes[i].s_point    = 1;
		nodes[i].j_point    = 1;
		nodes[i].parent     = -1;
		nodes[i].parent_sj  = 0;
		nodes[i].child_s    = -1;
		nodes[i].child_j    = -1;
		nodes[i].stay       = 1.0 - a;
		nodes[i].jump       = a;
		nodes[i].X_s        = bi(0, 0, NPARS);
		nodes[i].X_j        = bi(1, 0, NPARS);
	}

	if (! lid) printf("@gen_tree 2\n");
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
	if (! lid) printf("@gen_tree 3\n");
	for (int i = 1; i < POINTS1; i++)
	{
		// Pointer to the current node, and the current child
		np = &nodes[cnode];
		nc = &nodes[i];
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
			nc->X_j     = bi(i + 1, 0, NPARS);
		}
		else
		{
			np->child_s = i;
			np->s_point = 0;
			nc->X_s     = np->X_s;
			nc->X_j     = bi(i + 1, 0, NPARS);
		}

		// Add points to the buffer
		add_points(nc, buffer, jump_sd, NPARS);

		cnode = gnode(nodes, i + 1);
	}

}

// @description Calculate the path that will actually be followed.
// @param nodes vector of nodes
// @param ll  buffer to store the calculated probabilities
void calc_path(node *nodes, double *ll, int *path, double *a, POINTS1)
{
	// Worker stuff
	int lid = get_local_id(0);
	// The ratio of this step
	double ratio;
	// A random number to resolve the ratio
	double resolve;
	int cnode = 0;

	// Index of the current and proposed
	int ci, pi;

	int i;

	// Reset the ratio
	//*a = 0;
	double ravg = 0;

	for (i = 0; i < POINTS1; i++)
	{
		// Random uniform number
		resolve = Rf_runif(1, 1);
		// Where in the LL buffer is the LL for the point jumping form the current point
		pi = nodes[nodes[cnode].child_j].id;
		// Calculate the ratio
		ratio = exp(ll[pi] - ll[cnode]);
		// Bound it to [0, 1]
		ratio  = fmin(1.0, ratio);
		ravg += ratio;

		if (ratio > resolve)
		{
			// If the jumping position is a point, not a node, break
			if (nodes[cnode].j_point)
			{
				path[0] = cnode;
				path[1] = 1;
				break;
			}
			// Otherwise, go to the child
			cnode = nodes[cnode].child_j;
		}
		else
		{
			// If the stay position is a point, not a node, break
			if (nodes[cnode].s_point)
			{
				path[0] = cnode;
				path[1] = 0;
				break;
			}
			// Otherwise, go to the child
			cnode = nodes[cnode].child_s;
		}

	}
	printf("i: %d\tr: %f\tnode %d\tratio: %f\n", i, resolve, cnode, ravg / (i + 1));

	//*a = *a / i;

};

void mcmc_prefetch()
{

	for (int iter = 0; iter < MCMC_ITER; iter++)
	{
		dbug = 0;
		// Generate the tree of nodes
		gen_tree(show, a, par_buffer, nodes, rng_state, jump_sd);
		// Calculate the Likelihood for the parameter sets
		calc_post(par_buffer, ll, args);

		// Calculate the real_path
		if (lid == 0) {
			calc_path(nodes, ll, path, rng_state, &a);

			node *cn = &nodes[path[0]];
			node *pn = &nodes[cn->parent];

			// The buffer position for this node
			int xpos = path[1] ? cn->X_j : cn->X_s;

			// Save the posterior likelihood
			samples[iter * (NPARS + 1)] = ll[path[0]];

			int j;
			for (int i = 1; i < (NPARS + 1); i++)
			{
				j = i - 1;
				// Assign the final points to the beginning of the chain
				// for the next iteration
				par_buffer[j]           = par_buffer[xpos + j];
				// Save these points as the sample as well
				samples[(iter * (NPARS + 1)) + i] = par_buffer[xpos + j];
			}

			printf("bi: %d\tjump? %d\n", path[0], xpos);
		}

		work_group_barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

	}

}

