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

