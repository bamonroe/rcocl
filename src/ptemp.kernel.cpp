#include <string>

std::string mcmc_code = R"(

/**
@file

Implements Mersenne twister generator.

M. Matsumoto, T. Nishimura, Mersenne twister: a 623-dimensionally equidistributed uniform pseudo-random number generator, ACM Transactions on Modeling and Computer Simulation (TOMACS) 8 (1) (1998) 3–30.

Borrowed with thanks from:

https://github.com/bstatcomp/RandomCL/blob/master/generators/mt19937.cl


*/
#define RNG32

#define MT19937_FLOAT_MULTI 2.3283064365386962890625e-10f
#define MT19937_DOUBLE2_MULTI 2.3283064365386962890625e-10
#define MT19937_DOUBLE_MULTI 5.4210108624275221700372640e-20

#define MT19937_N 624
#define MT19937_M 397
#define MT19937_MATRIX_A 0x9908b0df   /* constant vector a */
#define MT19937_UPPER_MASK 0x80000000 /* most significant w-r bits */
#define MT19937_LOWER_MASK 0x7fffffff /* least significant r bits */

struct fn_args;

/**
State of MT19937 RNG.
*/
typedef struct{
	uint mt[MT19937_N]; /* the array for the state vector  */
	int mti;
} mt19937_state;

/**
Generates a random 32-bit unsigned integer using MT19937 RNG.

@param state State of the RNG to use.
*/
#define mt19937_uint(state) _mt19937_uint(&state)
uint _mt19937_uint(mt19937_state* state){
    uint y;
    uint mag01[2]={0x0, MT19937_MATRIX_A};
    /* mag01[x] = x * MT19937_MATRIX_A  for x=0,1 */

	if(state->mti<MT19937_N-MT19937_M){
		y = (state->mt[state->mti]&MT19937_UPPER_MASK)|(state->mt[state->mti+1]&MT19937_LOWER_MASK);
		state->mt[state->mti] = state->mt[state->mti+MT19937_M] ^ (y >> 1) ^ mag01[y & 0x1];
	}
	else if(state->mti<MT19937_N-1){
		y = (state->mt[state->mti]&MT19937_UPPER_MASK)|(state->mt[state->mti+1]&MT19937_LOWER_MASK);
		state->mt[state->mti] = state->mt[state->mti+(MT19937_M-MT19937_N)] ^ (y >> 1) ^ mag01[y & 0x1];
	}
	else{
        y = (state->mt[MT19937_N-1]&MT19937_UPPER_MASK)|(state->mt[0]&MT19937_LOWER_MASK);
        state->mt[MT19937_N-1] = state->mt[MT19937_M-1] ^ (y >> 1) ^ mag01[y & 0x1];
        state->mti = 0;
	}
    y = state->mt[state->mti++];

    /* Tempering */
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= (y >> 18);

    return y;
}
/**
Generates a random 32-bit unsigned integer using MT19937 RNG.

This is alternative implementation of MT19937 RNG, that generates 32 values in single call.

@param state State of the RNG to use.
*/
#define mt19937_loop_uint(state) _mt19937_loop_uint(&state)
uint _mt19937_loop_uint(mt19937_state* state){
    uint y;
    uint mag01[2]={0x0, MT19937_MATRIX_A};
    /* mag01[x] = x * MT19937_MATRIX_A  for x=0,1 */

    if (state->mti >= MT19937_N) {
        int kk;

        for (kk=0;kk<MT19937_N-MT19937_M;kk++) {
            y = (state->mt[kk]&MT19937_UPPER_MASK)|(state->mt[kk+1]&MT19937_LOWER_MASK);
            state->mt[kk] = state->mt[kk+MT19937_M] ^ (y >> 1) ^ mag01[y & 0x1];
        }
        for (;kk<MT19937_N-1;kk++) {
            y = (state->mt[kk]&MT19937_UPPER_MASK)|(state->mt[kk+1]&MT19937_LOWER_MASK);
            state->mt[kk] = state->mt[kk+(MT19937_M-MT19937_N)] ^ (y >> 1) ^ mag01[y & 0x1];
        }
        y = (state->mt[MT19937_N-1]&MT19937_UPPER_MASK)|(state->mt[0]&MT19937_LOWER_MASK);
        state->mt[MT19937_N-1] = state->mt[MT19937_M-1] ^ (y >> 1) ^ mag01[y & 0x1];

        state->mti = 0;
    }

    y = state->mt[state->mti++];

    /* Tempering */
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= (y >> 18);

    return y;
}

/**
Seeds MT19937 RNG.

@param state Variable, that holds state of the generator to be seeded.
@param seed Value used for seeding. Should be randomly generated for each instance of generator (thread).
*/
void set_seed(mt19937_state* state, uint s){
    state->mt[0]= s;
	uint mti;
    for (mti=1; mti<MT19937_N; mti++) {
        state->mt[mti] = 1812433253 * (state->mt[mti-1] ^ (state->mt[mti-1] >> 30)) + mti;

        /* See Knuth TAOCP Vol2. 3rd Ed. P.106 for multiplier. */
        /* In the previous versions, MSBs of the seed affect   */
        /* only MSBs of the array mt19937[].                        */
        /* 2002/01/09 modified by Makoto Matsumoto             */
    }
	state->mti=mti;
}

// Get the state position for the next seed
uint get_seed(mt19937_state* state)
{
    return state->mt[state->mti];
}

/**
Generates a random 64-bit unsigned integer using MT19937 RNG.

@param state State of the RNG to use.
*/
#define mt19937_ulong(state) ((((ulong)mt19937_uint(state)) << 32) | mt19937_uint(state))

/**
Generates a random float using MT19937 RNG.

@param state State of the RNG to use.
*/
#define mt19937_float(state) (mt19937_uint(state)*MT19937_FLOAT_MULTI)

/**
Generates a random double using MT19937 RNG.

@param state State of the RNG to use.
*/
#define mt19937_double(state) (mt19937_ulong(state)*MT19937_DOUBLE_MULTI)

/**
Generates a random double using MT19937 RNG. Generated using only 32 random bits.

@param state State of the RNG to use.
*/
#define mt19937_double2(state) (mt19937_uint(state)*MT19937_DOUBLE2_MULTI)


// Basic alias for random uniform generation
#define runif(state) mt19937_double(state)


double dnorm(double x, double m, double s)
{
	return exp(-.5 * pow((x - m)/s, 2.0)) / (s * SQ2PI);
};

double pnorm(double x, double m, double s)
{
	return .5 * (1 + erf((x - m) / (s * SQ2)));
};

// This is just an approximation of the inverse erf
// https://en.wikipedia.org/wiki/Error_function#Inverse_functions
double ierf(double z)
{
	double t1 = log(1 - pow(z, 2.0));
	double t2 = PI_A + (t1 / 2.0);
	return sign(z) * sqrt(
		sqrt(pow(t2, 2.0) - (t1 / ERF_A)) - t2
	);
};

double qnorm(double x, double m, double s)
{
	return m + s * SQ2 * ierf(2.0 * x - 1.0);
};

double rnorm(double m, double s, mt19937_state* rng_state)
{
	double rn = runif(*rng_state);
	return qnorm(rn, m, s);
};


void mcmc(
	__global double* post_buff,
	__global double* par_buff,
	__global int*    seed_buff,
	struct fn_args* args
)
{
	// The worker's global ID
	int gid = get_global_id();
	// The ratio for jumping
	double ratio, resolve;
	// Current and proposed posteriors
	double cur_posterior, prop_posterior;
	// current and proposed parameter values
	double cur_par[NPARS], prop_par[NPARS];
	// The standard deviation to use when jumping
	double jump_sd[NPARS];
	// The index values in the output buffer for r and mu
	int ri, pj, j;

	mt19937_state rng_state;
	set_seed(&rng_state, seed_buff[gid]);

	// Initialize some things
	// Set the current pars to the ones passed by args
	// Initialize the jumping distribution
	for (int p = 0; p < NPARS; p++) {
		cur_par[p] = args->par[p];
		jump_sd[p] = args->jump[p];
	}

	// Set the current posterior using these args
	cur_posterior = USERFN(*args);

	for (int i = 0; i < MCMC_ITER ; i++) {
		// Draw a random proposed next step
		for (int p = 0; p < NPARS; p++) {
			prop_par[p] = rnorm(cur_par[p], jump_sd[p], &rng_state);
		}
		// Assign the proposed parameters to the par
		args->par = prop_par;
		// The proposed posterior - The prior is built-in to this function
		prop_posterior = USERFN(*args);
		// Calculate the ratio
		ratio = exp(prop_posterior - cur_posterior);
		// Bound it to [0, 1]
		ratio = fmin(1.0, ratio);
		// Get a random uniform number to resolve the jump
		resolve = runif(&rng_state);
		/* If the ratio beats the random number, make the proposed
		* parameter the current parameter, and the proposed posterior the current
		* posterior */
		if (ratio > resolve) {
			cur_posterior = prop_posterior;
			for (int p = 0; p < NPARS; p++) cur_par[p] = prop_par[p];
		}
	}

	// For the parallel tempering approach, we don't care about intermediate
	// samples

	// Save the posterior
	post_buff[gid] = cur_posterior;
	// Save the sample
	j = gid * NPARS;
	for (int p = 0; p < (NPARS + 1); p++) {
		par_buff[j + p] = cur_par[p];
	}

	// reset the seed for this worker
	seed_buff[gid] = get_seed(&rng_state);

};

)";
