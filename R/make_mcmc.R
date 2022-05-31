
dists <- "
#define PI 3.14159265358979
#define SQ2PI 2.506628274631
#define SQ2 1.4142135623731
#define ERF_A 0.147
#define PI_A 4.330746751

typedef double rtype;

// I'm keeping this as a separate type for clarity
typedef struct state {
	uint x;
} state;

typedef struct pp {
	rtype prior;
	rtype post;
} pp;

// From Xorshift RNGs
// George Marsaglia
rtype runif(state* s) {
	uint x = s->x;
	// Note these are all prime
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	// The runif function self-updates the state
	s->x = x;
	// x is a uint, we want a double, so divide by the maximum uint
	return((rtype) x / UINT_MAX);
};

rtype dnorm(rtype x, rtype m, rtype s)
{
	return exp(-.5 * pow((rtype)(x - m)/s, (rtype)2.0)) / (s * SQ2PI);
};

rtype pnorm(rtype x, rtype m, rtype s)
{
	return .5 * (1 + erf((x - m) / (s * SQ2)));
};

// This is just an approximation of the inverse erf
// https://en.wikipedia.org/wiki/Error_function#Inverse_functions
rtype ierf(rtype z)
{
	rtype t1 = log(1 - pow((rtype)z, (rtype)2.0));
	rtype t2 = PI_A + (t1 / 2.0);
	return sign(z) * sqrt(
		sqrt(pow((rtype)t2, (rtype)2.0) - (t1 / ERF_A)) - t2
	);
};

rtype qnorm(rtype x, rtype m, rtype s)
{
	return m + s * SQ2 * ierf(2.0 * x - 1.0);
};

rtype rnorm(state* s, rtype mean, rtype sd)
{
	rtype ru = runif(s);
	return qnorm(ru, mean, sd);
};

rtype lbeta(rtype a, rtype b)
{
	return lgamma(a) + lgamma(b) - lgamma(a + b);
};

rtype ldbeta(rtype x, rtype a, rtype b)
{
	rtype den = log(powr((rtype)x,(rtype) a - 1.0)) + log(powr((rtype)1 - x, (rtype)b - 1.0)) - lbeta(a, b);
	return(den);
};

void norm_to_lnnorm(double m, double s, double* out)
{
	double m2 = pown(m, 2);
	double s2 = pown(s, 2);

	out[0] = log(m2 / sqrt(m2 + s2));
	out[1] = sqrt(log(1 + (s2 / m2)));
}

// This is defined in terms of the mean and standard deviation _of the log-normal distribution_
double dlnorm(double x, double m, double s)
{

	double p[2];
	norm_to_lnnorm(m, s, p);

	double o = (1 / (x * p[1] * SQ2PI));
	double n = log(x) - p[0];
	n = -n * n;
	n = exp(n / (2 * p[1] * p[1]));

	o = o * n;

	return o;
};
"

mcmc_pieces <- list(
  # First begins with mandatory stuff, and needs double columns
  # and integer columns appended
"void kernel mcmc (
  // first two args are mandatory
  __global double* prior_out,
  __global double* like_out,
  __global double* par,
  __global double* beta,
  __global uint*   rng_state,
  __global double* jump,
  // user args
",
  # Second piece continuts until the naming of the user defined function
  ")
{
  // The id for this worker
  int gid  = get_global_id(0);
  // Initialize the rng state
  state s = {
    rng_state[gid]
  };

  // Keep track of the beta value used in local exporation
  double bval = beta[gid];

  // The parameter vector for this model
  double pars[NPAR], ppars[NPAR];
  for (int i = 0; i < NPAR; i++) {
    pars[i] = par[gid * NPAR + i];
  }

  // Some algebra needs to happen to the proposed, so it happens here
  double final_proposed, final_current, resolve, ratio;

  // Keep track of the proposed and current prior and posterior
  double proposed[2];
  double current[2] = {
    prior_out[gid],
    like_out[gid],
  };

  // Ensure we're dealing with real numbers here
  current[0] = isnan(current[0]) ? -FLT_MAX : current[0];
  current[1] = isnan(current[1]) ? -FLT_MAX : current[1];

  for (int iter = 0; iter < MCMC_RUNS; iter++) {

    // Draw proposals from a random normal distribution
    for (int i = 0; i < NPAR; i++) {
      ppars[i] = rnorm(&s, pars[i], jump[i]);
    }
",
  # Here we define the user function. I'm going to do a regex substitution, to
  # avoid some other unneccessary stuff. Needs to have the double and integer
  # columns appended.
"
    // The user-defined function
    @@function_name@@ (
      // first two args are mandatory
      proposed,
      ppars,
      // user args
",
  # Final piece doesn't need any work
"
    );

    final_proposed = proposed[0] + bval * proposed[1];
    final_current  = current[0]  + bval * current[1];

    // Take the difference
    ratio   = final_proposed - final_current;
    // Get the min BEFORE exponentiation to avoid overflow
    ratio   = min((double) 0.0, ratio);
    // Then exponentiate
    ratio   = exp(ratio);
    resolve = runif(&s);

    if (ratio > resolve) {
      current[0] = proposed[0];
      current[1] = proposed[1];
      for (int i = 0; i < NPAR; i++) {
        pars[i] = ppars[i];
      }
    }
  }

  // reset the state
  rng_state[gid] = s.x;

  // Record the latest parameters
  for (int i = 0; i < NPAR; i++) {
    par[gid * NPAR + i] = pars[i];
  }

  // Recod the prior and likelihood separately
  prior_out[gid] = current[0];
  like_out[gid]  = current[1];
}
")

get_mcmc_cnames <- function(n, p = "double", spaces = 2, add_global = TRUE) {
  spaces <- paste(rep(" ", spaces), collapse = "")
  out <- paste0(p, seq_len(n))
  if (add_global) {
    out <- paste0(spaces, "__global ", p, "* ", out)
  } else {
    out <- paste0(spaces, out)
  }
  out <- paste(out, collapse = ",\n")
  out
}

get_dinames <- function(dcols, icols, spaces = 2, add_global = TRUE) {
  dnames  <- get_mcmc_cnames(dcols, "double", spaces, add_global)
  inames  <- get_mcmc_cnames(icols, "int", spaces, add_global)
  dinames <- paste(c(dnames, inames), collapse = ",\n")
  dinames
}

# Make the mcmc kernel to export as OpenCL
make_mcmc_kern <- function(dcols, icols, fn) {

  # Make sure the signature is correct
  dinames <- get_dinames(dcols, icols, 2)
  code    <- paste0(mcmc_pieces[[1]], dinames, "\n")

  code <- paste0(code, mcmc_pieces[[2]])

  dinames <- get_dinames(dcols, icols, 6, FALSE)
  code <- paste0(
    code,
    "\n",
    gsub(
      pattern = "@@function_name@@",
      replacement = fn,
      x = mcmc_pieces[[3]]
    ),
    dinames,
    mcmc_pieces[[4]]
  )

  code
}

# Make define statements programatically
define <- function(name, value) {
  paste0("#define ", toupper(name), " ", value)
}

make_defines <- function(cfg) {
  options(digits = 10)
  out <- c()
  for (i in names(cfg)) {
    out <- c(out, define(i, cfg[[i]]))
  }
  paste(out, collapse = "\n")
}

get_file <- function(fnames = c()) {
  flines <- c()

  for (fn in fnames) {
    fconn <- file(description = fn, open = "r")
    lines <- readLines(con = fconn)
    lines <- paste(lines, collapse = "\n")
    lines <- paste0("\n", lines, "\n")
    close(fconn)

    flines <- paste(flines, lines, collapse = "\n\n")
  }

  fconn <- file("full.c", open = "w")
  writeLines(text = flines, con = fconn, sep = "")
  close(fconn)

  flines
}
