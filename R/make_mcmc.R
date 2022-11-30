mcmc_beta_sig <- "
void kernel mcmc (
  // first two args are mandatory
  global rtype* prior_out,
  global rtype* like_out,
  global rtype* par,
  global rtype* beta,
  global uint*  rng_state,
  global rtype* jump,
  // user args
"
mcmc_max_sig <- "
void kernel mcmc (
  // first two args are mandatory
  global rtype* prior_out,
  global rtype* like_out,
  global rtype* par,
  global uint*  rng_state,
  global rtype* jump,
  // user args
"

max_additional_arg <- "
  // Keep track of the beta value used in local exporation
  rtype bval = 1.0;
"
beta_additional_arg <- "
  // Keep track of the beta value used in local exporation
  rtype bval = beta[gid];
"

mcmc_code  <- "
    // Take the difference
    ratio   = final_proposed - final_current;
    // Get the min BEFORE exponentiation to avoid overflow
    ratio   = min((rtype) 0.0, ratio);
    // Then exponentiate
    resolve = runif(&s);
    resolve = log(resolve);

    if (isfinite(final_proposed)) {
      if (ratio > resolve) {
        current[0] = proposed[0];
        current[1] = proposed[1];
        for (int i = 0; i < NPAR; i++) {
          pars[i] = ppars[i];
        }
      }
    }
"

max_code  <- "
    // Here we only care about improving
    if (isfinite(final_proposed)) {
      if (final_proposed > final_current) {
        current[0] = proposed[0];
        current[1] = proposed[1];
        for (int i = 0; i < NPAR; i++) {
          pars[i] = ppars[i];
        }
      }
    }
"

dists <- "
#define PI 3.14159265358979
#define SQ2PI 2.506628274631
#define SQ2 1.4142135623731
#define ERF_A 0.147
#define PI_A 4.330746751

typedef float rtype;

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
	rtype den = log(powr((rtype)x, (rtype) (a - 1.0))) + log(powr((rtype)(1.0 - x), (rtype)(b - 1.0))) - lbeta(a, b);
	return(den);
};

void norm_to_lnnorm(rtype m, rtype s, rtype* out)
{
	rtype m2 = pown(m, 2);
	rtype s2 = pown(s, 2);

	out[0] = log(m2 / sqrt(m2 + s2));
	out[1] = sqrt(log(1 + (s2 / m2)));
}

// This is defined in terms of the mean and standard deviation of the log-normal distribution
rtype dlnorm(rtype x, rtype m, rtype s)
{

	rtype p[2];
	norm_to_lnnorm(m, s, p);

	rtype o = (1 / (x * p[1] * SQ2PI));
	rtype n = log(x) - p[0];
	n = -n * n;
	n = exp(n / (2 * p[1] * p[1]));

	o = o * n;

	return o;
};

// Inverse-Gamma density function
rtype digamma(rtype x, rtype a, rtype b) {
	int sign;
	rtype v = lgamma_r(a, &sign);
	rtype out = a * log(b) - (sign * v) - (a + 1) * log(x) - (b / x);
	return(exp(out));
}
"

mcmc_pieces <- list(
  # First begins with mandatory stuff, and needs double columns
  # and integer columns appended
  # Piece 1
"void kernel mcmc (
  // first two args are mandatory
  global rtype* prior_out,
  global rtype* like_out,
  global rtype* par,
  global rtype* beta,
  global uint*  rng_state,
  global rtype* jump,
  // user args
",
  # Second piece continuts until the naming of the user defined function
  # Piece 2
  ")
{
  // The id for this worker
  int gid  = get_global_id(0);
  // Initialize the rng state
  state s = {
    rng_state[gid]
  };

  // The parameter vector for this model
  rtype pars[NPAR], ppars[NPAR];
  for (int i = 0; i < NPAR; i++) {
    pars[i] = par[gid * NPAR + i];
  }

  // Some algebra needs to happen to the proposed, so it happens here
  rtype final_proposed, final_current, resolve, ratio;

  // Keep track of the proposed and current prior and posterior
  rtype proposed[2];
  rtype current[2] = {
    prior_out[gid],
    like_out[gid],
  };

  if (gid == 0) printf(\"prior %f\\n\", prior_out[0]);

  // Ensure we're dealing with real numbers here
  current[0] = isnan(current[0]) ? -FLT_MAX : current[0];
  current[1] = isnan(current[1]) ? -FLT_MAX : current[1];

",

  # Piece 3
  # Here we define the user function. I'm going to do a regex substitution, to
  # avoid some other unneccessary stuff. Needs to have the double and integer
  # columns appended.
"

  barrier(CLK_LOCAL_MEM_FENCE);

  for (int iter = 0; iter < MCMC_RUNS; iter++) {
    // Draw proposals from a random normal distribution
    for (int i = 0; i < NPAR; i++) {
      ppars[i] = rnorm(&s, pars[i], jump[i]);
    }
    // The user-defined function
    @@function_name@@ (
      // first two args are mandatory
      proposed,
      ppars,
      // user args
",
  # Piece 4
  # Final piece doesn't need any work
"
    );

    final_proposed = proposed[0] + bval * proposed[1];
    final_current  = current[0]  + bval * current[1];
",

# Piece 5, this is algorithm stuff
"
    // Take the difference
    ratio   = final_proposed - final_current;
    // Get the min BEFORE exponentiation to avoid overflow
    ratio   = min((rtype) 0.0, ratio);
    // Then exponentiate
    resolve = runif(&s);
    resolve = log(resolve);

    if (isfinite(final_proposed)) {
      if (ratio > resolve) {
        current[0] = proposed[0];
        current[1] = proposed[1];
        for (int i = 0; i < NPAR; i++) {
          pars[i] = ppars[i];
        }
      }
    }
",

# Piece 6
# back to normal
"
  }

  if (gid == 0) printf(\"prior %f\\n\", current[0]);
  if (gid == 0) printf(\"like %f\\n\", current[1]);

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

get_mcmc_cnames <- function(n, type = "double", name = "double", spaces = 2, prefix = "global") {
  if (n == 0) {
    return(NULL)
  }
  spaces <- paste(rep(" ", spaces), collapse = "")
  out <- paste0(name, seq_len(n))
  if (prefix != "") {
    out <- paste0(spaces, prefix, " ", type, "* ", out)
  } else {
    out <- paste0(spaces, out)
  }
  out <- paste(out, collapse = ",\n")
  out
}

get_dinames <- function(nitems, spaces = 2, add_scope = TRUE) {

  gscope <- ifelse(add_scope, "global", "")
  lscope <- ifelse(add_scope, "global", "")

  us <- ifelse(add_scope, "_", "")

  gdnames <- get_mcmc_cnames(nitems[["global"]][["double"]], "rtype", "gd",  spaces, gscope)
  ginames <- get_mcmc_cnames(nitems[["global"]][["int"]],    "int",    "gi",  spaces, gscope)
  ldnames <- get_mcmc_cnames(nitems[["local"]][["double"]],  "rtype", paste0(us, "ld"), spaces, lscope)
  linames <- get_mcmc_cnames(nitems[["local"]][["int"]],     "int",    paste0(us, "li"), spaces, lscope)

  dinames <- paste(c(gdnames, ginames, ldnames, linames), collapse = ",\n")
  dinames
}

dat_nitems <- function(dat) {
  v <- c("global", "local")
  o <- lapply(v, function(p) {
    v <- c("double", "int")
    o <- lapply(v, function(type) {
      length(dat[[p]][[type]])
    })
    names(o) <- v
    o
  })
  names(o) <- v
  o
}

global_to_local <- function(dat, type = "double") {
  out <- c()
  s <- paste(rep(" ", 2), collapse = "")
  v <- ifelse(type == "double", "ld", "li")
  rt <- ifelse(type == "double", "rtype", "int")
  count <- 0
  for (ldat in dat$local[[type]]) {
    count <- count + 1
    l <- length(ldat)
    o <- paste0(s, "local ", rt, " ", v, count, "[", l, "];\n")
    o <- paste0(o, s, "for(int i = 0; i < ", length(ldat), "; i++) {\n")
    o <- paste0(o, s, s, v, count, "[i] = _", v, count, "[i];\n")
    o <- paste0(o, s, "}\n")

    out <- c(out, o)
  }
  out <- paste(out, collapse = "\n")
  out
}

# Make the mcmc kernel to export as OpenCL
make_mcmc_kern <- function(dat, fn, max_kern = FALSE) {

  nitems <- dat_nitems(dat)

  # Make sure the signature is correct
  dinames <- get_dinames(nitems, spaces = 2, add_scope = TRUE)

  if (max_kern) {
    algo_piece <- max_code
    sig_piece  <- mcmc_max_sig
    add_piece <- max_additional_arg
  } else {
    algo_piece <- mcmc_code
    sig_piece  <- mcmc_beta_sig
    add_piece <- beta_additional_arg
  }

  code    <- paste0(sig_piece, dinames, "\n")
  code    <- paste0(code, mcmc_pieces[[2]])
  code    <- paste0(code, add_piece)

  code    <- paste0(code, "\n", global_to_local(dat, "double"))
  code    <- paste0(code, "\n", global_to_local(dat, "int"))


  # Add the user function arguments
  dinames <- get_dinames(nitems, spaces = 6, add_scope = FALSE)
  code <- paste0(
    code,
    "\n",
    gsub(
      pattern = "@@function_name@@",
      replacement = fn,
      x = mcmc_pieces[[3]]
    ),
    dinames,
    mcmc_pieces[[4]],
    algo_piece,
    mcmc_pieces[[6]]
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
