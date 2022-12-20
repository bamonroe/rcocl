gen_fsig <- function(fn, dat) {
  nitems <- dat_nitems(dat)
  fsig <- "
    // The user-defined function
    @@function_name@@ (
      // first two args are mandatory
      proposed,
      ppars,
      // user args
"
  fsig <- paste0(
    gsub(pattern = "@@function_name@@",
      replacement = fn,
      x = fsig),
    get_dinames(nitems, spaces = 6, add_scope = FALSE),
    ");\n")
  fsig
}

get_sig <- function(algo) {
  if (algo %in% c("max", "full")) {
    mcmc_sigs[["mcmc"]]
  } else {
    mcmc_sigs[["beta"]]
  }
}
mcmc_sigs <- list(
  beta = "
  void kernel mcmc (
  // first two args are mandatory
  global rtype* prior_out,
  global rtype* like_out,
  global rtype* par,
  global rtype* beta,
  global uint*  rng_state,
  constant rtype* jump,
  // user args
",
  mcmc = "
void kernel mcmc (
  // first two args are mandatory
  global rtype* prior_out,
  global rtype* like_out,
  global rtype* par,
  global uint*  rng_state,
  constant rtype* jump,
  global rtype* accept,
  // user args
"
)

get_algo <- function(algo) {
  if (algo %in% c("beta", "full")) {
    algo_pieces[["mcmc"]]
  } else {
    algo_pieces[["max"]]
  }
}
algo_pieces <- list(
  mcmc = "
    // Take the difference
    ratio   = final_proposed - final_current;
    // Get the min BEFORE exponentiation to avoid overflow
    ratio   = min((rtype) 0.0, ratio);
    // Then exponentiate
    resolve = runif(&s);
    resolve = log(resolve);

      if (ratio > resolve) {
        current[0] = proposed[0];
        current[1] = proposed[1];
        for (int i = 0; i < NPAR; i++) {
          pars[i] = ppars[i];
        }
        aavg += 1.0 / MCMC_RUNS;
      }
",
  max = "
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
)



pre_algo <- list(
  beta = function(dat, fn) {
    "\n// Keep track of the beta value used in local exporation
      rtype bval = beta[gid];
      rtype aavg = 0;\n"
  },
  full = function(dat, fn) {
    "\n// Keep track of the beta value used in local exporation
      rtype bval = 1.0;
      rtype aavg = 0;\n"
  },
  max = function(dat, fn) {
    max_additional_arg <- "
      // Keep track of the beta value used in local exporation
      rtype bval = 1.0;
      // Draw proposals from a random normal distribution
      if (gid > 0) {
        for (int i = 0; i < NPAR; i++) {
          ppars[i] = rnorm(&s, pars[i], jvec[i]);
        }"
    fsig <- gen_fsig(fn, dat)
    add_piece <- paste(c(max_additional_arg, fsig), collapse = "\n")
    add_piece <- paste(add_piece, "
    current[0] = proposed[0];
    current[1] = proposed[1];
    for (int i = 0; i < NPAR; i++) {
      pars[i] = ppars[i];
    }\n", collapse = "\n")
    add_piece <- paste(add_piece, "\n", "  }\n", collapse = "")
    add_piece
  }
)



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

mcmc_common <- list(
  post_sig = ")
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

  // The jump vector for this model
  rtype jvec[NPAR];
  for (int i = 0; i < NPAR; i++) {
    jvec[i] = jump[gid * NPAR + i];
  }

  // Some algebra needs to happen to the proposed, so it happens here
  rtype final_proposed, final_current, resolve, ratio;

  // Keep track of the proposed and current prior and posterior
  rtype proposed[2];
  rtype current[2] = {
    prior_out[gid],
    like_out[gid],
  };

  // Ensure we're dealing with real numbers here
  current[0] = isnan(current[0]) ? -FLT_MAX : current[0];
  current[1] = isnan(current[1]) ? -FLT_MAX : current[1];\n\n",
  local_barrier = "barrier(CLK_LOCAL_MEM_FENCE);\n",
  open_iter = "\n
  for (int iter = 0; iter < MCMC_RUNS; iter++) {
    // Draw proposals from a random normal distribution
    for (int i = 0; i < NPAR; i++) {
      ppars[i] = rnorm(&s, pars[i], jvec[i]);
    }\n",
  # Piece 4
  # Final piece doesn't need any work
  post_user = "\nfinal_proposed = proposed[0] + bval * proposed[1];
    final_current  = current[0]  + bval * current[1];\n",
  return = "\n}

  // reset the state
  rng_state[gid] = s.x;

  // Record the latest parameters
  for (int i = 0; i < NPAR; i++) {
    par[gid * NPAR + i] = pars[i];
  }

  // Recod the prior and likelihood separately
  prior_out[gid] = current[0];
  like_out[gid]  = current[1];
  accept[gid] = aavg;
}"
)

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

  // Ensure we're dealing with real numbers here
  current[0] = isnan(current[0]) ? -FLT_MAX : current[0];
  current[1] = isnan(current[1]) ? -FLT_MAX : current[1];

",

  # Piece 3
  # Here we define the user function. I'm going to do a regex substitution, to
  # avoid some other unneccessary stuff. Needs to have the double and integer
  # columns appended.
"

  for (int iter = 0; iter < MCMC_RUNS; iter++) {
    // Draw proposals from a random normal distribution
    for (int i = 0; i < NPAR; i++) {
      ppars[i] = rnorm(&s, pars[i], jvec[i]);
    }
  ",
  # Piece 4
  # Final piece doesn't need any work
"
    final_proposed = proposed[0] + bval * proposed[1];
    final_current  = current[0]  + bval * current[1];
",

# Piece 5
# back to normal
"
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

  gscope <- ifelse(add_scope, "constant", "")
  lscope <- ifelse(add_scope, "constant", "")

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
make_mcmc_kern <- function(dat, fn, algo) {

  # The user-provided function signature
  fsig <- gen_fsig(fn, dat)

  # This gives the remaining part of the signature made
  # up of the user supplied arguments
  dinames <- get_dinames(dat_nitems(dat), spaces = 2, add_scope = TRUE)
  # Which mcmc main signature are we using?
  code    <- paste0(get_sig(algo), dinames, "\n")

  # Always followed by some boilerplate
  code    <- paste0(code, mcmc_common[["post_sig"]])
  # Add in the code to copy global values to local mem
  code    <- paste0(code, "\n", global_to_local(dat, "double"))
  code    <- paste0(code, "\n", global_to_local(dat, "int"))
  # Followed by a barrior to make sure it has all synced
  code    <- paste0(code, "\n", mcmc_common[["local_barrier"]])

  # Sometimes extra code is needed before the algorithm is called
  code    <- paste0(code, pre_algo[[algo]](dat, fn))

  # Open the iteration block
  code <- paste0(code, "\n", mcmc_common[["open_iter"]])
  # Add the user defined function
  code <- paste0(code, "\n", fsig)
  code <- paste0(code, "\n", mcmc_common[["post_user"]])
  code <- paste0(code, "\n", get_algo(algo))
  code <- paste0(code, "\n", mcmc_common[["return"]])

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
