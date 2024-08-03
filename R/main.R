set_default <- function(cfg, name, value) {
  cn <- names(cfg)
  if (! name %in% cn) {
    cfg[[name]] <- value
  }
  cfg
}

get_nchains <- function(config) {
  chains <- sum(unlist(lapply(config$device_list, "[[", "work_items")))
  chains
}

check_config_terms <- function(config) {
  # Some terms are required in the config
  required_cfg <- c("draws", "fn", "device_list", "algo")
  check <- ! required_cfg %in% names(config)

  if (any(check)) {
    msg <- paste0("Some required config items are missing:\n")
    msg <- paste0(
      msg,
      paste(
        names(config)[! names(config) %in% required_cfg],
        collapse = ",\n"
      )
    )
    stop(msg)
  }

  # Some terms are forbidden in the config
  forbidden_cfg <- c("nrows", "npar")
  if (any(names(config) %in% forbidden_cfg)) {
    msg <- paste0("Some config items are forbidden:\n")
    msg <- paste0(
      msg,
      paste(
        names(config)[names(config) %in% forbidden_cfg],
        collapse = ",\n"
      )
    )
    stop(msg)
  }

  # Some names for the function are impermissible
  forbidden_fname <- c(
    "mhmc", "gibbs",
    "state",
    "dnorm", "ldnorm", "pnorm", "ierf", "qnorm", "rnorm",
    "lbeta", "ldbeta", "ldbeta_alt", "pbeta", "norm_to_lnorm",
    "dlnorm", "ldigamma")
  if (config$fn %in% forbidden_fname)
    stop("You can't name your function mhmc or gibbs")
}

check_init <- function(init, config) {
  # How many chains are being run
  chains <- get_nchains(config)
  chains_per_super      <- chains / config$super_chains
  chain_super_remainder <- chains %% config$super_chains

  if (chain_super_remainder != 0) {
    stop(paste(
      "The number of `work_items` needs to be a multiple of the number of `super_chains`.",
      "In `config$device_list` you have ", chains, " chains, but in `config$super_chains` you have",
      config$super_chains, ", thus a remainder of ", chain_super_remainder, "."
    ))
  }

  # The initial paramters need to be a list or numeric vector
  if (is.list(init)) {
    numeric_check <- all(unlist(lapply(init, is.vector, mode = "numeric")))
    finite_check  <- all(unlist(lapply(init, is.finite)))
    length_check  <- unlist(lapply(init, length))
    length_check  <- all(length_check[1] == length_check)
    schain_check  <- length(init) == config$super_chains

    if (!numeric_check) {
      stop("If `init` is a list, all elements must be numeric. Some were not.")
    }
    if (!length_check) {
      stop("If `init` is a list, all elements must be the same length. They are not.")
    }
    if (!finite_check) {
      stop("If `init` is a list, all elements must be finite numeric vectors. Some vectors have non-finite elements.")
    }
    if (!schain_check) {
      msg <- paste0(
        "If `init` is a list, it needs to be of the same length as the",
        " number of `config$super_chains`. `init` length is ", length(init),
        " and `config$super_chains` is ", config$super_chains, ".")
      stop(msg)
    }
    # Expand chains out
    init <- lapply(init, function(ii) rep(ii, chains_per_super))
    init <- unlist(init)

  } else if (is.vector(init, mode = "numeric")) {
    finite_check  <- all(is.finite(init))
    if (!finite_check) {
      stop("If `init` is a vector, all elements must be finite. Some elements were non-finite.")
    }
    # Expand the init vector for all chains
    init <- rep(init, chains)
  } else {
    stop("`init` needs to be a list of equal sized numeric vectors, or a numeric vector")
  }
  init
}

get_adapt_schedule <- function(config) {
  adapt_steps <- config$adapt_steps
  skip <- config$skip

  if (adapt_steps == 0) {
    list(c(0, 0))
  } else if (skip >= (adapt_steps * 2)) {
    step_size <- skip / (adapt_steps * 2)
    lapply(2 * seq_len(adapt_steps), function(i) {
      start <- (i - 2) * step_size + 1
      end   <- (i - 1) * step_size
      round(c(start, end))
    })
  } else {
    warning("Not enough adapt_steps for this number of draws, adapting for first half of draws")
    list(c(1, ceiling(skip / 2)))
  }
}

clean_config <- function(config, init, init_sd) {
  # Check that certain elements are in the config, some are not
  check_config_terms(config)
  # How many chains are being run
  chains <- get_nchains(config)
  # Some things are optional
  # Some optional things have requirements still
  # Which parameter to monitor in the output
  config <- set_default(config, "show_sd",    0)
  # How often do we show the output of the iterations
  config <- set_default(config, "show_every", 1)
  # The multiplier of the parameter standard deviation to get the jump vector
  config <- set_default(config, "sd_mult",    1)
  # How many times should the gibbs sampler loop on the device. Jump vector is
  # not updated between runs, and only the values of the last run is saved.
  config <- set_default(config, "mcmc_runs",  1)
  # Keep every iteration that is a multiple of this number passed the skip
  # iterations
  config <- set_default(config, "keep_every", 1)
  # This is the "warmup" iterations that aren't considered for collection
  config <- set_default(config, "skip",       100)

  # How much to scale the sqrt of the covmat by when adjusting it?
  config <- set_default(config, "cmat_mult",  c(1, 2.4))
  # Should the adaptive jump rule be applied to ALL iterations?
  config <- set_default(config, "adapt_steps", 4)
  config <- set_default(config, "adapt_schedule", get_adapt_schedule(config))

  # Should we be using the inter-chain mean as the mean of the multivariate
  # normal proposal distribution?
  config <- set_default(config, "use_mean", 0)
  config <- set_default(config, "mean_frac", 500)
  # Initialize the iter_info vector based on use mean and the adapt_schedule,
  # this actually isn't able to be set by the user, I can't think of a reason
  # to leave it up to the user.

  # [1] is the iteration number, so always 1
  # [2] is whether or not to use the mean. This only happens with "use_mean",
  # and needs a default to 1 if the adapt_schedule starts at iteration 1,
  # otherwise this will be set by the adapt_schedule in the full mcmc function
  # [3] is 1000x the fraction of the distance between the calculated means and
  # the current state to use for the proposal distribution
  iter_info <- config$use_mean == 1 && min(unlist(config$adapt_schedule)) == 1
  config$iter_info <- c(1, ifelse(iter_info, 1, 0), config$mean_frac)

  # A list of constants to pass to the kernels
  config <- set_default(config, "constants",  list())
  config <- set_default(config, "super_chains", chains)

  config$chains <- chains

  # how many chains are being collected
  config <- set_default(config, "collect_chains", chains)
  # can't collect more chains than there are ones that are run
  config$collect_chains <- min(config$collect_chains, chains)

  # Check that the init argument is Fine
  init <- check_init(init, config)

  # We need to know the number of parameters often
  npar  <- length(init) / chains
  njump <- length(init_sd)

  # The jump and init vectors need to be the same size
  if (npar != njump) {
    stop("Initial parameters and Jump vector are not the same length")
  }

  config <- set_default(config, "batches", rep(1, npar))
  config <- set_default(config, "sampler", rep("mcmc", length(config$batches)))

  sbatch   <- sum(config$batches)
  nbatches <- length(config$batches)
  lsampler <- length(config$sampler)
  if (sbatch < npar) {
    stop("The specified batches vector sums to less than the total number of parameters")
  } else if (sbatch > npar) {
    stop("The specified batches vector sums to more than the number of parameters, you need to fix this.")
  }

  if (lsampler < nbatches) {
    stop("The specified sampler vector is smaller than the batches vector")
  } else if (lsampler > nbatches) {
    stop("The specified sampler vector is longer than the number of batches, you need to fix this.")
  }

  # Figure out the total size of the covariance related lower triangle matricies
  config$cov_vec_size <-  sum(sapply(config$batches, function(bnum) bnum * (bnum + 1) / 2))

  # we actually want a uint vector to pass around in C++
  config$sampler <- ifelse(config$sampler == "mcmc", 0, 1)
  # This needs to be 0-1
  config$adapt_all <- ifelse(config$adapt_all, 1, 0)

  # Some things need to be overwritten
  config$npar  <- npar
  config$constants[["NBATCHES"]] <- length(config[["batches"]])

  # we want the mean_init as well
  minit <- rep(0, npar)

  for (j in seq_len(npar)) {
    cv2 <- seq(from = j, to = chains * npar, by = npar)
    minit[j]<- mean(init[cv2])
  }

  return(list(config = config, init = init, minit = minit))
}

code_creator <- function(config, kernel_code, dat, algo) {
  # Some names are going to be overwritten, just stop the user here. I could
  # warn them, but they shouldn't be doing this and probably don't mean to be.
  constants <- config$constants
  nc <- names(constants)
  reserved_constants <- c("NPAR", "MCMC_RUNS", "BATCHMAX", "BATCHA")
  if (any(nc %in% reserved_constants)) {
    msg <- paste0("The following names cannot be used as constants:\n")
    msg <- paste0(msg, paste(nc[nc %in% reserved_constants], collapse = ",\n"))
    stop(msg)
  }
  # Anyway, let's add a few more
  mbatches <- max(config$batches)

  constants["NPAR"]           <- config$npar
  constants["MCMC_RUNS"]      <- config$mcmc_runs
  constants["BATCHMAX"]       <- mbatches
  constants["BATCH_TRIANGLE"] <- mbatches * (mbatches + 1)/2

  # The kernel_code can be a file name
  if (file.exists(kernel_code)) {
    kernel_code <- get_file(kernel_code)
  }

  # Get the mhmc or gibbs file
  fname <- system.file(package = "rcocl", paste0("dists.c"))
  dists  <- readLines(fname)
  dists  <- paste(dists, collapse = "\n")

  # Generate the kernel code
  code <- c(
    # Make define statements
    make_defines(constants),
    # Add code for distributions
    dists,
    # Add in the user code,
    kernel_code,
    # Make the kernel code
    make_mcmc_kern(
      dat,
      config$fn,
      algo
    )
  )
  code <- paste(code, collapse = "\n\n")

  # Write out the file for debugging purposes
  fname <- "./full.cl"
  fconn <- file(fname, open = "w")
  writeLines(text = code, con = fconn, sep = "")
  close(fconn)

  checksum <- tools::md5sum(fname)
  file.rename(from = fname, to = paste0(checksum, ".cl"))

  list(code = code, md5 = checksum)
}

# Turn the init_sd vector into a vector holding the covariance information
# initially assuming that parameters are not correlated
get_covinfo <- function(init_sd, batches) {
  # Pre-allocate just because it can get large
  invcov    <- vector("numeric", length = sum(batches * (batches + 1)/2))
  cholesky  <- vector("numeric", length = sum(batches * (batches + 1)/2))
  logdet    <- vector("numeric", length = length(batches))
  # This can get large for a large batch
  diag_index <- cumsum(1:max(batches))
  # Each batch defines a covariance matrix, there is no covariance between batches
  par_end <- 0
  # Accumulate the number of elements in the batches so we know where to place them in the vector
  vec_pos_accum <- 0

  for (bi in seq_along(batches)) {
    batch <- batches[bi]
    par_start <- par_end + 1
    par_end   <- par_start + batch - 1

    # The covariance matrix
    covmat  <- diag(init_sd[par_start:par_end]^2, nrow = batch, ncol = batch)
    # The Choleskey decomposition
    cholmat <- t(chol(covmat))
    # The inverse of the covariance matrix
    invcovmat <- solve(covmat)
    # The log-determinant of the covariance matrix
    logdet[bi] <- determinant(covmat, logarithm = TRUE)$modulus

    for (row in 1:batch) {
      vec_pos <- vec_pos_accum + row * (row + 1) / 2
      invcov[vec_pos] <- invcovmat[row, row]
      cholesky[vec_pos] <- cholmat[row, row]
    }
    vec_pos_accum <- vec_pos_accum + batch * (batch + 1) / 2
  }

  out <- list(invcov = invcov, cholesky = cholesky, logdet = logdet)
  out
}

# Check if the binary for this source file exists, if so indicate that it should be used
check_for_binaries <- function(codeinfo, config) {
  device_list <- lapply(config$device_list, function(dlist) {
    fname <- paste0(codeinfo$md5, "_", dlist$plat_num, "_", dlist$dev_num, ".bin")
    if (file.exists(fname)) {
      dlist$use_bin <- 1
    } else {
      dlist$use_bin <- 0
    }
    dlist
  })
  config$device_list <- device_list
  config
}

#' @title Run MCMC sampler on gpu
#' @param kernel_code The code, or file, for the kernel
#' @param config      A list of configuration items
#' @param init        The initial parameters
#' @param init_sd     The jump standard deviations
#' @param dat         Double precision data
#' @export gpu_mcmc
gpu_mcmc <- function(
  kernel_code,
  config,
  init,
  init_sd,
  dat
) {

  # Get a config with everythin we need
  clean_conf <- clean_config(config, init, init_sd)
  config <- clean_conf$config
  init   <- clean_conf$init
  minit  <- clean_conf$minit

  # Get the initial inverse covariance, cholesky decomposition, and log-determinant
  covinfo <- get_covinfo(init_sd, config$batches)

  # Get the code
  codeinfo <- code_creator(config, kernel_code, dat, algo = config["algo"])

  # Figure out if the compiled binaries are present
  config <- check_for_binaries(codeinfo, config)

  # Collect the samples
  out <- full_mcmc(
    codeinfo = codeinfo,
    config = config,
    init = init,
    init_mean = minit,
    covinfo = covinfo,
    dat = dat
  )

  # Name the output columns
  pnames <- names(init)[1:config$npar]
  stat_names <- c()
  for (pn in pnames) {
    stat_names <- c(stat_names, paste0(pn, c("_m", "_s", "_a")))
  }

  out[["stats"]] <- as.data.frame(out[["stats"]])
  colnames(out[["stats"]]) <- c("iter", "posterior_m", "posterior_s", stat_names)

  out[["samples"]] <- as.data.frame(out[["samples"]])
  colnames(out[["samples"]]) <- c("iter", "chain", "posterior", pnames)

  # We also want to return the final, full, config
  out$config <- config

  out
}
