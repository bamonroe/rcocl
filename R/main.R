#' @title Run MCMC sampler on gpu
#' @param kernel_code The code, or file, for the kernel
#' @param config      A list of configuration items
#' @param init        The initial parameters
#' @param jump        The jump standard deviations
#' @param ddat        Double precision data
#' @param idat        Integer data
#' @export gpu_mcmc
gpu_mcmc <- function(
  kernel_code,
  config,
  init,
  jump,
  ddat,
  idat
) {

  # Some terms are required in the config
  required_cfg <- c("draws", "fn", "mcmc_runs")
  if (any(! names(config) %in% required_cfg)) {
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

  # Some names for the function are impermissible
  if (config$fn == "mcmc") stop("You can't name your function mcmc")
  # The data needs to be a matrix
  if (! is.matrix(ddat)) stop("ddat must be a numeric matrix")
  if (! is.matrix(idat)) stop("idat must be a matrix")
  # The initial paramters need to be a numeric vector
  if (! is.vector(init, mode = "numeric")) {
    stop("init needs to be a numeric vector")
  }
  # We need to know the number of parameters often
  npar <- length(init)

  # Coerce idat to be an integer matrix
  idat <- t(apply(idat, 2, as.integer))
  # Need to have the same number of rows
  if (nrow(idat) != nrow(ddat)) {
    stop("idat and ddat need to have the same number of rows")
  }

  # The kernel_code can be a file name
  if (file.exists(kernel_code)) {
    kernel_code <- get_file(kernel_code)
  }

  # Some names are going to be overwritten, just stop the user here. I could
  # warn them, but they shouldn't be doing this and probably don't mean to be.
  constants <- config$constants
  nc <- names(constants)
  reserved_constants <- c("NPAR", "MCMC_RUNS")
  if (any(nc %in% reserved_constants)) {
    msg <- paste0("The following names cannot be used as constants:\n")
    msg <- paste0(msg, paste(nc[nc %in% reserved_constants], collapse = ",\n"))
    stop(msg)
  }
  # Anyway, let's add a few more
  constants["NPAR"]      <- npar
  constants["MCMC_RUNS"] <- config$mcmc_runs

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
      ncol(ddat),
      ncol(icols),
      config$fn
    )
  )

  samples <- par_temp(
    kernel_code = code,
    config = config,
    init = pars,
    jump = jump,
    ddat = ddat,
    idat = idat
  )

  samples <- as.data.frame(samples)
  colnames(samples) <- c("posterior", paste0("theta", seq_len(npar)))
  samples$iter <- seq_len(nrow(samples))

  samples

}
