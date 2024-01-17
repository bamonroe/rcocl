// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <CL/opencl.hpp>
#include <unistd.h>

// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

using namespace Rcpp;

// There are key vectors of values that need to be carried around, we
// store them in a struct
struct Odata {
  Ovec<rtype> post;
  // The array for the parameters
  Ovec<rtype> par;
  // The arrays for the RNG states
  Ovec<cl_uint> rng;
  // The arrays for the mean pars
  Ovec<rtype> aux_mean;
  // The arrays for the covariance pars
  Ovec<rtype> aux_invcov;
  // The arrays for the covariance pars
  Ovec<rtype> aux_chol;
  // The arrays for the covariance pars
  Ovec<rtype> aux_logdet;
  // The arrays for the rejection statistics
  Ovec<rtype> accepts;
  // The arrays for the batch info
  Ovec<cl_uint> batches;
  // The arrays for the sampling type
  Ovec<cl_uint> stype;
};

void showme(
  Odata &odat,
  OclHandler &ocl,
  bconf &cfg,
  int p
){
  rtype v;
  for (int d = 0; d < ocl.ndev ; d++) {
    for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
      v = odat.par.at(d, wi, p);
      // Increment the work item counter
      if (!std::isfinite(v)) {
        Rcout << "d: " <<d << " wi: " << wi << " par: " << v  << std::endl;
      }
    }
  }
}

void fmcmc_display(
  Stats &stats,
  bconf &cfg,
  int iter,
  int citer,
  List config
) {

  int show_sd = config["show_sd"];
  int ikeep = config["keep_every"];

  // The posterior
  rtype post   = stats.get(1);
  rtype par    = stats.get(3 + 3 * show_sd);
  rtype sd     = stats.get(3 + 3 * show_sd + 1);
  rtype accept = stats.get(3 + 3 * show_sd + 2);

  if ((citer >= 0) & (citer % ikeep == 0)) {
    Rcout  << "**";
  } else {
    Rcout  << "@@";
  }

  Rcout  
    << "iter: "    << std::left << std::setw(6) << iter
    << " post: "   << std::left << std::setw(10) << post
    << " par["     << show_sd << "]: " << std::right << std::setw(10) << std::setprecision(6) << std::fixed << par
    << "  sd["     << show_sd << "]: " << std::left << std::setw(10) << std::setprecision(6) << std::fixed << sd  << std::left << std::setw(10)
    << " accept: " << std::left << std::setw(10) << accept
    << std::endl;

  if ((stats.collect_signal > 0) & (citer < 0)) {
    Rcout << "\n** Start Collecting" << std::endl;
    //Rcout <<   "** 95% Posterior Prediction (assuming normality):" << std::endl;
    //Rcout <<   "**          92.5%           Est.              97.5%" << std::endl;
    //Rcout <<   "** " << std::setw(14) << stats.par_pred[0] << " "
    //  << std::setw(14) << stats.par_pred[1] << " "
    //  << std::setw(14) << stats.par_pred[2] << "\n" << std::endl;
  }

}

void collect_samples(
  Odata &odat,
  List  &config,
  NumericMatrix &samples,
  OclHandler &ocl,
  int iter,
  int citer,
  int &draws_collected
)
{

  // Keep every ikeep iterations
  int ikeep = config["keep_every"];
  // The number of chains
  int chains = config["chains"];
  // The number of parameters
  int npar = config["npar"];

  // If we're not in an ikeep iteration, just skip ahead
  if (citer % ikeep != 0) {
    return;
  }

  // Incrememnt the number of draws collected;
  draws_collected++;

  rtype *post_p, *par_i;

  // The row of the datset
  int rnum = (citer / ikeep) * chains;

  int irow = 0;
  int chain = 0;
  // Assign the chosen pars to the full sample
  for (int d = 0; d < ocl.ndev ; d++) {
    post_p = odat.post.getv(d);
    par_i  = odat.par.getv(d);
    for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
      // First the iteration
      samples.at(rnum + irow, 0) = iter;
      // Second the chain
      samples.at(rnum + irow, 1) = chain;
      // Third the posterior
      samples.at(rnum + irow, 2) = *post_p;
      for (int p = 0; p < npar; p++) {
        // Save the parameters
        samples.at(rnum + irow, 3 + p) = *par_i;
        par_i++;
      }
      irow++;
      post_p++;
      chain++;
    }
  }

}

float cond_norm(float data_mean, float cond_sd, int n) {
  // This isn't the whole formula. This assumes a prior mean of 0, and a prior
  // standard deviation approaching Inf. This is an improper prior, but Gelman
  // shows this still results in a proper posterior.
  return Rf_rnorm(data_mean, cond_sd / (float)n);
}

float cond_igamma(float data_mean, float cond_sd, int n) {
  // this also improperly sets alpha and beta prior parameters to 0
  float out = Rf_rgamma((float)n / 2, 1 / ((float)n * cond_sd / 2));
  out = std::sqrt(out);
  return out;
}

int sym_index(int row, int col) {
  if (row >= col)
    return (row + 1) * (row + 2) / 2 - 1 - row + col;
  else
    return (col + 1) * (col + 2) / 2 - 1 - col + row;
}

void fmcmc_calc(
  Odata &odat,
  bconf &cfg,
  NumericMatrix &samples,
  int iter,
  OclHandler &ocl,
  Stats &stats,
  std::vector<rtype> &m1,
  std::vector<rtype> &m2,
  std::vector<rtype> &a1,
  List config
){


  // For variance I'm using the formula
  // E(X^2) - E(X)^2
  // E(X)   is m1
  // E(X^2) is m2
  // I could multiply this by CHAINS / (CHAINS - 1) for the degrees of
  // freedom correction, but since I typically have CHAINS > 1000, this is
  // a really small correction

  // Set m1, m2, and accept to 0
  std::fill(m1.begin(), m1.end(), 0);
  std::fill(m2.begin(), m2.end(), 0);
  std::fill(a1.begin(), a1.end(), 0);


  // Average posterior
  rtype post0 = 0;
  rtype post1 = 0;
  rtype post2 = 0;

  rtype *par_i, *rej_i, *post_i;

  // Work item counter
  for (int d = 0; d < ocl.ndev ; d++) {
    par_i  = odat.par.getv(d);
    rej_i  = odat.accepts.getv(d);
    post_i = odat.post.getv(d);
    for (int wi = 0; wi < ocl.work_items[d] ; wi++) {

      post0  = *post_i;
      post1 += post0 / cfg.CHAINS;
      // This is equivalent to post0 * post0 / cfg.CHAINS but more numerically stable
      post2 += exp(2 * log(post0) - log(cfg.CHAINS));

      post_i++;

      for (int p = 0; p < cfg.NPARS; p++) {
        // Between chain mean and variance parameters
        // over all chains, this is the mean
        m1.at(p) += *par_i / cfg.CHAINS;
        // over all chains, this is the mean of par^2, which can be used to calculate variance
        m2.at(p) += (*par_i * *par_i) / cfg.CHAINS;
        // acceptance rate over all chains
        a1.at(p) += *rej_i / cfg.CHAINS;

        // Increment the iterators
        par_i++;
        rej_i++;
      }
    }
  }

  // The vector of batches
  NumericVector batches = config["batches"];
  // How many parameters are in this batch
  int bnum = 0;
  // Vector of per-batch covariance matricies
  std::vector<arma::mat> batch_cov;
  // Initialize them so we don't have to make a new matrix in the below loop
  for (int bi = 0; bi < (int)batches.length(); bi++) {
    bnum = batches.at(bi);
    // Fill with zeros
    arma::mat val(bnum, bnum);
    val.zeros();
    batch_cov.push_back(val);
  }

  // counter for the par number
  int p = 0, q = 0;
  // Point to the right spots in the par vector
  rtype *par_row, *par_col;
  rtype prm, pcm;
  // A pointer for the matrix that we're going to write to
  arma::mat* cmat;

  for (int device = 0; device < ocl.ndev ; device++) {
    par_row   = odat.par.getv(device);
    for (int chain = 0; chain < ocl.work_items[device] ; chain++) {
      // Loop through all batches, covariance is only calcualted per-batch
      p = 0;
      for (int bi = 0; bi < (int)batches.length(); bi++) {
        bnum = batches.at(bi);
        cmat = &batch_cov.at(bi);
        for (int row = 0; row < bnum; row++) {
          // The deviation between the row par and the mean of the row par
          prm = *par_row - m1.at(p);
          // Squarred diagonal
          cmat->at(row, row) += (prm * prm) / cfg.CHAINS;
          for (int col = 0; col < row; col++) {
            // We don't increment these two, they're determined by the row/col and vars
            par_col = par_row - row + col;
            q = p - row + col;
            // The deviation between the col par and the mean of the col par
            pcm = *par_col - m1.at(q);
            // The row and col deviations multiplied
            pcm = pcm * prm;
            // It's a symmetric matrix, so we don't need to loop over the whole thing
            cmat->at(row, col) += pcm / cfg.CHAINS;
            cmat->at(col, row) += pcm / cfg.CHAINS;
          }
          // Increment the row varaible
          par_row++;
          p++;
        }
      }
    }
  }

  // Update jump after the burn_sd
  rtype sd_mult = config["sd_mult"];
  rtype bvar;

  // Save the iteration
  stats.add(iter);
  // Save the average posterior
  stats.add(post1);
  // Save the standard dev of the posteriors
  post2 = sqrt(post2 - (post1 * post1));
  stats.add(post2);

  for (int p = 0; p < cfg.NPARS; p++) {
    // Between_chain variance
    m2.at(p) -= (m1.at(p) * m1.at(p));
    m2.at(p) = sqrt(m2.at(p));
    bvar = m2.at(p);

    // Save the mean of this parameter
    stats.add(m1.at(p));
    // Save the standard dev of this parameter
    stats.add(m2.at(p));
    // Save the acceptance rate of this parameter
    stats.add(a1.at(p));

    if (!std::isfinite(bvar)) {
      Rcout << "Non-finite between variance:" << std::endl;
      Rcout << " p: " << p  << std::endl;
      Rcout << "bvar: " << m2.at(p) - (m1.at(p) * m1.at(p)) << std::endl;
      Rcout << "m1 " << m1.at(p) << std::endl;
      Rcout << "m2 " << m2.at(p) << std::endl;
      showme(odat, ocl, cfg, p);
      std::exit(1);
    }
  }

  // There are several configurations that control whether we adaptively update the jump vector.
  // It can always be ON with 'ADAPT_ALL'
  // It can always be OFF with 'ADAPT_NONE'
  // It can be on, but only after BURNSD has passed, and you are not collecting samples
  if (
      ((iter >= cfg.BURNSD && stats.collect_signal == 0) || (cfg.ADAPT_ALL == 1)) &&
      (! cfg.ADAPT_NONE)
    ) {
    /*
    // Is the posterior more than SS standard deviations away from the mean? Wipe the chain.
    float SS = 10.0;
    for (int d = 0; d < ocl.ndev ; d++) {
      par_i  = odat.par.getv(d);
      post_i = odat.post.getv(d);
      for (int wi = 0; wi < ocl.work_items[d] ; wi++) {
        post0  = *post_i;
        if (abs(post0 - post1) > (SS * post2) || std::isnan(post0)) {
          Rcout << "\npost0 " << post0 << " post1 " << post1 << " post2 " << post2 << std::endl;
          Rcout << "Work item " << wi << " of dev " << d << " is being wiped" << std::endl;
          *post_i = -FLT_MAX;
          for (int p = 0; p < cfg.NPARS; p++) {
            *par_i = m1.at(p);
            par_i++;
          }
        } else {
          par_i += cfg.NPARS;
        }
        post_i++;
      }
    }
    // Write the par buffer
    ocl.write_buffer<Ovec<rtype>&>(odat.post);
    ocl.write_buffer<Ovec<rtype>&>(odat.par);
    ocl.finish();
    */

    // Here's the mean
    rtype *aux_mean;
    for (int d = 0; d < ocl.ndev ; d++) {
      aux_mean = odat.aux_mean.getv(d);
      for (int p = 0; p < cfg.NPARS; p++) {
        // Adjust this by a scaling factor to keep acceptance rates in a good range
        *aux_mean = m1.at(p);
        aux_mean++;
      }
    }

    // Loop over batches to calculate the cholesky matrix, at write it to the
    // ovec to be written to the buffer.
    // The number of batches is not dependent on work-items, and will always be
    // less than or equal to the number of parameters so this the number of
    // operations here will be dominated by the above calculation of covariance
    rtype* aux_invcov, *aux_chol, *aux_logdet;
    arma::mat invcov, cholmat;


    for (int d = 0; d < ocl.ndev ; d++) {

      aux_invcov = odat.aux_invcov.getv(d);
      aux_chol   = odat.aux_chol.getv(d);
      aux_logdet = odat.aux_logdet.getv(d);

      for (int bi = 0; bi < (int)batches.length(); bi++) {
        bnum = batches.at(bi);
        cmat = &batch_cov.at(bi);
        // Calculate the cholesky decomposition
        cholmat = arma::chol(*cmat, "lower");
        invcov  = arma::inv_sympd(*cmat);
        *aux_logdet = arma::log_det_sympd(*cmat);
        //Rcout << *cmat << std::endl;
        for (int row = 0; row < bnum; row++) {
          for (int col = 0; col <= row; col++) {
            *aux_invcov = invcov.at(row, col);
            *aux_chol   = cholmat.at(row, col);
            aux_invcov++;
            aux_chol++;
          }
        }
      }
    }
    // Write the jump buffer
    ocl.write_buffer<Ovec<rtype>&>(odat.aux_mean);
    ocl.write_buffer<Ovec<rtype>&>(odat.aux_invcov);
    ocl.write_buffer<Ovec<rtype>&>(odat.aux_chol);
    ocl.write_buffer<Ovec<rtype>&>(odat.aux_logdet);
    ocl.finish();
  }
}

Odata ocl_setup(
  OclHandler    &ocl,
  bconf         &cfg,
  List          &dat,
  NumericVector &init,
  NumericVector &init_mean,
  List          &covinfo,
  IntegerVector &batches,
  IntegerVector &sampling_type
) {

  NumericVector init_invcov = covinfo["invcov"];
  NumericVector init_chol   = covinfo["cholesky"];
  NumericVector init_logdet = covinfo["logdet"];

  // Add the posterior column
  ocl.make_buffer<rtype>(CL_MEM_READ_WRITE, 1, true);
  // Add column for parameters
  ocl.make_buffer<rtype>(CL_MEM_READ_WRITE, cfg.NPARS, true);
  // Add column to hold the state for RNG
  ocl.make_buffer<cl_uint>(CL_MEM_READ_WRITE, 1, true);
  // Add column for the mean of the proposal distributions
  ocl.make_buffer<rtype>(CL_MEM_READ_ONLY, cfg.NPARS, false);

  // Add column for the standard deviation of the proposal distributions
  ocl.make_buffer<rtype>(CL_MEM_READ_ONLY, init_invcov.length(), false);
  // Add column for the standard deviation of the proposal distributions
  ocl.make_buffer<rtype>(CL_MEM_READ_ONLY, init_chol.length(), false);
  // Add column for the standard deviation of the proposal distributions
  ocl.make_buffer<rtype>(CL_MEM_READ_ONLY, init_logdet.length(), false);

  // Add column to hold the average rejection states
  ocl.make_buffer<rtype>(CL_MEM_WRITE_ONLY, cfg.NPARS, true);
  // Add column to hold the batch infamtion
  ocl.make_buffer<cl_uint>(CL_MEM_READ_ONLY, batches.length(), false);
  // Add column to hold the sampling type infamtion
  ocl.make_buffer<cl_uint>(CL_MEM_READ_ONLY, sampling_type.length(), false);

  // Write in the data
  List ddat, idat;

  NumericVector dvec;
  IntegerVector ivec;

  ddat = dat["double"];
  idat = dat["int"];

  for (int i = 0; i < ddat.length(); i++) {
    // Get the List item into vectors
    dvec = ddat[i];
    std::vector<rtype> double_vec (dvec.begin(), dvec.end());

    ocl.make_buffer<rtype>(CL_MEM_READ_ONLY, double_vec.size(), false);
    ocl.write_buffer<rtype*>(double_vec.data(), ocl.bi());
    ocl.finish();
  }

  for (int i = 0; i < idat.length(); i++) {
    // Get the List item into vectors
    ivec = idat.at(i);
    ocl.make_buffer<cl_int>(CL_MEM_READ_ONLY, ivec.length(), false);
    ocl.write_buffer<cl_int*>(ivec.begin(), ocl.bi());
    ocl.finish();
  }

  // This struct will carry around these ovecs and be returned from this
  // setup function
  Odata odat = {
    // Set the array that will hold the posterior
    Ovec<rtype>(&ocl, 0),
    // The arrary for the parameters
    Ovec<rtype>(&ocl, 1),
    // The arrays for the RNG states
    Ovec<cl_uint>(&ocl, 2),
    // The arrays for the mean parameters
    Ovec<rtype>(&ocl, 3),

    // The arrays for the covaraince parameters
    Ovec<rtype>(&ocl, 4),
    // The arrays for the covaraince parameters
    Ovec<rtype>(&ocl, 5),
    // The arrays for the covaraince parameters
    Ovec<rtype>(&ocl, 6),

    // The arrays for the rejection statistics
    Ovec<rtype>(&ocl, 7),
    // The arrays for the batch info
    Ovec<cl_uint>(&ocl, 8),
    // The arrays for the sampling type
    Ovec<cl_uint>(&ocl, 9)
  };

  // Initialize the parameter vector
  rtype   *post_init, *par_init, *mean_init, *invcov_init, *chol_init, *logdet_init, *rej_init;
  cl_uint *rng_init, *batch_init, *stype_init;

  int counter = 0;
  // loop through all devices to initialize per-device
  for (int d = 0; d < ocl.ndev; d++)
  {
    post_init  = odat.post.getv(d);
    par_init   = odat.par.getv(d);
    rng_init   = odat.rng.getv(d);
    mean_init  = odat.aux_mean.getv(d);

    invcov_init = odat.aux_invcov.getv(d);
    chol_init   = odat.aux_chol.getv(d);
    logdet_init = odat.aux_logdet.getv(d);

    rej_init   = odat.accepts.getv(d);
    batch_init = odat.batches.getv(d);
    stype_init = odat.stype.getv(d);

    // Initialize the batch information
    for (int i = 0; i < batches.length(); i++) {
      *batch_init = batches.at(i);
      batch_init++;
    }
    // Initialize the sampler type
    for (int i = 0; i < sampling_type.size(); i++) {
      *stype_init = sampling_type.at(i);
      stype_init++;
    }

    // initialize the inverse covariance vector and cholesky decomposition 
    for (int i = 0; i < init_invcov.length(); i++)
    {
      *invcov_init = init_invcov.at(i);
      *chol_init   = init_chol.at(i);
      invcov_init++;
      chol_init++;
    }
    // initialize the log-determinant of the covariance matrix
    for (int i = 0; i < init_logdet.length(); i++) {
      *logdet_init = init_logdet.at(i);
      logdet_init++;
    }

    // Loop through parameter-specific inits
    for (int i = 0; i < cfg.NPARS; i++)
    {
      *mean_init = init_mean[i];
      mean_init++;
    }

    // Loop through the work-items per device
    for (int i = 0; i < ocl.work_items[d]; i++){
      // Initialize the parameters
      for (int j = 0; j < cfg.NPARS; j++)
      {
        *par_init  = init[j + cfg.NPARS * counter];
        *rej_init  = 0.0;
        par_init++;
        rej_init++;
      }
      // Set prior and posterior to lowest possible values
      *post_init  = 100 - FLT_MAX;
      // Set the initial RNG state to be equal to the work item index
      *rng_init = (counter + 1) * 10 + (cl_uint)round(R::runif(0, 10)) ;
      // Increment pointers
      post_init++;
      rng_init++;
      counter++;
    }
  }

  // Write the buffers for the initialized vectors
  ocl.write_buffer<Ovec<rtype>&>(odat.post);
  ocl.write_buffer<Ovec<rtype>&>(odat.par);
  ocl.write_buffer<Ovec<cl_uint>&>(odat.rng);
  ocl.write_buffer<Ovec<rtype>&>(odat.aux_mean);
  
  ocl.write_buffer<Ovec<rtype>&>(odat.aux_invcov);
  ocl.write_buffer<Ovec<rtype>&>(odat.aux_chol);
  ocl.write_buffer<Ovec<rtype>&>(odat.aux_logdet);

  ocl.write_buffer<Ovec<rtype>&>(odat.accepts);
  ocl.write_buffer<Ovec<cl_uint>&>(odat.batches);
  ocl.write_buffer<Ovec<cl_uint>&>(odat.stype);

  // Make sure everything is synced at this point
  ocl.finish();

  return odat;
}

//' @title Gather samples from _every_ chain
//' @param kernel_code The code for the kernel
//' @param config      A list of configuration items
//' @param init        The initial parameters
//' @param init_mean   The initial value for the parameter mean
//' @param covinfo     The initial covariance information
//' @param dat         rtype precision data
// [[Rcpp::export]]
List full_mcmc
(
  String kernel_code,
  List config,
  NumericVector init,
  NumericVector init_mean,
  List covinfo,
  List dat
)
{
  // Some variables for timekeeping
  double avg_time = 0, diff = 0, n;
  uint64_t iter_time0, iter_time1, setup_time0, setup_time1;

  // We're going to time how long it takes to get to the iterations
  setup_time0 = timeSinceEpochMillisec();

  // Number of iterations
  int draws = config["draws"];
  // Keep every ikeep iterations
  int ikeep = config["keep_every"];
  // Skip the first iskip iterations
  int iskip = config["skip"];
  // Total number of iterations to run
  int niter = iskip + ikeep * draws;
  // Which algorithm are we running
  std::string algo = config["algo"];

  // The batches of parameters to run with gibbs
  IntegerVector batches       = config["batches"];
  IntegerVector sampling_type = config["sampler"];

  // The device number
  List dlist = config["dlist"];
  // Some pieces need to be carried around, and List types don't always
  // play well with others, so let's save them in a struct
  bconf cfg = {
    config["npar"],
    config["chains"],
    config["burn_sd"],
    config["adapt_all"],
    config["adapt_none"],
  };


  // Now actually begin initializing the OpenCL stuff
  // Get all platforms (devices)
  OclHandler ocl(dlist, kernel_code);
  // Initialize the buffers on the devices
  Odata odat = ocl_setup(ocl, cfg, dat, init, init_mean, covinfo, batches, sampling_type);

  // Set the numeric vector that will hold all the samples
  // Extra cols:
  //   posterior
  //   chain
  //   iteration
  int extra_cols = 3;
  NumericMatrix samples(draws * cfg.CHAINS, cfg.NPARS + extra_cols);

  // Sum statistics
  // Extra cols:
  //  iteration
  //  posterior
  //  posterior standard deviation
  // Cols:
  //  mean parameter
  //  mean standard deviation
  //  mean acceptance
  Stats stats(config, 3 * cfg.NPARS + 3);

  // Between chain variance
  std::vector<rtype> m1(cfg.NPARS);
  std::vector<rtype> m2(cfg.NPARS);
  std::vector<rtype> a1(cfg.NPARS);

  // This is the number of iterations from when the collect signal was given
  int citer = -1;
  // The number of draws we've collected thus far
  int draws_collected = 0;
  int iter = 1;

  setup_time1 = timeSinceEpochMillisec();

  Rcout << "@@full_mcmc: Staring iterations" << std::endl;

  iter_time0 = timeSinceEpochMillisec();

  while (true) 
  {

    // Run the kernel on all devices
    ocl.run_kernel(algo);
    // Read result from GPU to here
    ocl.read_buffer<Ovec<rtype>&>(odat.post);
    ocl.read_buffer<Ovec<rtype>&>(odat.par);
    ocl.read_buffer<Ovec<rtype>&>(odat.accepts);
    // Kernel needs to have finished
    ocl.finish();

    // Calculate the jump distribution
    fmcmc_calc(odat, cfg, samples, iter, ocl, stats, m1, m2, a1, config);

    ocl.finish();

    // Collect iteration times
    iter_time1 = timeSinceEpochMillisec();
    diff = iter_time1 - iter_time0;
    n    = iter;
    avg_time =  avg_time * (n / (n + 1)) + (diff / (n + 1));
    iter_time0 = iter_time1;

    if (stats.collect_signal == 0) {
      stats.check_collect();
    } else {
      citer++;
      collect_samples(odat, config, samples, ocl, iter, citer, draws_collected);
    }

    // Display some information
    fmcmc_display(stats, cfg, iter, citer, config);

    if (draws_collected == draws) {
      break;
    }
    iter++;

  }

  Rcout << "\nDone with iterations" << std::endl;
  Rcout << "Total setup time:           " << (setup_time1 - setup_time0) / 1000.0 << "s" <<std::endl;
  Rcout << "Total iteration time:       " << avg_time * niter / 1000 << "s" <<std::endl;
  Rcout << "Average time per iteration: " << avg_time << "ms" <<std::endl;

  return List::create(
    Named("samples") = samples,
    Named("stats")   = stats.to_mat()
  );
};
