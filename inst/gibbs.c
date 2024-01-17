#ifndef USEMEAN
#define USEMEAN 0
#endif

#ifndef BATCHMAX
#define BATCHMAX 10
#endif
#ifndef BATCH_TRIANGLE
#define BATCH_TRIANGLE (BATCHMAX * (BATCHMAX + 1) / 2)
#endif



void plot_lt(float* mat, int dim) {
  for (int row = 0; row < dim; row++) {
    for (int col = 0; col <= row; col++) {
      printf("%f ", mat[sym_index(row, col)]);
    }
      printf("\n");
  }
  printf("\n");
}
void plot_vec(float* mat, int dim) {
  for (int row = 0; row < dim; row++) {
    printf("%f ", mat[row]);
  }
  printf("\n");
}


void kernel gibbs (
  // first two args are mandatory
  global   float* post_out,
  global   float* par,
  global   uint*  rng_state,
  constant float* aux_mean,
  constant float* aux_cov,
  constant float* aux_chol,
  constant float* aux_logdet,
  global   float* accept,
  constant uint* batches,
  constant uint* sample_type,
  // user args
  @@def_user_args@@
)
{
  // The id for this worker
  int gid  = get_global_id(0);
  // Initialize the rng state
  uint s = rng_state[gid];

  // The parameter vector for this model
  float pars[NPAR], ppars[NPAR];
  for (int i = 0; i < NPAR; i++) {
    pars[i]  = par[gid * NPAR + i];
    ppars[i] = pars[i];
  }

  // The acceptance rate for each parameter
  float avec[NPAR];
  for (int i = 0; i < NPAR; i++) {
    avec[i] = 0.0;
  }

  // Some algebra needs to happen to the proposed, so it happens here
  float final_proposed, final_current, resolve, ratio;

  // Keep track of the proposed and current prior and posterior
  float proposed, current;

  // Ensure we're dealing with real numbers here
  current = isnan(current) ? -FLT_MAX : current;

  float aavg = 0;
  float out_post;

  int accept_this = 0;
  int pari = 0;
  uint bpars = 0;
  uint stype = 0;

  int check = 0;

  float current_den = 0;
  float proposed_den = 0;
  float jump_adjust = 0;

  // Create buffers for the matrix operations
  float mean_buffer[BATCHMAX];
  float cov_buffer[BATCH_TRIANGLE];
  float chol_buffer[BATCH_TRIANGLE];
  float inv_buffer[BATCH_TRIANGLE];
  float det;

  for (int iter = 0; iter < MCMC_RUNS; iter++) {
    // This is Gibbs sampling with an embedded Metropolis Hastings algorithm
    // We do the embedded algorithm because we do not know if we can directly
    // sample from the conditional posterior, and so instead, we use the MH
    // algorithm to sample for us.

    out_post = 0;

    // Iterate through every parameter, in order, and calculate successive
    // conditional distributions
    for (int batch = 0; batch < NBATCHES; batch++) {

      // The number of parameters in this batch
      bpars = batches[batch];
      // The type of sampling to be done
      stype = sample_type[batch];

      current  = 0.0;
      proposed = 0.0;

      // Use the metropolis algorithm
      if (stype == 0) {

        // Propose new values for the parameters in this batch
        jump_adjust = 0;

        // Copy the mean and covariance into private memory
        for (int row = 0; row < bpars; row++) {
          mean_buffer[row] = aux_mean[pari + row];
          for (int col = 0; col <= row; col++) {
            cov_buffer[sym_index(row, col)] = aux_cov[pari + sym_index(row, col)];
          }
        }

        // Get the cholesky decomposition
        cholesky(cov_buffer, chol_buffer, bpars);
        // Get the inverse of the covariance matrix - for the density
        inverse_chol(chol_buffer, inv_buffer, bpars);
        // Get the determinant of the covariance matrix
        det = ldeterminant_chol(chol_buffer, bpars);

        #if USEMEAN > 0
        // Get the random values
        mvrnorm(&s, mean_buffer, chol_buffer, &ppars[pari], bpars);
        // Get the density of the current and proposed parameters
        current_den  = lmvdnorm_inv_det(&pars[pari],  mean_buffer, inv_buffer, det, bpars);
        proposed_den = lmvdnorm_inv_det(&ppars[pari], mean_buffer, inv_buffer, det, bpars);
        jump_adjust  = current_den - proposed_den;
        #else
        // Get the random values
        mvrnorm(&s, &pars[pari], chol_buffer, &ppars[pari], bpars);
        #endif

        if (gid == 1) {
          //printf("%d %d", bpars, BATCH_TRIANGLE);
          //plot_lt(chol_buffer, bpars);
          //plot_lt(cov_buffer, bpars);
          //printf("determinant: %f\t%f %f\n", det, current_den, proposed_den);
        }

        // Get the current value of the conditional posterior
        @@function_name@@ (
          &current,
          pars,
          pari,
          bpars,
          stype,
          &s,
          @@fn_user_args@@
        );
        // Get the value of the proposed conditional posterior
        @@function_name@@ (
          &proposed,
          ppars,
          pari,
          bpars,
          stype,
          &s,
          @@fn_user_args@@
        );
        // Take the difference
        ratio   = proposed - current;
        // Adjust for the denisty of the proposal distribution
        ratio += jump_adjust;
        // Get the min BEFORE exponentiation to avoid overflow
        ratio   = min((float) 0.0, ratio);
        // Get a random uniform variable to resolve the jump
        resolve = runif(&s);
        // And log it so we don't have to exponentiate the log-posterior ratio
        resolve = log(resolve);

        if (isfinite(proposed) && ratio > resolve) {
          // If we accept the proposed parameters, then reset pars to reflect it
          for (int i = 0; i < bpars; i++) {
            pars[pari + i] = ppars[pari + i];
            // The acceptance ratio for this batch
            avec[pari + i] += exp(ratio) / MCMC_RUNS;
          }
          // The rest of this is fluff
          out_post += proposed;
        } else {
          // If we don't accept the proposed parameters,
          // then reset the ppars to the original parameters
          for (int i = 0; i < bpars; i++) {
            ppars[pari + i] = pars[pari + i];
          }
          out_post += current;
        }
      } else {
        // If we're sampling directly
        @@function_name@@ (
          &proposed,
          ppars,
          pari,
          bpars,
          stype,
          &s,
          @@fn_user_args@@
        );
        for (int i = 0; i < bpars; i++) {
          pars[pari + i] = ppars[pari + i];
          avec[pari + i] += 1.0;
        }
        out_post += current;
      }

      // increment pari for the number of parameters in this batch
      pari += bpars;
    }
  }

  // reset the state
  rng_state[gid] = s;

  // Record the latest parameters and acceptance ratio
  for (int i = 0; i < NPAR; i++) {
    par[gid * NPAR + i] = pars[i];
    accept[gid * NPAR + i] = avec[i];
  }

  // Record the prior and likelihood separately
  post_out[gid] = out_post;
}
