void kernel gibbs (
  // first two args are mandatory
  global   float* prior_out,
  global   float* like_out,
  global   float* par,
  global   uint*  rng_state,
  constant float* jump,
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

  // The jump vector for this model
  float jvec[NPAR];
  for (int i = 0; i < NPAR; i++) {
    jvec[i] = jump[i];
  }

  // The acceptance rate for each parameter
  float avec[NPAR];
  for (int i = 0; i < NPAR; i++) {
    avec[i] = 0.0;
  }

  // Some algebra needs to happen to the proposed, so it happens here
  float final_proposed, final_current, resolve, ratio;

  // Keep track of the proposed and current prior and posterior
  float proposed[2];
  float current[2] = {
    prior_out[gid],
    like_out[gid],
  };

  // Ensure we're dealing with real numbers here
  current[0] = isnan(current[0]) ? -FLT_MAX : current[0];
  current[1] = isnan(current[1]) ? -FLT_MAX : current[1];

	float aavg = 0;
	float out_prior, out_like;

	int accept_this = 0;
	int pari = 0;
	uint bpars = 0;
	uint stype = 0;

	int check = 0;

  for (int iter = 0; iter < MCMC_RUNS; iter++) {
    // This is gibbs sampling with an embedded metropolis hastings algorithm
    // We do the embedded algorithm because we do not know if we can directly
    // sample from the conditional posterior, and so instead, we use the MH
    // algorithm to sample for us.

		out_prior = 0;
		out_like  = 0;

    // Iterate through every parameter, in order, and calculate successive
    // conditional distribtuions
    for (int batch = 0; batch < NBATCHES; batch++) {

			// The number of parameters in this batch
			bpars = batches[batch];
			// The type of samling to be done
			stype = sample_type[batch];

			current[0]  = 0.0;
			current[1]  = 0.0;
			proposed[0] = 0.0;
			proposed[1] = 0.0;

			// Use the metropolis algorithm
			if (stype == 0) {
				// Get the current value of the conditional posterior
				// first three args are mandatory:
				// - an array to store the values of the log-prior and log-likelihood
				// - the parameters for the model
				// - the index of the parameter that the conditional posterior is being sampled
				@@function_name@@ (
					current,
					pars,
					pari,
					bpars,
					stype,
					&s,
					@@fn_user_args@@
				);
				// Propose new values for the parameters in this batch
				for (int i = 0; i < bpars; i++) {
					ppars[pari + i] = rnorm(&s, pars[pari + i], jvec[pari + i]);
				}
				// Get the value of the propposed conditional posterior
				@@function_name@@ (
					proposed,
					ppars,
					pari,
					bpars,
					stype,
					&s,
					@@fn_user_args@@
				);
				// Add the log-prior and log-likelihood to get the proportional log-posterior likelihood
				final_proposed = proposed[0] + proposed[1];
				final_current  = current[0]  + current[1];
				// Take the difference
				ratio   = final_proposed - final_current;
				// Get the min BEFORE exponentiation to avoid overflow
				ratio   = min((float) 0.0, ratio);
				// Get a random uniform variable to resolve the jump
				resolve = runif(&s);
				// And log it so we don't have to exponentiate the log-posterior ratio
				resolve = log(resolve);

				if (isfinite(proposed[0]) && isfinite(proposed[1]) && ratio > resolve) {
					// If we accept the proprosed parameters, then reset pars to reflect it
					for (int i = 0; i < bpars; i++) {
						pars[pari + i] = ppars[pari + i];
						// The acceptance ratio for this batch
						avec[pari + i] += exp(ratio) / MCMC_RUNS;
					}
					// The rest of this is fluff
					out_prior += proposed[0];
					out_like  += proposed[1];
				} else {
					// If we don't accept the proposed parameters,
					// then reset the ppars to the original parameters
					for (int i = 0; i < bpars; i++) {
						ppars[pari + i] = pars[pari + i];
					}
					out_prior   += current[0];
					out_like    += current[1];
				}
			} else {
				// If we're sampling directly
				@@function_name@@ (
					proposed,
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
				out_prior   += current[0];
				out_like    += current[1];
			}

			if (check == 0 && (!isfinite(out_like) || !isfinite(out_prior))) {
				printf("batch %d\t stype %d\tgid %d\n", batch, stype, gid);
				printf("currrnt[0] %.8f \tcurrent[1]  %.8f\n", current[0], current[1]);
				printf("proposed[0] %.8f\tproposed[1] %.8f\n", proposed[0], proposed[1]);

				for (int bp = 0; bp < bpars; bp++) {
					printf("par[%d] %f\t", bp, pars[bp]);
				}
				for (int bp = POP * MODPAR; bp < POP * MODPAR + 8; bp++) {
					printf("par[%d] %f\t", bp, pars[bp]);
				}
				printf("\n");
				check = 1;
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
  prior_out[gid] = out_prior;
  like_out[gid]  = out_like;
}
