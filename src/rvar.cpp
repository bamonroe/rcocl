#ifndef maindef
#include "main.hpp"
#endif

void rvar::mult(nvec &adj_bounds)
{
		if (nz_avg < adj_bounds[0])
		{
			m = m * adj_bounds[2];
		} else if (nz_avg > adj_bounds[1]) {
			m = m * adj_bounds[3];
		}

};

void rvar::update(Ovec<float> &par, NumericVector &jump, int iter, bconf &cfg)
{

	float *pi = par.geti(0);

	float n = (float)iter + 1;

	float std_dev;

	if (n == 1) {
		for (int i = 0; i < npar; i++)
		{
			m1.at(i) = *pi;
			m2.at(i) = *pi * *pi;
			pi++;
		}
	}
	else if (iter < burn_sd)
	{
		for (int i = 0; i < npar; i++)
		{
			m1.at(i) = m1.at(i) * ((n - 1) / n) + (*pi / n);
			m2.at(i) = m2.at(i) * ((n - 1) / n) + (*pi * *pi / n);
			pi++;
		}
	}
	else
	{
		for (int i = 0; i < npar; i++)
		{
			//Rcout << *pi << " ";
			m1.at(i) = m1.at(i) * ((n - 1) / n) + (*pi / n);
			m2.at(i) = m2.at(i) * ((n - 1) / n) + (*pi * *pi / n);
			// Population variance
			std_dev = m2.at(i) - (m1.at(i) * m1.at(i));
			// Sample size correction
			//std_dev = std_dev * (n / (n - 1));
			// Standard deviation - not variance
			std_dev = sqrt(std_dev);

			jump.at(i) = std_dev; // * 2.4 / sqrt(npar);

			pi++;
		}
	}

};

void rvar::unz(float in_nz)
{
	nz.at(nz_count % nz_num) = in_nz;

	if (nz_count >= (nz_num - 1)) {
		nz_avg = 0;
		for (int i = 0; i < nz_num; i++)
		{
			nz_avg += nz.at(i);
		}
		nz_avg = nz_avg / nz_num;
	}

	nz_count++;

}

rvar::rvar(bconf cfg)
{
	m1 = std::vector<float>(cfg.NPARS);
	m2 = std::vector<float>(cfg.NPARS);
	npar = cfg.NPARS;
	m = 1;
	nz_num = 1;
	burn_sd = 10;

	nz = std::vector<float>(nz_num);
	nz_count = 0;
	nz_avg = 0;

	for (int i = 0; i < npar; i++)
	{
		m1.at(i) = 0;
		m2.at(i) = 0;
	}
};
