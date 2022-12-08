#ifndef maindef
#include "main.hpp"
#endif

// Function to update the running mean and variance
// and to update the jump vector with the standard deviaiton of the parameter
void rvar::update(std::vector<cl_float> &par)
{

	this->upcount += 1;
	// Pointer for the parameter
	float pi;
	int n = this->upcount - this->blank_sd + 1;

	if (this->upcount < this->blank_sd) {
		for (int i = 0; i < this->npar; i++)
		{
			pi = par[i];
			m1.at(i) = pi;
			m2.at(i) = pi * pi;
		}
	}
	else if (this->upcount < burn_sd)
	{
		for (int i = 0; i < this->npar; i++)
		{
			pi = par[i];
			m1.at(i) = m1.at(i) * ((n - 1) / n) + (pi / n);
			m2.at(i) = m2.at(i) * ((n - 1) / n) + (pi * pi / n);
		}
	}
	else
	{
		for (int i = 0; i < this->npar; i++)
		{
			pi = par[i];
			m1.at(i) = m1.at(i) * ((n - 1) / n) + (pi / n);
			m2.at(i) = m2.at(i) * ((n - 1) / n) + (pi * pi / n);
			pi++;
		}
	}


};

void rvar::jwrite(std::vector<cl_float> &jump)
{
	cl_float std_dev;
	for (int i = 0; i < this->npar; i++)
	{
			std_dev = m2.at(i) - (m1.at(i) * m1.at(i));
			std_dev = sqrt(std_dev);
			jump.at(i) = std_dev * mult;// * 2.4 / sqrt(npar);
	}
}

rvar::rvar(bconf cfg)
{
	m1 = std::vector<float>(cfg.NPARS);
	m2 = std::vector<float>(cfg.NPARS);
	npar = cfg.NPARS;
	upcount = -1;

	burn_sd = cfg.BURNSD;
	blank_sd = cfg.BLANKSD;
	mult     = cfg.JMULT;

	for (int i = 0; i < npar; i++)
	{
		m1.at(i) = 0;
		m2.at(i) = 0;
	}
};
