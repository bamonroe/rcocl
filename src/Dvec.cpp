// Only define if needed
#ifndef maindef
#include "main.hpp"
#endif

Dvec::Dvec(const OclHandler *ocl_in, int mult)
{
	// keep track of the pointer and multiplier
	ocl = ocl_in;
	m   = mult;
	ndev = ocl->ndev;
	// Initialize 'val'
	for (int i = 0; i < ocl->ndev; i++)
	{
		val.push_back(std::vector<double>(m * ocl->work_items[i]));
		wi.push_back(m * ocl->work_items[i]);
	}
}
// Get the pointer the position in the correct vector that corresponds
// to work item 'wi'
double* Dvec::geti(int wi)
{
	int w = 0, i;
	// Loop over the different devices
	for (i = 0; i < ocl->ndev; i++)
	{
		// Accumulate the number of work items for each device
		w += ocl->work_items[i];
		// If the work item 'wi' is less than the accumulated work
		// items, then it exists in device 'i'. Also, if we subtract
		// the latest device's work items from 'w', then we have the index of the first
		// work item for device 'i'. 'wi' minus this number times the multiplier is the
		// position in the i'th val vector of work item 'wi'.
		if (wi < w)
		{
			w -= ocl->work_items[i];
			break;
		}
	}
	// Return a pointer in the correct vector for the beginning of work item 'wi'
	return &val[i][(wi - w) * m];
}

// Get the pointer the position in the correct vector that corresponds
// to work item 'wi'
double Dvec::at(int wi)
{
	return(*geti(wi));
}

// Get the pointer to the beginning of the vector associated with device 'di'
double* Dvec::getv(int di)
{
	return &val[di][0];
}
