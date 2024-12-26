//
// Created by genshen on 2024/12/24.
//

#ifndef HIP_POT_EAM_FS_CALC_TEST_DEVICE_H
#define HIP_POT_EAM_FS_CALC_TEST_DEVICE_H

#include "types.h"

// check spline data of eam/fs potential copied to device side
void checkFsPotSplinesCopy(int ele_size, int data_size);

// for eam/fs style calculating
void deviceEamChargeDensity(atom_type::_type_prop_key *keys1, atom_type::_type_prop_key *keys2, double *dist2, double *rhos, size_t len);

#endif //HIP_POT_EAM_FS_CALC_TEST_DEVICE_H
