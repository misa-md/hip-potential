//
// Created by genshen on 2024/12/23.
//

#include <hip/hip_runtime.h>

#include "eam_calc_test_device.h"
#include "hip_eam_device.h"
#include "hip_pot_dev_eam_spline.hpp"
#include "hip_pot_dev_tables_compact.hpp"
#include "hip_pot_device_global_vars.h"
#include "hip_pot_macros.h"

#define dev_assert(X)                                                                                                  \
if (!(X)) {                                                                                                          \
const int tid = threadIdx.x;                                                                                       \
printf("assert failed in tid %d: %s, %d\n", tid, __FILE__, __LINE__);                                              \
}                                                                                                                    \
return;

__global__ void _kernelCheckEamFsSplineCopy(int ele_size, int data_size) {
  double fd = 0.0;
  for (hip_pot::_type_device_table_size i = 0; i < ele_size; i++) {
    // set embed energy splines
    auto emb = pot_table_embedded_energy_by_key(data_size, i);
    for (int k = 0; k < data_size; k++) {
      for (int s = 0; s < 7; s++) {
        if (emb[k][s] != fd) {
          dev_assert(false);
        }
        fd += 1.0;
      }
    }
    // set elec density splines
    for (hip_pot::_type_device_table_size j = 0; j < ele_size; j++) {
      const int index = j * ele_size + i;
      auto elec = pot_table_ele_charge_density_by_key(data_size, index);
      for (int k = 0; k < data_size; k++) {
        for (int s = 0; s < 7; s++) {
          if (elec[k][s] != fd) {
            dev_assert(false);
          }
          fd += 1.0;
        }
      }
    }
    // set pair energy splines
    for (hip_pot::_type_device_table_size j = i; j < ele_size; j++) {
      const int index = devicePhiSplineIndex(i, j);
      auto pair = pot_table_pair_by_key(data_size, index);
      for (int k = 0; k < data_size; k++) {
        for (int s = 0; s < 7; s++) {
          if (pair[k][s] != fd) {
            dev_assert(false);
          }
          fd += 1.0;
        }
      }
    }
  }
}

void checkFsPotSplinesCopy(int ele_size, int data_size) {
  hipLaunchKernelGGL(_kernelCheckEamFsSplineCopy, dim3(16, 1), dim3(1, 1), 0, 0, ele_size, data_size);
}

// kernel for eam/fs
__global__ void _kernelEamChargeDensityFs(const atom_type::_type_prop_key *keys1, const atom_type::_type_prop_key *keys2, const double *dist2, double *rhos,
                                        size_t len) {
  int id = hipBlockDim_x * hipBlockIdx_x + hipThreadIdx_x; // global thread id
  int threads = hipGridDim_x * hipBlockDim_x;              // total threads
  for (int i = id; i < len; i += threads) {
    rhos[i] = hip_pot::hipChargeDensity(keys1[i], keys2[i], dist2[i]);
  }
}

// for eam/fs
void deviceEamChargeDensity(atom_type::_type_prop_key *keys1, atom_type::_type_prop_key *keys2, double *dist2, double *rhos, size_t len) {
  const size_t B = 512;
  const size_t T = 128;

  atom_type::_type_prop_key *deviceKeys1, *deviceKeys2;
  double *deviceDist2;
  double *deviceRhos; // output of kernel

  HIP_CHECK(hipMalloc((void **)&deviceKeys1, len * sizeof(atom_type::_type_prop_key)));
  HIP_CHECK(hipMalloc((void **)&deviceKeys2, len * sizeof(atom_type::_type_prop_key)));
  HIP_CHECK(hipMalloc((void **)&deviceDist2, len * sizeof(double)));
  HIP_CHECK(hipMalloc((void **)&deviceRhos, len * sizeof(double)));

  HIP_CHECK(hipMemcpy(deviceKeys1, keys1, len * sizeof(atom_type::_type_prop_key), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(deviceKeys2, keys2, len * sizeof(atom_type::_type_prop_key), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(deviceDist2, dist2, len * sizeof(double), hipMemcpyHostToDevice));

  hipLaunchKernelGGL(_kernelEamChargeDensityFs, dim3(B, 1), dim3(T, 1), 0, 0, deviceKeys1, deviceKeys2, deviceDist2, deviceRhos, len);

  HIP_CHECK(hipMemcpy(rhos, deviceRhos, len * sizeof(double), hipMemcpyDeviceToHost));

  HIP_CHECK(hipFree(deviceKeys1));
  HIP_CHECK(hipFree(deviceKeys2));
  HIP_CHECK(hipFree(deviceDist2));
  HIP_CHECK(hipFree(deviceRhos));
}
