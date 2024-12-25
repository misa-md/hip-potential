//
// Created by genshen on 2022/6/21.
//

#ifndef HIP_POT_HIP_POT_EAM_SPLINE_HPP
#define HIP_POT_HIP_POT_EAM_SPLINE_HPP

#include "hip_pot.h"
#include "hip_pot_dev_tables_compact.hpp"
#include "hip_pot_device_global_vars.h"

struct _device_spline_data {
  const hip_pot::_type_device_pot_table_item *spline; // spline (it is a 1d array with length 7.)
  const double p;                                     // x value in ax^3+bx^2+cx+d for calculating interpolation result.
};

__device__ __forceinline__ _device_spline_data findSpline(const hip_pot::_type_device_pot_table_item value,
                                                          const hip_pot::_type_device_pot_spline *spline,
                                                          const hip_pot::_type_device_pot_table_meta meta) {
  double p = value * meta.inv_dx + 1.0;
  int m = static_cast<int>(p);
  m = fmax(1.0, fmin(static_cast<double>(m), static_cast<double>(meta.n - 1)));
  p -= m;
  p = fmin(p, 1.0);
  return _device_spline_data{&(spline[m][0]), p};
}

// get electron density spline index for eam/alloy potential
__device__ __forceinline__ hip_pot::_type_device_table_size
deviceRhoSplineIndexAlloy(const atom_type::_type_prop_key key_nei) {
  const hip_pot::_type_device_table_size index = key_nei;
  return index;
}

// find electron density spline index for eam/fs potential
__device__ __forceinline__ hip_pot::_type_device_table_size
deviceRhoSplineIndexFs(const atom_type::_type_prop_key key_me, const atom_type::_type_prop_key key_nei) {
  const hip_pot::_type_device_table_size index = pot_eam_eles * key_nei + key_me; // todo: pot_eam_eles is global var.
  return index;
}

// find electron density spline for eam/alloy or eam/fs potentia,
// the index can be calculated by deviceRhoSplineIndexAlloy or deviceRhoSplineIndexFs.
__device__ __forceinline__ _device_spline_data deviceRhoSpline(const hip_pot::_type_device_table_size index,
                                                               hip_pot::_type_device_pot_table_item v) {
  const hip_pot::_type_device_pot_table_meta meta = pot_ele_charge_table_metadata[index];
  const hip_pot::_type_device_pot_spline *spline = pot_table_ele_charge_density_by_key(meta.n, index);
  return findSpline(v, spline, meta);
}

// find embed energy spline
__device__ __forceinline__ _device_spline_data deviceEmbedSpline(const atom_type::_type_prop_key key,
                                                                 hip_pot::_type_device_pot_table_item v) {
  const hip_pot::_type_device_pot_table_meta meta = pot_embedded_energy_table_metadata[key];
  const hip_pot::_type_device_pot_spline *spline = pot_table_embedded_energy_by_key(meta.n, key);
  return findSpline(v, spline, meta);
}

// It returns the index for the phi table in eam potential.
__device__ __forceinline__ hip_pot::_type_device_table_size
devicePhiSplineIndex(const atom_type::_type_prop_key key_from, const atom_type::_type_prop_key key_to) {
  // for example:
  // FeFe  FeCu  CuCu  FeNi  CuNi  NiNi
  // (0,0) (0,1) (1,1) (0,2) (1,2) (2,2)
  //   0,    1,   2,    3,    4,    5
  // for (i,j) pair, we have: index = [N + (N-1) + (N-i+1)] + (j-i+1) - 1 = Ni-(i+1)*i/2+j
  //   const hip_pot::_type_device_table_size index = pot_eam_eles * key_from - (key_from + 1) * key_from / 2 + key_to;
  hip_pot::_type_device_table_size index;
  index = key_from * (key_from + 1) / 2 + key_to;
  if (key_from < key_to) {
    index = key_to * (key_to + 1) / 2 + key_from;
  }
  return index;
}

// find pair potential spline.
__device__ __forceinline__ _device_spline_data devicePhiSplineByType(atom_type::_type_prop_key key_from,
                                                                     atom_type::_type_prop_key key_to,
                                                                     hip_pot::_type_device_pot_table_item v) {
  const hip_pot::_type_device_table_size index = devicePhiSplineIndex(key_from, key_to);
  const hip_pot::_type_device_pot_table_meta meta = pot_pair_table_metadata[index];
  const hip_pot::_type_device_pot_spline *spline = pot_table_pair_by_key(meta.n, index);
  return findSpline(v, spline, meta);
}

#endif // HIP_POT_HIP_POT_EAM_SPLINE_HPP
