<a name="unreleased"></a>
## [Unreleased]


<a name="v0.5.2"></a>
## [v0.5.2] - 2026-10-02
### Build
- **pkg:** update urls of lib potential to use the gitHub paths

### Docs
- **changelog:** update changelog for v0.5.2

### Merge
- Merge pull request [#22](https://github.com/misa-md/hip-potential/issues/22) from misa-md/develop
- **pkg:** Merge pull request [#21](https://github.com/misa-md/hip-potential/issues/21) from misa-md/build/lib-potential-gh-url


<a name="v0.5.1"></a>
## [v0.5.1] - 2026-06-23
### Build
- **cmake:** automatically check platform and set RDC flag for library/binary building

### Docs
- **changelog:** update changelog for v0.5.1

### Merge
- Merge pull request [#20](https://github.com/misa-md/hip-potential/issues/20) from misa-md/develop
- **cmake:** Merge pull request [#19](https://github.com/misa-md/hip-potential/issues/19) from misa-md/feature/build-project-with-rdc


<a name="v0.5.0"></a>
## [v0.5.0] - 2025-12-04
### Build
- **pkg:** bump googletest to v1.12.1 and potential to v0.4.0

### Docs
- **changelog:** update changelog for v0.5.0

### Merge
- Merge pull request [#18](https://github.com/misa-md/hip-potential/issues/18) from misa-md/develop
- **pkg:** Merge pull request [#17](https://github.com/misa-md/hip-potential/issues/17) from misa-md/bump-potential-lib-v0.4.0


<a name="v0.4.0"></a>
## [v0.4.0] - 2024-12-26
### Build
- **pkg:** bump dependency potential to v0.3.0

### Docs
- **changelog:** update changelog for v0.4.0
- **changelog:** add git-chglog config and the generated CHANGELOG.md file
- **readme:** update READMD.md: update code building document

### Feat
- **eam:** support hip eam/fs potential calculation

### Merge
- Merge pull request [#15](https://github.com/misa-md/hip-potential/issues/15) from misa-md/develop for v0.4.0 release
- Merge pull request [#13](https://github.com/misa-md/hip-potential/issues/13) from misa-md/feature-eam-fs-potential
- **eam-device:** Merge pull request [#14](https://github.com/misa-md/hip-potential/issues/14) from misa-md/feature-sequential-device-phi-index

### Perf
- **eam-device:** make the index for table phi in eam potential sequential

### Refactor
- **eam-device:** refactor the index computation of phi table: move it to a device function

### Test
- **eam-device:** add unit tests for eam/fs deivce api: data copy, force and electron density calc

### BREAKING CHANGE

- add a new parameter `int eam_style` to api `potCopyMetadata`, `potCopyHostToDevice`
  and `assignDevicePot`;
- add `template <int POT_TYPE>` to device api `hipToForce`, `hipToForceSingleType`
  and `hipToForceAdaptive`;
- add a new api `hipChargeDensity(atom_a, atom_b, dist2)` for electron charge density
  calculation of eam/fs.


<a name="v0.3.1"></a>
## [v0.3.1] - 2022-08-26
### Fix
- **compile:** add include guard for generated file pot_building_config.h

### Merge
- Merge pull request [#11](https://github.com/misa-md/hip-potential/issues/11) from misa-md/develop
- **eam-device:** Merge pull request [#10](https://github.com/misa-md/hip-potential/issues/10) from misa-md/optimize-force-calc-single-type

### Perf
- **eam-device:** add template param `ALLOW_WARP_DIVERGENCE` for api `hipToForceAdaptive`
- **eam-device:** add new api hipToForceSingleType for force calc when two atoms keep the same type

### Test
- **eam-device:** add unit test for api `hipToForceAdaptive` and `hipToForceSingleType`


<a name="v0.3.0"></a>
## [v0.3.0] - 2022-06-30
### Build
- **cmake:** move cmake generated header to dir `${CMAKE_BINARY_DIR}/generated` in building stage
- **cmake:** enable/disable device potential api inlining via cmake option

### Feat
- **device-spline-init:** use compact memory layout to store potetnial splines and its indexes
- **eam-device:** add `__forceinline__` decorator to device side eam calcaulation apis

### Fix
- **compile:** fix cmake config: `#define HIP_POT_COMPACT_MEM_LAYOUT` is always set
- **compile:** fix the building error when device potential api inline is disabled
- **compile:** fix compiling error of "cannot compile this non-scalar arg to printf yet" on ROCm
- **compile:** fix building error of "multiple definition" when linking unit test binary
- **compile:** fix building error of "identifier abort() is undefined in device code" in test code
- **compile:** fix building error from assert under CUDA env
- **device-spline-init:** set device pointer of potential splines via host array under compact mode

### Merge
- Merge pull request [#8](https://github.com/misa-md/hip-potential/issues/8) from misa-md/develop
- Merge pull request [#7](https://github.com/misa-md/hip-potential/issues/7) from misa-md/fix-rocm-building-error
- Merge pull request [#5](https://github.com/misa-md/hip-potential/issues/5) from misa-md/refactor-code-structure
- Merge pull request [#4](https://github.com/misa-md/hip-potential/issues/4) from misa-md/fix-nvcc-building-errors
- **cmake:** Merge pull request [#9](https://github.com/misa-md/hip-potential/issues/9) from misa-md/feature-cmakedefine-improvement
- **device-spline-init:** Merge pull request [#3](https://github.com/misa-md/hip-potential/issues/3) from misa-md/feature-compact-memory-layout
- **eam-device:** Merge pull request [#6](https://github.com/misa-md/hip-potential/issues/6) from misa-md/feature-inline-device-api

### Refactor
- rename hip_macro.h -> hip_pot_macros.h
- rename hip_pot_device.h/.cc -> hip_pot_device_global_vars.h/.cc
- move macro `__DEVICE_CONSTANT__` to file "hip_macros.h"
- **device-spline-init:** move potential table metadata copying to new function potCopyMetadata
- **eam-device:** move device spline functions to new file hip_pot_dev_eam_spline.hpp
- **types:** rename type `_type_device_pot_element` to `_type_device_pot_table_item`

### Style
- correct typos in comments and source code

### BREAKING CHANGE

- header files renaming: `hip_macros.h` -> `hip_pot_macros.h`, `hip_pot_device.h` -> `hip_pot_device_global_vars.h`.

type _type_device_pot_element is renamed to _type_device_pot_table_item


<a name="v0.2.0"></a>
## [v0.2.0] - 2022-05-15
### Build
- **cmake:** update cmake file to pass "-std=c++11" flag to hipcc and "-rdc=true" to nvcc
- **pkg:** bump dependency `potential` to v0.2.0
- **pkg:** migrate package source of `potential` to MISA-MD namespace

### Docs
- **build:** add requirements document and building document on NVIDIA GPU with nvcc

### Feat
- **device-spline-init:** add non-null assert when coping potential data from host to device

### Fix
- **compile:** add missing header "iostream" to file "hip_macros.h" to fix compiling error
- **compile:** remove `__constant__` of global variables on nvidia platform
- **compile:** fix unmet types when calling `fmin`. The func parameters should be double, not int

### Merge
- Merge branch 'develop' into master
- Merge branch 'feature-nvcc-support' into 'develop'

### Refactor
- move assignment of global device potential variables to the same file as they are defined

### BREAKING CHANGE

In potential v0.2.0, the key of potential table is changed
to the element order in table file, instead of atomic id.


<a name="v0.1.0"></a>
## v0.1.0 - 2021-05-13
### Build
- **cmake:** add cmake EXPORT installation for this lib
- **cmake:** add cmake script to build this lib

### Chore
- remove duplicate config.cmake including in CMakeLists.txt and useless header MACRO in .cpp
- add .clang-format file

### Feat
- add googletest environment with MPI support
- initial commit with README, pkg.yaml and cmake files
- **device-spline-init:** init data pointers of spline coefficients and metadata pointer on device
- **device-spline-init:** copy splines coefficients of potential tables from cpu side to device side
- **eam-device:** add feature of eam clalculation on device side

### Fix
- **eam-device:** replace function std::min/std::max, min/max with fmin/fmax in device code

### Merge
- Merge pull request [#1](https://github.com/misa-md/hip-potential/issues/1) from misa-md/feature-eam-calc
- Merge branch 'master' into feature-eam-calc
- **eam-device:** Merge branch 'fix-hip-func-max-min' into branch master

### Test
- fill data in potential tables randomly in eam potential test fixture
- support calling hip functions and writing kernel functions in tests
- **device-spline-init:** add test to check the data of spline coefficients of each table on device
- **device-spline-init:** add test for cpu-device splines coefficients copying
- **eam-device:** correct failure tests in device eam calculation
- **eam-device:** add tests of device side eam calculation: force, elec density, embed energy derivative


[Unreleased]: https://github.com/misa-md/hip-potential/compare/v0.5.2...HEAD
[v0.5.2]: https://github.com/misa-md/hip-potential/compare/v0.5.1...v0.5.2
[v0.5.1]: https://github.com/misa-md/hip-potential/compare/v0.5.0...v0.5.1
[v0.5.0]: https://github.com/misa-md/hip-potential/compare/v0.4.0...v0.5.0
[v0.4.0]: https://github.com/misa-md/hip-potential/compare/v0.3.1...v0.4.0
[v0.3.1]: https://github.com/misa-md/hip-potential/compare/v0.3.0...v0.3.1
[v0.3.0]: https://github.com/misa-md/hip-potential/compare/v0.2.0...v0.3.0
[v0.2.0]: https://github.com/misa-md/hip-potential/compare/v0.1.0...v0.2.0
