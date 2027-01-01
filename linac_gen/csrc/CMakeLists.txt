cmake_minimum_required(VERSION 3.15)
project(linac_gen_csrc)

find_package(pybind11 REQUIRED)
find_package(OpenMP)

pybind11_add_module(_pic_kernels pic_kernels.cpp)
target_compile_options(_pic_kernels PRIVATE -O3 -march=native)

if(OpenMP_CXX_FOUND)
    message(STATUS "Building _pic_kernels with OpenMP (${OpenMP_CXX_VERSION})")
    target_link_libraries(_pic_kernels PRIVATE OpenMP::OpenMP_CXX)
else()
    message(STATUS "OpenMP not found — _pic_kernels will be single-threaded")
endif()

# Field-map sampling kernel.  -ffp-contract=off is REQUIRED: the kernel's
# bit-identity contract with scipy RGI (and with the pure-python fallback)
# forbids the compiler from fusing f*w + acc into FMA instructions.
pybind11_add_module(_fieldmap_kernels fieldmap_kernels.cpp)
target_compile_options(_fieldmap_kernels PRIVATE -O3 -march=native -ffp-contract=off)

if(OpenMP_CXX_FOUND)
    message(STATUS "Building _fieldmap_kernels with OpenMP")
    target_link_libraries(_fieldmap_kernels PRIVATE OpenMP::OpenMP_CXX)
endif()

# TSC deposit/gather twin.  -ffp-contract=off is REQUIRED: the kernel is
# bit-identical to the Python TSC kernels (tests/pic/test_tsc_kernels_cpp.py).
pybind11_add_module(_tsc_kernels tsc_kernels.cpp)
target_compile_options(_tsc_kernels PRIVATE -O3 -march=native -ffp-contract=off)

if(OpenMP_CXX_FOUND)
    message(STATUS "Building _tsc_kernels with OpenMP")
    target_link_libraries(_tsc_kernels PRIVATE OpenMP::OpenMP_CXX)
endif()

# Time-domain RFQ solver: the electrode field at the particles and one
# leapfrog step.  -ffp-contract=off is REQUIRED: the kernel mirrors the numpy
# step of linac_gen/rfq_td term by term (tests/rfq_td/test_fieldmap.py,
# tests/rfq_td/test_tracker.py).  setup.py has always built it; this file left
# it out up to 1.28.1.
pybind11_add_module(_rfq_td_kernels rfq_td_kernels.cpp)
target_compile_options(_rfq_td_kernels PRIVATE -O3 -march=native -ffp-contract=off)

if(OpenMP_CXX_FOUND)
    message(STATUS "Building _rfq_td_kernels with OpenMP")
    target_link_libraries(_rfq_td_kernels PRIVATE OpenMP::OpenMP_CXX)
endif()

# Networks of groups of superposed field maps.  -ffp-contract=off is REQUIRED:
# the kernel is bit-identical to linac_gen.surrogates.groups._push_numpy
# (tests/surrogates/test_groups_kernel.py).
pybind11_add_module(_slice_map_kernels slice_map_kernels.cpp)
target_compile_options(_slice_map_kernels PRIVATE -O3 -march=native -ffp-contract=off)

if(OpenMP_CXX_FOUND)
    message(STATUS "Building _slice_map_kernels with OpenMP")
    target_link_libraries(_slice_map_kernels PRIVATE OpenMP::OpenMP_CXX)
endif()
