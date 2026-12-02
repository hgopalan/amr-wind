# Set amrex hydro options

set(HYDRO_SPACEDIM 3)
set(HYDRO_EB OFF)
# EBDrag uses AMReX EB only to build its blanking field. AMReX-Hydro keeps
# its non-EB code paths: with AMReX_EB on, HYDRO_NO_EB stops it from
# compiling its EB paths (they need HYDRO_EB sources that are not built).
set(HYDRO_NO_EB ${KYNEMA_SGF_ENABLE_EB})
set(HYDRO_MPI ${KYNEMA_SGF_ENABLE_MPI})
set(HYDRO_OMP ${KYNEMA_SGF_ENABLE_OPENMP})
set(HYDRO_FFT ${KYNEMA_SGF_ENABLE_FFT})
if (KYNEMA_SGF_ENABLE_CUDA)
  set(HYDRO_GPU_BACKEND CUDA CACHE STRING "HYDRO GPU type" FORCE)
elseif(KYNEMA_SGF_ENABLE_ROCM)
  set(HYDRO_GPU_BACKEND HIP CACHE STRING "HYDRO GPU type" FORCE)
elseif(KYNEMA_SGF_ENABLE_SYCL)
  set(HYDRO_GPU_BACKEND SYCL CACHE STRING "HYDRO GPU type" FORCE)
else()
  set(HYDRO_GPU_BACKEND NONE CACHE STRING "HYDRO GPU type" FORCE)
endif()

