#pragma once

#ifndef __CUDACC_RTC__
    #include <cuda.h>
    #include <cuda_runtime.h>
    #include <stdexcept>
    #include <string>
#else
    typedef unsigned char uint8_t;
    typedef unsigned int uint32_t;
    typedef unsigned long long uint64_t;
    typedef signed char int8_t;
    typedef int int32_t;
    typedef long long int64_t;
#endif

#if defined(STARDUST_PRECISION_HYBRID) && defined(STARDUST_PRECISION_DOUBLE)
    #error "Define at most one precision mode."
#endif

#if !defined(STARDUST_PRECISION_HYBRID) && !defined(STARDUST_PRECISION_DOUBLE)
    #define STARDUST_PRECISION_HYBRID 1
#endif

#ifdef STARDUST_PRECISION_HYBRID
    using real = float;
    using real2 = float2;
    using real3 = float3;
    using real4 = float4;
    #define REAL_MAX REAL_MAX 3.402823466e+38F
#else
    using real = double;
    using real2 = double2;
    using real3 = double3;
    using real4 = double4;
    #define REAL_MAX REAL_MAX 1.7976931348623158e+308
#endif

#ifdef __CUDACC__
    #define CUDA_CALLABLE __host__ __device__
    #define CUDA_HOST __host__
    #define CUDA_DEVICE __device__
    #define CUDA_KERNEL __global__
#else
    #define CUDA_CALLABLE
    #define CUDA_HOST
    #define CUDA_DEVICE
    #define CUDA_KERNEL
#endif

#ifndef __CUDACC_RTC__ 

    #define STARDUST_SOURCE_LOCATION (std::string(__FILE__) + ":" + std::to_string(__LINE__))

    #define CUDA_CHECK(call) \
        do { \
            cudaError_t err = call; \
            if (err != cudaSuccess) { \
                cudaGetLastError(); \
                throw std::runtime_error("CUDA error at " + STARDUST_SOURCE_LOCATION + ": " + std::string(cudaGetErrorString(err))); \
            } \
        } while (0)

    #define CU_DRIVER_CHECK(call) \
        do { \
            CUresult err = call; \
            if (err != CUDA_SUCCESS) { \
                const char* errStr; \
                cuGetErrorString(err, &errStr); \
                throw std::runtime_error("CUDA driver error at " + STARDUST_SOURCE_LOCATION + ": " + std::string(errStr)); \
            } \
        } while (0)

#endif

CUDA_CALLABLE inline int getRequiredBlocks(int element_count, int block_size) {
    return (element_count + block_size - 1) / block_size;
}