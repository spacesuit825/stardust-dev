#pragma once

#include "core/builtin.hpp"
#include "utilities/vector_math.hpp"

CUDA_DEVICE inline int interpretFloatingPointAsInt(float value) {
    return __float_as_int(value);
}

CUDA_DEVICE inline unsigned long long interpretFloatingPointAsInt(double value) {
    return static_cast<unsigned long long>(__double_as_longlong(value));
}

CUDA_DEVICE inline float interpretIntAsFloatingPoint(int value) {
    return __int_as_float(value);
}

CUDA_DEVICE inline double interpretIntAsFloatingPoint(unsigned long long value) {
    return __longlong_as_double(static_cast<long long>(value));
}

template<FloatingPointScalar Scalar, bool PerformMin>
CUDA_DEVICE inline void atomicMinMax(Scalar* address, Scalar value) {
    using ValueBits = decltype(interpretFloatingPointAsInt(value));

    ValueBits* bit_address = reinterpret_cast<ValueBits*>(address);
    ValueBits seen = *bit_address;

    while (PerformMin ? (value < interpretIntAsFloatingPoint(seen)) : (value > interpretIntAsFloatingPoint(seen))) {
        ValueBits assumed = seen;
        seen = atomicCAS(bit_address, assumed, interpretFloatingPointAsInt(value));

        if(seen == assumed) {
            break;
        }
    }
}

template<FloatingPointScalar Scalar>
CUDA_DEVICE inline void atomicMin(Scalar* address, Scalar value) {
    atomicMinMax<Scalar, true>(address, value);
}

CUDA_DEVICE inline void atomicMax(Scalar* address, Scalar value) {
    atomicMinMax<Scalar, false>(address, value);
}

template <Vector3 Vector>
CUDA_DEVICE inline void atomicMinimum(Vector* address, Vector value) {
    atomicMinimum(&address->x, value.x);
    atomicMinimum(&address->y, value.y);
    atomicMinimum(&address->z, value.z);
}

template <Vector3 Vector>
CUDA_DEVICE inline void atomicMaximum(Vector* address, Vector value) {
    atomicMaximum(&address->x, value.x);
    atomicMaximum(&address->y, value.y);
    atomicMaximum(&address->z, value.z);
}