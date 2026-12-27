#pragma once

#include "core/builtin.hpp"

#ifndef __CUDACC_RTC__
    #include <cmath>
#endif

template<class Vector>
struct VectorTraits;

template<>
struct VectorTraits<float3> {
    using Scalar = float;
};

template<>
struct VectorTraits<double3> {
    using Scalar = double;
};

template<class Vector>
concept Vector3 = requires{ typename VectorTraits<Vector>::Scalar; };

template<>
struct ScalarTraits<float> {
    using Vector = float3;
};

template<>
struct ScalarTraits<double> {
    using Vector = double3;
};

template<class Scalar>
concept FloatingPointScalar = requires{ typename ScalarTraits<Scalar>::Vector; };

template<Vector3 Vector>
using ScalarOf = typename VectorTraits<Vector>::Scalar;

template<FloatingPointScalar Scalar>
using VectorOf = typename ScalarTraits<Scalar>::Vector;


// element-wise operations

template<Vector3 Vector>
CUDA_CALLABLE inline Vector operator+(Vector a, Vector b) {
    return { a.x + b.x, a.y + b.y, a.z + b.z };
}

template<Vector3 Vector>
CUDA_CALLABLE inline Vector operator-(Vector a, Vector b) {
    return { a.x - b.x, a.y - b.y, a.z - b.z };
}

template<Vector3 Vector>
CUDA_CALLABLE inline Vector operator*(Vector a, Vector b) {
    return { a.x * b.x, a.y * b.y, a.z * b.z };
}

template<Vector3 Vector>
CUDA_CALLABLE inline Vector operator/(Vector a, Vector b) {
    return { a.x / b.x, a.y / b.y, a.z / b.z };
}


// scalar operations

template<Vector3 Vector>
CUDA_CALLABLE inline Vector operator+(Vector a, ScalarOf<Vector> s) {
    return { a.x + s, a.y + s, a.z + s };
}

template<Vector3 Vector>
CUDA_CALLABLE inline Vector operator-(Vector a, ScalarOf<Vector> s) {
    return { a.x - s, a.y - s, a.z - s };
}

template<Vector3 Vector>
CUDA_CALLABLE inline Vector operator*(Vector a, ScalarOf<Vector> s) {
    return { a.x * s, a.y * s, a.z * s };
}

template<Vector3 Vector>
CUDA_CALLABLE inline Vector operator/(Vector a, ScalarOf<Vector> s) {
    return { a.x / s, a.y / s, a.z / s };
}

template<Vector3 Vector>
CUDA_CALLABLE inline Vector operator+(ScalarOf<Vector> s, Vector a) {
    return a + s;
}

CUDA_CALLABLE inline Vector operator*(ScalarOf<Vector> s, Vector a) {
    return a * s;
}

template <Vector3 Vector>
CUDA_CALLABLE inline Vector& operator+=(Vector& a, Vector b) {
    a = a + b;
    return a;
}

template <Vector3 Vector>
CUDA_CALLABLE inline Vector& operator-=(Vector& a, Vector b) {
    a = a - b;
    return a;
}

template <Vector3 Vector>
CUDA_CALLABLE inline Vector& operator*=(Vector& a, Vector b) {
    a = a * b;
    return a;
}

template <Vector3 Vector>
CUDA_CALLABLE inline Vector& operator/=(Vector& a, Vector b) {
    a = a / b;
    return a;
}

template <Vector3 Vector>
CUDA_CALLABLE inline bool operator==(Vector a, Vector b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

template <Vector3 Vector>
CUDA_CALLABLE inline ScalarOf<Vector> dot(Vector a, Vector b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <Vector3 Vector>
CUDA_CALLABLE inline Vector cross(Vector a, Vector b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

template <Vector3 Vector>
CUDA_CALLABLE inline ScalarOf<Vector> length(Vector a) {
    return sqrt(dot(a, a));
}

// return 0 vector if length is 0
template <Vector3 Vector>
CUDA_CALLABLE inline Vector normalize(Vector a) {
    const ScalarOf<Vector> vector_length = length(a);
    if (!(vector_length > 0))
        return {0, 0, 0};
    return a * (ScalarOf<Vector>(1) / vector_length);
}


// CUB operators

template<FloatingPointScalar Scalar>
struct Minimum {
    CUDA_CALLABLE inline Scalar operator()(Scalar a, Scalar b) const {
        return fmin(a, b);
    }
};

template<FloatingPointScalar Scalar>
struct Maximum {
    CUDA_CALLABLE inline Scalar operator()(Scalar a, Scalar b) const {
        return fmax(a, b);
    }
};

template<Vector3 Vector>
struct ComponentWiseMinimum {
    CUDA_CALLABLE inline Vector operator()(Vector a, Vector b) const {
        return { fmin(a.x, b.x), fmin(a.y, b.y), fmin(a.z, b.z) };
    }
};

template <Vector3 Vector>
struct ComponentWiseMaximum {
    CUDA_CALLABLE inline Vector operator()(Vector a, Vector b) const {
        return { fmax(a.x, b.x), fmax(a.y, b.y), fmax(a.z, b.z) };
    }
};


// constructors

CUDA_CALLABLE inline real3 make_real3(real x, real y, real z) {
    return {x, y, z};
}

CUDA_CALLABLE inline real3 make_real3(real x) {
    return {x, x, x};
}

CUDA_CALLABLE inline real4 make_real4(real x, real y, real z, real w) {
    return {x, y, z, w};
}

CUDA_CALLABLE inline real4 make_real4(real x) {
    return {x, x, x, x};
}

template <Vector3 Vector>
CUDA_CALLABLE inline real3 make_real3(Vector v) {
    return {static_cast<real>(v.x), static_cast<real>(v.y), static_cast<real>(v.z)};
}

template <Vector3 Vector>
CUDA_CALLABLE inline double3 make_double3(Vector v) {
    return {static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z)};
}
