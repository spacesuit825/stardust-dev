#pragma once

#include "utilities/vector_math.hpp"

// refer https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation

namespace stardust {

    template<FloatingPointScalar Scalar>
    struct alignas(4 * sizeof(Scalar)) quaternion_t {
        Scalar x = 0, y = 0, z = 0, w = 1;
    };

    using quaternion = quaternion_t<real>;

    template <FloatingPointScalar Scalar>
    CUDA_CALLABLE inline quaternion_t<Scalar> operator*(quaternion_t<Scalar> a, quaternion_t<Scalar> b) {
        return {
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
        };
    }

    template<FloatingPointScalar Scalar>
    CUDA_CALLABLE inline quaternion_t<Scalar> conjugate(quaternion_t<Scalar> q) {
        return {-q.x, -q.y, -q.z, q.w};
    }

    template<FloatingPointScalar Scalar>
    CUDA_CALLABLE inline quaternion_t<Scalar> normalise(quaternion_t<Scalar> q) {
        const Scalar q_length = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if (q_length <= 0) return {};
        const Scalar inv_length = Scalar(1) / q_length;
        return {q.x * inv_length, q.y * inv_length, q.z * inv_length, q.w * inv_length};
    }

    // v' = v + 2 q_v x (q_v x v + w v)
    // operate in vector precision
    template<FloatingPointScalar Scalar, Vector3 Vector>
    CUDA_CALLABLE inline Vector rotate(quaternion_t<Scalar> q, Vector v) {
        using VectorScalar = ScalarOf<Vector>;
        const Vector q_v = {static_cast<VectorScalar>(q.x), static_cast<VectorScalar>(q.y), static_cast<VectorScalar>(q.z)};
        return v + VectorScalar(2) * cross(q_v, cross(q_v, v) + static_cast<VectorScalar>(q.w) * v);
    }

    template<FloatingPointScalar Scalar, Vector3 Vector>
    CUDA_CALLABLE inline Vector rotateInverse(quaternion_t<Scalar> q, Vector v) {
        return (rotate(conjugate(q), v));
    }

}