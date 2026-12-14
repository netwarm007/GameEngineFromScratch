#pragma once
#include <algorithm>
#include <cmath>

#include "Curve.hpp"
#include "MatrixComposeDecompose.hpp"
#include "geommath.hpp"

namespace My {
template <typename TVAL, typename TPARAM>
class Linear : public CurveBase, public Curve<TVAL, TPARAM> {
   public:
    Linear() : CurveBase(CurveType::kLinear) {}
    explicit Linear(const std::vector<TVAL> knots) : Linear() {
        Curve<TVAL, TPARAM>::m_Knots = knots;
    }

    Linear(const TVAL* knots, const size_t count) : Linear() {
        for (size_t i = 0; i < count; i++) {
            Curve<TVAL, TPARAM>::m_Knots.push_back(knots[i]);
        }
    }

    TPARAM Reverse(TVAL t, size_t& index) const final {
        TVAL t1{0};
        TVAL t2{0};

        if (Curve<TVAL, TPARAM>::m_Knots.size() < 2) return TPARAM(0);

        if (t <= Curve<TVAL, TPARAM>::m_Knots.front()) {
            index = 0;
            return TPARAM(0);
        }

        if (t >= Curve<TVAL, TPARAM>::m_Knots.back()) {
            index = Curve<TVAL, TPARAM>::m_Knots.size();
            return TPARAM(1);
        }

        for (size_t i = 1; i < Curve<TVAL, TPARAM>::m_Knots.size(); i++) {
            if (t >= Curve<TVAL, TPARAM>::m_Knots[i]) continue;

            t1 = Curve<TVAL, TPARAM>::m_Knots[i - 1];
            t2 = Curve<TVAL, TPARAM>::m_Knots[i];
            index = i;
            break;
        }

        return TPARAM((t - t1) / (t2 - t1));
    }

    [[nodiscard]] TVAL Interpolate(TPARAM s, const size_t index) const final {
        if (Curve<TVAL, TPARAM>::m_Knots.empty()) return static_cast<TVAL>(0);

        if (Curve<TVAL, TPARAM>::m_Knots.size() == 1)
            return Curve<TVAL, TPARAM>::m_Knots[0];
        else if (Curve<TVAL, TPARAM>::m_Knots.size() < index + 1)
            return Curve<TVAL, TPARAM>::m_Knots.back();
        else if (index == 0)
            return Curve<TVAL, TPARAM>::m_Knots.front();
        else {
            auto t1 = Curve<TVAL, TPARAM>::m_Knots[index - 1];
            auto t2 = Curve<TVAL, TPARAM>::m_Knots[index];

            return (TPARAM(1) - s) * t1 + s * t2;
        }
    }
};

template <typename T>
class Linear<Quaternion<T>, T> : public CurveBase,
                                 public Curve<Quaternion<T>, T> {
   public:
    Linear() : CurveBase(CurveType::kLinear) {}
    explicit Linear(const std::vector<Quaternion<T>> knots) : Linear() {
        Curve<Quaternion<T>, T>::m_Knots = knots;
    }

    Linear(const Quaternion<T>* knots, const size_t count) : Linear() {
        for (size_t i = 0; i < count; i++) {
            Curve<Quaternion<T>, T>::m_Knots.push_back(knots[i]);
        }
    }

    T Reverse(Quaternion<T> v, size_t& index) const final {
        T result = 0;
        assert(0);

        return result;
    }

    [[nodiscard]] Quaternion<T> Interpolate(T s,
                                            const size_t index) const final {
        Quaternion<T> result{0};
        assert(0);

        return result;
    }
};

template <>
class Linear<Matrix4X4f, float> : public CurveBase,
                                  public Curve<Matrix4X4f, float> {
   private:
    static Quaternion<float> RotationQuaternion(const Matrix3X3f& rotation) {
        const auto m = [&](size_t row, size_t column) {
            return rotation[column][row];
        };
        Quaternion<float> q;
        const float trace = m(0, 0) + m(1, 1) + m(2, 2);
        if (trace > 0.0f) {
            const float scale = 2.0f * std::sqrt(trace + 1.0f);
            q[3] = 0.25f * scale;
            q[0] = (m(2, 1) - m(1, 2)) / scale;
            q[1] = (m(0, 2) - m(2, 0)) / scale;
            q[2] = (m(1, 0) - m(0, 1)) / scale;
        } else if (m(0, 0) > m(1, 1) && m(0, 0) > m(2, 2)) {
            const float scale = 2.0f * std::sqrt(1.0f + m(0, 0) - m(1, 1) - m(2, 2));
            q[3] = (m(2, 1) - m(1, 2)) / scale;
            q[0] = 0.25f * scale;
            q[1] = (m(0, 1) + m(1, 0)) / scale;
            q[2] = (m(0, 2) + m(2, 0)) / scale;
        } else if (m(1, 1) > m(2, 2)) {
            const float scale = 2.0f * std::sqrt(1.0f + m(1, 1) - m(0, 0) - m(2, 2));
            q[3] = (m(0, 2) - m(2, 0)) / scale;
            q[0] = (m(0, 1) + m(1, 0)) / scale;
            q[1] = 0.25f * scale;
            q[2] = (m(1, 2) + m(2, 1)) / scale;
        } else {
            const float scale = 2.0f * std::sqrt(1.0f + m(2, 2) - m(0, 0) - m(1, 1));
            q[3] = (m(1, 0) - m(0, 1)) / scale;
            q[0] = (m(0, 2) + m(2, 0)) / scale;
            q[1] = (m(1, 2) + m(2, 1)) / scale;
            q[2] = 0.25f * scale;
        }
        return q;
    }

    static void SplitBasis(const Matrix4X4f& matrix, Matrix3X3f& rotation,
                           Matrix3X3f& stretch) {
        Matrix3X3f basis;
        for (size_t row = 0; row < 3; ++row)
            for (size_t column = 0; column < 3; ++column)
                basis[row][column] = matrix[row][column];
        MatrixPolarDecompose(basis, rotation, stretch);
        const float determinant =
            rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1]) -
            rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0]) +
            rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0]);
        if (determinant < 0.0f) {
            for (size_t row = 0; row < 3; ++row)
                for (size_t column = 0; column < 3; ++column) {
                    rotation[row][column] = -rotation[row][column];
                    stretch[row][column] = -stretch[row][column];
                }
        }
    }

    static Quaternion<float> InterpolateRotation(Quaternion<float> a,
                                                  Quaternion<float> b, float s) {
        float dot = 0.0f;
        for (size_t i = 0; i < 4; ++i) dot += a[i] * b[i];
        if (dot < 0.0f) {
            dot = -dot;
            for (size_t i = 0; i < 4; ++i) b[i] = -b[i];
        }
        dot = (std::min)(1.0f, dot);
        float weightA = 1.0f - s, weightB = s;
        if (dot < 0.9995f) {
            const float angle = std::acos(dot);
            const float denominator = std::sin(angle);
            weightA = std::sin((1.0f - s) * angle) / denominator;
            weightB = std::sin(s * angle) / denominator;
        }
        Quaternion<float> result;
        float lengthSquared = 0.0f;
        for (size_t i = 0; i < 4; ++i) {
            result[i] = weightA * a[i] + weightB * b[i];
            lengthSquared += result[i] * result[i];
        }
        const float inverseLength = 1.0f / std::sqrt(lengthSquared);
        for (size_t i = 0; i < 4; ++i) result[i] *= inverseLength;
        return result;
    }

   public:
    Linear() : CurveBase(CurveType::kLinear) {}
    explicit Linear(const std::vector<Matrix4X4f>& knots) : Linear() {
        Curve<Matrix4X4f, float>::m_Knots = knots;
    }

    Linear(const Matrix4X4f* knots, const size_t count) : Linear() {
        for (size_t i = 0; i < count; i++) {
            Curve<Matrix4X4f, float>::m_Knots.push_back(knots[i]);
        }
    }

    float Reverse(Matrix4X4f v, size_t& index) const final {
        float result = 0.0f;
        assert(0);

        return result;
    }

    [[nodiscard]] Matrix4X4f Interpolate(float s,
                                         const size_t index) const final {
        Matrix4X4f result;
        BuildIdentityMatrix(result);
        if (Curve<Matrix4X4f, float>::m_Knots.empty()) return result;
        if (Curve<Matrix4X4f, float>::m_Knots.size() == 1)
            return Curve<Matrix4X4f, float>::m_Knots[0];
        else if (Curve<Matrix4X4f, float>::m_Knots.size() < index + 1)
            return Curve<Matrix4X4f, float>::m_Knots.back();
        else if (index == 0)
            return Curve<Matrix4X4f, float>::m_Knots.front();
        else {
            const auto& v1 = Curve<Matrix4X4f, float>::m_Knots[index - 1];
            const auto& v2 = Curve<Matrix4X4f, float>::m_Knots[index];
            if (s == 0.0f) return v1;
            if (s == 1.0f) return v2;

            Matrix3X3f rotation1, rotation2, stretch1, stretch2;
            SplitBasis(v1, rotation1, stretch1);
            SplitBasis(v2, rotation2, stretch2);
            Matrix4X4f rotation;
            MatrixRotationQuaternion(rotation, InterpolateRotation(
                RotationQuaternion(rotation1), RotationQuaternion(rotation2), s));
            for (size_t row = 0; row < 3; ++row) {
                for (size_t column = 0; column < 3; ++column) {
                    result[row][column] = 0.0f;
                    for (size_t k = 0; k < 3; ++k)
                        result[row][column] +=
                            ((1.0f - s) * stretch1[row][k] + s * stretch2[row][k]) *
                            rotation[k][column];
                }
                result[3][row] = (1.0f - s) * v1[3][row] + s * v2[3][row];
            }
        }

        return result;
    }
};
}  // namespace My
