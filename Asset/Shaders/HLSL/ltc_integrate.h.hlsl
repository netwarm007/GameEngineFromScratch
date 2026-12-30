float IntegrateCosineEdge(float3 a, float3 b, out bool valid) {
    float aLengthSquared = dot(a, a);
    float bLengthSquared = dot(b, b);
    if (!(aLengthSquared > 0.0f) || !(bLengthSquared > 0.0f)) {
        valid = false;
        return 0.0f;
    }
    float3 na = a * rsqrt(aLengthSquared);
    float3 nb = b * rsqrt(bLengthSquared);
    float3 axis = cross(na, nb);
    float sine = length(axis);
    valid = true;
    return sine > 1e-7f
        ? axis.z * atan2(sine, dot(na, nb)) / sine
        : 0.0f;
}

float IntegrateClippedCosine(float3 quad[4]) {
    float3 polygon[6];
    int count = 0;
    float3 prev = quad[3];
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float3 next = quad[i];
        if ((prev.z > 0.0f) != (next.z > 0.0f)) {
            float2 xy = lerp(prev.xy, next.xy, prev.z / (prev.z - next.z));
            polygon[count++] = float3(xy, 0.0f);
        }
        if (next.z > 0.0f) polygon[count++] = next;
        prev = next;
    }
    if (count < 3) return 0.0f;

    float sum = 0.0f;
    prev = polygon[count - 1];
    for (int j = 0; j < count; ++j) {
        bool valid;
        float edge = IntegrateCosineEdge(prev, polygon[j], valid);
        if (!valid) return 0.0f;
        sum += edge;
        prev = polygon[j];
    }
    return saturate(sum / (2.0f * PI));
}

struct LtcBezierCurve {
    float3 controlPoints[4];
};

float3 EvaluateBezier(LtcBezierCurve curve, float t) {
    float s = 1.0f - t;
    return curve.controlPoints[0] * (s * s * s) +
           curve.controlPoints[1] * (3.0f * s * s * t) +
           curve.controlPoints[2] * (3.0f * s * t * t) +
           curve.controlPoints[3] * (t * t * t);
}

float CubicRoot(float value) {
    return value == 0.0f
        ? 0.0f
        : sign(value) * pow(abs(value), 1.0f / 3.0f);
}

void AddBezierRoot(float root, inout int count, inout float roots[3]) {
    if (!(root >= -1e-5f && root <= 1.00001f)) return;
    root = saturate(root);
    for (int i = 0; i < count; ++i) {
        if (abs(roots[i] - root) < 1e-5f) return;
    }
    if (count < 3) roots[count++] = root;
}

void SortBezierRoots(inout float roots[3], int count) {
    for (int i = 0; i < count; ++i) {
        for (int j = i + 1; j < count; ++j) {
            if (roots[i] > roots[j]) {
                float t = roots[i];
                roots[i] = roots[j];
                roots[j] = t;
            }
        }
    }
}

int FindBezierHorizonRoots(LtcBezierCurve curve, out float roots[3]) {
    int count = 0;
    float z0 = curve.controlPoints[0].z;
    float z1 = curve.controlPoints[1].z;
    float z2 = curve.controlPoints[2].z;
    float z3 = curve.controlPoints[3].z;
    float a = -z0 + 3.0f * z1 - 3.0f * z2 + z3;
    float b = 3.0f * z0 - 6.0f * z1 + 3.0f * z2;
    float c = -3.0f * z0 + 3.0f * z1;
    float d = z0;
    float coefficientScale = max(max(abs(a), abs(b)), max(abs(c), abs(d)));
    float epsilon = max(coefficientScale * 1e-7f, 1e-20f);

    if (abs(a) <= epsilon) {
        if (abs(b) <= epsilon) {
            if (abs(c) > epsilon) AddBezierRoot(-d / c, count, roots);
        } else {
            float discriminant = c * c - 4.0f * b * d;
            if (discriminant >= 0.0f) {
                float root = sqrt(max(discriminant, 0.0f));
                if (root == 0.0f) {
                    AddBezierRoot(-c / (2.0f * b), count, roots);
                } else {
                    float q = -0.5f * (c + (c >= 0.0f ? root : -root));
                    AddBezierRoot(q / b, count, roots);
                    AddBezierRoot(d / q, count, roots);
                }
            }
        }
    } else {
        float A = b / a;
        float B = c / a;
        float C = d / a;
        float p = B - A * A / 3.0f;
        float q = (2.0f * A * A * A) / 27.0f - (A * B) / 3.0f + C;
        float halfQ = q * 0.5f;
        float thirdP = p / 3.0f;
        float discriminant = halfQ * halfQ + thirdP * thirdP * thirdP;
        float discTolerance =
            1e-7f * max(abs(halfQ * halfQ) +
                            abs(thirdP * thirdP * thirdP),
                        1e-30f);
        if (discriminant > discTolerance) {
            float root = sqrt(discriminant);
            AddBezierRoot(CubicRoot(-halfQ + root) +
                              CubicRoot(-halfQ - root) - A / 3.0f,
                          count, roots);
        } else if (discriminant < -discTolerance) {
            float radius = 2.0f * sqrt(max(-thirdP, 0.0f));
            float angle = acos(clamp(
                -halfQ / sqrt(max(-(thirdP * thirdP * thirdP), 1e-30f)),
                -1.0f, 1.0f));
            [unroll]
            for (int k = 0; k < 3; ++k) {
                AddBezierRoot(radius *
                                  cos((angle + 2.0f * PI * float(k)) / 3.0f) -
                                  A / 3.0f,
                              count, roots);
            }
        } else {
            float u = CubicRoot(-halfQ);
            AddBezierRoot(2.0f * u - A / 3.0f, count, roots);
            AddBezierRoot(-u - A / 3.0f, count, roots);
        }
    }
    SortBezierRoots(roots, count);
    return count;
}

float IntegrateBezierTriangle(float3 a, float3 midpoint, float3 b,
                              out bool valid) {
    bool abValid, bmValid, maValid;
    float ab = IntegrateCosineEdge(a, midpoint, abValid);
    float bm = IntegrateCosineEdge(midpoint, b, bmValid);
    float ma = IntegrateCosineEdge(b, a, maValid);
    valid = abValid && bmValid && maValid;
    return valid ? (ab + bm + ma) / (2.0f * PI) : 0.0f;
}

float IntegrateBezierInterval(LtcBezierCurve curve, float intervalStart,
                              float intervalEnd, float epsilon,
                              out bool valid) {
    static const int kInitialDivisions = 4;
    static const int kMaxDepth = 8;
    float sum = 0.0f;
    valid = true;
    [loop]
    for (int division = 0; division < kInitialDivisions; ++division) {
        float start = lerp(intervalStart, intervalEnd,
                           float(division) / float(kInitialDivisions));
        float end = lerp(intervalStart, intervalEnd,
                         float(division + 1) / float(kInitialDivisions));
        float stackStart[10], stackEnd[10];
        int stackDepth[10];
        int stackCount = 1;
        stackStart[0] = start;
        stackEnd[0] = end;
        stackDepth[0] = 0;

        [loop]
        while (stackCount > 0) {
            --stackCount;
            float a = stackStart[stackCount];
            float b = stackEnd[stackCount];
            int depth = stackDepth[stackCount];
            float midpoint = 0.5f * (a + b);
            float3 p0 = EvaluateBezier(curve, a);
            float3 pm = EvaluateBezier(curve, midpoint);
            float3 p1 = EvaluateBezier(curve, b);
            bool triangleValid;
            float contribution =
                IntegrateBezierTriangle(p0, pm, p1, triangleValid);
            if (!triangleValid) {
                valid = false;
                return 0.0f;
            }
            if (abs(contribution) > epsilon && depth < kMaxDepth) {
                stackStart[stackCount] = midpoint;
                stackEnd[stackCount] = b;
                stackDepth[stackCount++] = depth + 1;
                stackStart[stackCount] = a;
                stackEnd[stackCount] = midpoint;
                stackDepth[stackCount++] = depth + 1;
            } else {
                bool edgeValid;
                sum += IntegrateCosineEdge(p0, p1, edgeValid);
                if (!edgeValid) {
                    valid = false;
                    return 0.0f;
                }
            }
        }
    }
    return sum / (2.0f * PI);
}

float IntegrateBezierClippedCosine(LtcBezierCurve curve, float epsilon,
                                   out bool valid) {
    float roots[3];
    int rootCount = FindBezierHorizonRoots(curve, roots);
    float boundaries[5];
    int boundaryCount = 0;
    boundaries[boundaryCount++] = 0.0f;
    for (int i = 0; i < rootCount; ++i) {
        if (roots[i] > 1e-5f && roots[i] < 1.0f - 1e-5f)
            boundaries[boundaryCount++] = roots[i];
    }
    boundaries[boundaryCount++] = 1.0f;

    float sum = 0.0f;
    valid = true;
    [loop]
    for (int interval = 0; interval + 1 < boundaryCount; ++interval) {
        float a = boundaries[interval];
        float b = boundaries[interval + 1];
        if (b - a <= 1e-6f ||
            EvaluateBezier(curve, 0.5f * (a + b)).z <= 0.0f) {
            continue;
        }
        bool intervalValid;
        sum += IntegrateBezierInterval(curve, a, b, epsilon, intervalValid);
        if (!intervalValid) {
            valid = false;
            return 0.0f;
        }
    }
    return sum;
}

LtcBezierCurve TransformAreaBezierCurve(AreaLightBezierSegment segment,
                                        float3 position, float3 tangent,
                                        float3 bitangent, float3 normal,
                                        float4 matrix) {
    LtcBezierCurve result;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float3 offset = segment.controlPoints[i].xyz - position;
        float3 local = float3(dot(offset, tangent), dot(offset, bitangent),
                              dot(offset, normal));
        result.controlPoints[i] =
            float3(matrix.x * local.x + matrix.z * local.z, local.y,
                   matrix.y * local.x + matrix.w * local.z);
    }
    return result;
}

#ifndef LTC_INTEGRATION_TEST
float IntegrateAreaBezierLtc(Light light, float3 position, float3 tangent,
                             float3 bitangent, float3 normal, float4 matrix,
                             float epsilon) {
    float sum = 0.0f;
    [loop]
    for (int i = 0; i < light.lightAreaBezierCount; ++i) {
        AreaLightBezierSegment segment = areaLightBezierSegments[
            light.lightAreaBezierStart + i];
        LtcBezierCurve curve = TransformAreaBezierCurve(
            segment, position, tangent, bitangent, normal, matrix);
        bool valid;
        float integral =
            IntegrateBezierClippedCosine(curve, epsilon, valid);
        if (!valid) return 0.0f;
        sum += integral;
    }
    return saturate(sum);
}
#endif
