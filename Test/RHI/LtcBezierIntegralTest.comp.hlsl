#include "functions.h.hlsl"
#include "ltc_integrate.h.hlsl"

RWTexture2D<float4> outputTexture : register(u0);

LtcBezierCurve MakeLineCurve(float3 start, float3 end) {
    LtcBezierCurve curve;
    curve.controlPoints[0] = start;
    curve.controlPoints[1] = lerp(start, end, 1.0f / 3.0f);
    curve.controlPoints[2] = lerp(start, end, 2.0f / 3.0f);
    curve.controlPoints[3] = end;
    return curve;
}

float IntegrateStraightSquare(out bool valid) {
    float3 corners[4] = {
        float3(-1.0f, -1.0f, 2.0f), float3(1.0f, -1.0f, 2.0f),
        float3(1.0f, 1.0f, 2.0f), float3(-1.0f, 1.0f, 2.0f)};
    float sum = 0.0f;
    valid = true;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        LtcBezierCurve curve = MakeLineCurve(corners[i], corners[(i + 1) % 4]);
        bool curveValid;
        sum += IntegrateBezierClippedCosine(curve, 1000.0f, curveValid);
        valid = valid && curveValid;
    }
    return saturate(sum);
}

MYGE_ROOT_SIGNATURE("DescriptorTable(UAV(u0, numDescriptors=1))")
[numthreads(2, 2, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float3 degenerateQuad[4] = {
        float3(0.0f, 0.0f, 0.0f), float3(1.0f, 0.0f, 1.0f),
        float3(1.0f, 1.0f, 1.0f), float3(-1.0f, 1.0f, 1.0f)};
    float degenerate = IntegrateClippedCosine(degenerateQuad);

    float3 square[4] = {
        float3(-1.0f, -1.0f, 2.0f), float3(1.0f, -1.0f, 2.0f),
        float3(1.0f, 1.0f, 2.0f), float3(-1.0f, 1.0f, 2.0f)};
    float polygonIntegral = IntegrateClippedCosine(square);
    bool squareValid;
    float bezierIntegral = IntegrateStraightSquare(squareValid);

    LtcBezierCurve crossing;
    crossing.controlPoints[0] = float3(-1.0f, 0.0f, -1.0f);
    crossing.controlPoints[1] = float3(-0.5f, 1.0f, 1.0f);
    crossing.controlPoints[2] = float3(0.5f, 1.0f, 1.0f);
    crossing.controlPoints[3] = float3(1.0f, 0.0f, -0.5f);
    bool crossingValid;
    float clippedCurve = IntegrateBezierClippedCosine(
        crossing, 1e-4f, crossingValid);
    LtcBezierCurve scaledCrossing;
    [unroll]
    for (int i = 0; i < 4; ++i)
        scaledCrossing.controlPoints[i] = crossing.controlPoints[i] * 0.001f;
    bool scaledCrossingValid;
    float scaledClippedCurve = IntegrateBezierClippedCosine(
        scaledCrossing, 1e-4f, scaledCrossingValid);

    LtcBezierCurve clusteredRoots;
    clusteredRoots.controlPoints[0] = float3(0.0f, 0.0f, -0.07224f);
    clusteredRoots.controlPoints[1] =
        float3(0.0f, 0.0f, 0.11812667f);
    clusteredRoots.controlPoints[2] =
        float3(0.0f, 0.0f, -0.15850667f);
    clusteredRoots.controlPoints[3] = float3(0.0f, 0.0f, 0.09786f);
    float clusteredRootValues[3];
    int clusteredRootCount =
        FindBezierHorizonRoots(clusteredRoots, clusteredRootValues);
    bool clusteredRootsValid =
        clusteredRootCount == 3 &&
        abs(clusteredRootValues[0] - 0.3f) < 1e-4f &&
        abs(clusteredRootValues[1] - 0.301f) < 1e-4f &&
        abs(clusteredRootValues[2] - 0.8f) < 1e-4f;

    LtcBezierCurve below;
    below.controlPoints[0] = float3(-1.0f, 0.0f, -1.0f);
    below.controlPoints[1] = float3(-0.5f, 1.0f, -1.0f);
    below.controlPoints[2] = float3(0.5f, 1.0f, -1.0f);
    below.controlPoints[3] = float3(1.0f, 0.0f, -1.0f);
    bool belowValid;
    float belowIntegral =
        IntegrateBezierClippedCosine(below, 1e-4f, belowValid);

    if (id.y == 0 && id.x == 0) {
        outputTexture[id.xy] = float4(degenerate, bezierIntegral, 0.0f, 0.0f);
    } else if (id.y == 0) {
        outputTexture[id.xy] = float4(polygonIntegral, bezierIntegral, 0.0f, 0.0f);
    } else if (id.x == 0) {
        outputTexture[id.xy] = float4(clippedCurve, belowIntegral, 0.0f, 0.0f);
    } else {
        outputTexture[id.xy] =
            float4(float(squareValid && crossingValid && scaledCrossingValid &&
                         abs(clippedCurve - scaledClippedCurve) < 1e-4f &&
                         clusteredRootsValid),
                   float(belowValid), 0.0f, 0.0f);
    }
}
