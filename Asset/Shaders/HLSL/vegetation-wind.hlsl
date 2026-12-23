float3 ApplyVegetationWind(
    float3 position,
    float3 objectOrigin,
    float3 windDirection,
    float windStrength,
    float leafPhase,
    uint windMode)
{
    const float height = max(0.0f, position.y - objectOrigin.y);
    float trunkFactor = 0.0f;
    float branchFactor = 0.0f;
    float leafFactor = 0.0f;

    if (windMode >= 1) {
        trunkFactor = height * height;
    }
    if (windMode >= 2) {
        branchFactor = height;
    }
    if (windMode >= 3) {
        leafFactor = 1.0f;
    }

    const float phase = sin(leafPhase + height * 1.7f);
    const float factor =
        windStrength * (trunkFactor * 0.015f +
                        branchFactor * 0.025f +
                        leafFactor * 0.04f * phase);
    return position + windDirection * factor;
}
