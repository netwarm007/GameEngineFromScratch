#include "cbuffer.h"

/*
 * K-39 P1 multi-stage compute, producer stage.
 *
 * Writes a deterministic float4 ramp so the consumer stage can prove it read a
 * completed stage rather than a partially written target. The thread group is
 * 4x4 while the tested extent is 7x3, so the dispatch deliberately rounds up
 * and the guard has to drop the extra threads.
 */
#define StageFillRS "RootFlags(0), " \
    "DescriptorTable(UAV(u0, numDescriptors=2, flags=DESCRIPTORS_VOLATILE))"

RWTexture2D<float4> outputTexture : register(u0);

MYGE_ROOT_SIGNATURE(StageFillRS)
[numthreads(4, 4, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint width, height;
    outputTexture.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    outputTexture[id.xy] = float4(float(id.x) / float(width),
                                  float(id.y) / float(height), 1.0, 0.0);
}
