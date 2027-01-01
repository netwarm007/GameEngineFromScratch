#include "cbuffer.h"

/*
 * K-39 P1 multi-stage compute, consumer stage.
 *
 * Slot 0 is the previous stage's output, read back as unordered-access data,
 * and slot 1 receives the folded result. Any value that is not the expected
 * fold means the stage barrier between the two dispatches was missing or
 * landed in the wrong order.
 */
#define StageFoldRS "RootFlags(0), " \
    "DescriptorTable(UAV(u0, numDescriptors=2, flags=DESCRIPTORS_VOLATILE))"

RWTexture2D<float4> sourceTexture : register(u0);
RWTexture2D<float4> targetTexture : register(u1);

MYGE_ROOT_SIGNATURE(StageFoldRS)
[numthreads(4, 4, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint width, height;
    targetTexture.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    const float4 source = sourceTexture[id.xy];
    targetTexture[id.xy] = float4(source.r * 2.0 + source.g,
                                  source.b - source.r,
                                  source.g * source.g, 1.0);
}
