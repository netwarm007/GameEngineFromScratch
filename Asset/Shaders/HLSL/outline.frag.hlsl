#include "cbuffer.h"
#include "vsoutput.h.hlsl"

// K-47 NPR inverted-hull outline fragment stage (k52-s6b). Flat ink colour; the
// authored ink tone arrives with NPRConstants (b14) in S6b WP4. No texture or
// lighting is sampled — the outline is a pure silhouette band.
MYGE_ROOT_SIGNATURE(MyRS1) float4 outline_frag_main(outline_vert_output _input)
    : SV_Target {
  return float4(0.05f, 0.05f, 0.08f, 1.0f);
}