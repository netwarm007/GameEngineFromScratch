/* K-38: single translation unit instantiating the cgltf implementation.
   cgltf v1.13 is stb-style (implementation behind CGLTF_IMPLEMENTATION);
   the pinned tag ships no .c file, so the Parser target owns this one.
   See docs/architecture/glb-direct-load-design.md §2.1 / §5.1. */
#define CGLTF_IMPLEMENTATION
#include "cgltf.h"
