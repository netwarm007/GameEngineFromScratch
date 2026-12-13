# The allocator stack. Nothing here depends on the rest of the engine: only the
# IAllocator interface under Framework/Interface is used.
add_library(Memory
        BlockAllocator.cpp
        BuddyAllocator.cpp
        EngineAllocation.cpp
        FrameAllocator.cpp
        GpuSubAllocator.cpp
        LinearAllocator.cpp
        RingAllocator.cpp
        RoutingAllocator.cpp
        SizeClassAllocator.cpp
        SlabAllocator.cpp
        StackAllocator.cpp
        ThreadCacheAllocator.cpp
        TlsfAllocator.cpp
        TrackingAllocator.cpp
)
if(USE_ENGINE_ALLOCATORS)
    target_compile_definitions(Memory PUBLIC USE_ENGINE_ALLOCATORS)
    if(ENABLE_ALLOCATOR_TRACKING)
        target_compile_definitions(Memory PUBLIC ENABLE_ALLOCATOR_TRACKING)
    endif()
endif()
