# The allocator stack plus the memory manager/routing layer it feeds.
# Nothing here depends on the rest of the engine: only the IAllocator /
# IMemoryManager interfaces under Framework/Interface are used.
add_library(Memory
        BlockAllocator.cpp
        BuddyAllocator.cpp
        EngineAllocation.cpp
        FrameAllocator.cpp
        GpuSubAllocator.cpp
        LinearAllocator.cpp
        MemoryManager.cpp
        MemorySystem.cpp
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
