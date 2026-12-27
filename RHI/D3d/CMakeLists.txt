add_library(D3dRHI
    D3d12GraphicsManager.cpp
    D3d12PipelineStateManager.cpp
    D3d12RHI.cpp
    imgui_impl_dx12.cpp
)

target_link_libraries(D3dRHI
    Manager
    Memory
    d3d12
    dxgi
    windowscodecs
    ole32
)
