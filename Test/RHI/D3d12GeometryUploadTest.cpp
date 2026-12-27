#include <array>
#include <cstring>
#include <iostream>

#include <wrl/client.h>

#include "D3d12Application.hpp"

using namespace My;
using Microsoft::WRL::ComPtr;

namespace {
bool CheckGeometryUpload(D3d12RHI& rhi, bool packed) {
    const std::array<float, 3> vertex{1.25f, -2.5f, 4.f};
    const std::array<uint16_t, 3> indices{2, 0, 1};
    constexpr size_t bytes = sizeof(vertex) + sizeof(indices);

    D3d12RHI::GeometryUploads uploads;
    ComPtr<ID3D12Resource> vertexBuffer, indexBuffer, backing, readback;
    const size_t vertexOffset = packed ? 16 : 0, indexOffset = packed ? 4 : 0;
    if (packed) {
        backing.Attach(rhi.AllocateGeometryBuffer(vertexOffset + sizeof(vertex), &uploads));
        if (!backing) return false;
    }
    const auto vb = rhi.CreateVertexBuffer(vertex.data(), 1, sizeof(vertex), &uploads, backing.Get(), vertexOffset);
    const auto ib = rhi.CreateIndexBuffer(indices.data(), indices.size(), sizeof(uint16_t), &uploads,
                                         backing.Get(), indexOffset);
    vertexBuffer.Attach(vb.buffer);
    indexBuffer.Attach(ib.buffer);
    if (packed) {
        if (vertexBuffer || indexBuffer ||
            vb.descriptor.BufferLocation != backing->GetGPUVirtualAddress() + vertexOffset ||
            ib.descriptor.BufferLocation != backing->GetGPUVirtualAddress() + indexOffset) return false;
    } else if (!vertexBuffer || !indexBuffer) {
        return false;
    }
    rhi.CommitGeometryUploads(uploads);

    auto* device = rhi.GetDevice();
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                IID_PPV_ARGS(&readback))) ||
        FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                              IID_PPV_ARGS(&allocator))) ||
        FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(),
                                         nullptr, IID_PPV_ARGS(&list)))) return false;

    list->CopyBufferRegion(readback.Get(), 0, packed ? backing.Get() : vertexBuffer.Get(),
                           vertexOffset, sizeof(vertex));
    list->CopyBufferRegion(readback.Get(), sizeof(vertex), packed ? backing.Get() : indexBuffer.Get(),
                           indexOffset, sizeof(indices));
    if (FAILED(list->Close())) return false;
    ID3D12CommandList* lists[]{list.Get()};
    rhi.GetGraphicsCommandQueue()->ExecuteCommandLists(1, lists);
    rhi.WaitForIdle();

    void* data = nullptr;
    const D3D12_RANGE read{0, bytes}, noWrite{0, 0};
    if (FAILED(readback->Map(0, &read, &data))) return false;
    const bool matches = std::memcmp(data, vertex.data(), sizeof(vertex)) == 0 &&
        std::memcmp(static_cast<const char*>(data) + sizeof(vertex), indices.data(), sizeof(indices)) == 0;
    readback->Unmap(0, &noWrite);
    return matches;
}

bool CheckTextureMipUpload(D3d12RHI& rhi) {
    Image img;
    img.Width = img.Height = 4;
    img.bitcount = 32;
    img.bitdepth = 8;
    img.pixel_format = PIXEL_FORMAT::RGBA8;
    img.pitch = 16;
    img.data_size = 84;
    img.data = new uint8_t[img.data_size];
    for (size_t i = 0; i < img.data_size; ++i) img.data[i] = static_cast<uint8_t>(i * 3);
    img.mipmaps = {{4, 4, 16, 0, 64}, {2, 2, 8, 64, 16}, {1, 1, 4, 80, 4}};
    ComPtr<ID3D12Resource> texture;
    texture.Attach(rhi.CreateTextureImage(img, true));
    const auto source = texture->GetDesc();
    if (source.MipLevels != img.mipmaps.size()) return false;

    auto* device = rhi.GetDevice();
    std::array<D3D12_PLACED_SUBRESOURCE_FOOTPRINT, 3> layouts{};
    UINT64 size{};
    device->GetCopyableFootprints(&source, 0, source.MipLevels, 0, layouts.data(), nullptr, nullptr, &size);
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> readback;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                IID_PPV_ARGS(&readback))) ||
        FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                              IID_PPV_ARGS(&allocator))) ||
        FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(),
                                         nullptr, IID_PPV_ARGS(&list)))) return false;
    for (UINT i = 0; i < source.MipLevels; ++i) {
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = texture.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = i;
        dst.pResource = readback.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = layouts[i];
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    if (FAILED(list->Close())) return false;
    ID3D12CommandList* lists[]{list.Get()};
    rhi.GetGraphicsCommandQueue()->ExecuteCommandLists(1, lists);
    rhi.WaitForIdle();

    void* data = nullptr;
    const D3D12_RANGE read{0, static_cast<SIZE_T>(size)}, noWrite{0, 0};
    if (FAILED(readback->Map(0, &read, &data))) return false;
    bool matches = true;
    for (size_t i = 0; i < img.mipmaps.size(); ++i) {
        const auto& mip = img.mipmaps[i];
        const auto& layout = layouts[i];
        for (size_t y = 0; y < mip.Height; ++y) {
            matches &= std::memcmp(static_cast<const uint8_t*>(data) + layout.Offset +
                                       y * layout.Footprint.RowPitch,
                                   img.data + mip.offset + y * mip.pitch, mip.pitch) == 0;
        }
    }
    readback->Unmap(0, &noWrite);
    return matches;
}
}  // namespace

int main() {
    GfxConfiguration config(8, 8, 8, 8, 24, 8, 1, 64, 64, "D3D12 geometry upload test");
    D3d12Application app(config);
    app.CreateMainWindow();
    const bool ok = app.Initialize() == 0 &&
        CheckGeometryUpload(app.GetRHI(), false) && CheckGeometryUpload(app.GetRHI(), true) &&
        CheckTextureMipUpload(app.GetRHI());
    app.Finalize();
    if (!ok) std::cerr << "D3D12 geometry or texture mip readback did not match its source\n";
    return ok ? 0 : 1;
}
