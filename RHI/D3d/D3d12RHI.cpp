#include <chrono>
#include <string>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <system_error>
#include <wincodec.h>
#include <wrl/client.h>

#include "D3d/D3d12Utility.hpp"
#include "D3d12RHI.hpp"
#include "portable.hpp"

using namespace My;

#ifdef DEBUG
#define my_assert(x) assert(x)
#else
#define my_assert(x)                                                        \
    if (!(x)) {                                                             \
        std::cerr << "Assert failed " << __FILE__ << ":" << __LINE__ << " " \
                  << #x << "\n";                                            \
        exit(-1);                                                           \
    }
#endif

namespace {
void RequireInitialization(HRESULT result, const char* operation) {
    if (FAILED(result)) {
        throw std::system_error(static_cast<int>(result),
                                std::system_category(), operation);
    }
}

D3D12_SUBRESOURCE_DATA PrepareTextureData(const Image& image,
                                         std::vector<uint8_t>& converted) {
    D3D12_SUBRESOURCE_DATA data{};
    if (!image.compressed && (image.pixel_format == PIXEL_FORMAT::RGB8 ||
                              image.pixel_format == PIXEL_FORMAT::RGB16)) {
        const size_t componentBytes = image.pixel_format == PIXEL_FORMAT::RGB8 ? 1 : 2;
        my_assert(image.data && image.pitch >= static_cast<size_t>(image.Width) * 3 * componentBytes);
        converted.resize(static_cast<size_t>(image.Width) * image.Height * 4 * componentBytes);
        for (uint32_t y = 0; y < image.Height; ++y) {
            const auto* source = image.data + y * image.pitch;
            auto* target = converted.data() + static_cast<size_t>(y) * image.Width * 4 * componentBytes;
            for (uint32_t x = 0; x < image.Width; ++x) {
                auto* pixel = target + x * 4 * componentBytes;
                memcpy(pixel, source + x * 3 * componentBytes, 3 * componentBytes);
                if (componentBytes == 1) {
                    pixel[3] = 255;
                } else {
                    const uint16_t alpha = image.is_float ? 0x3c00 : 0xffff;
                    memcpy(pixel + 6, &alpha, sizeof(alpha));
                }
            }
        }
        data.pData = converted.data();
        data.RowPitch = static_cast<LONG_PTR>(image.Width) * 4 * componentBytes;
        data.SlicePitch = data.RowPitch * image.Height;
    } else {
        data.pData = image.data;
        data.RowPitch = image.pitch;
        data.SlicePitch = image.compressed ? image.data_size : image.pitch * image.Height;
    }
    return data;
}
}

DXGI_FORMAT D3d12RHI::getDxgiFormat(const Image& img) {
    DXGI_FORMAT format;

    if (img.compressed) {
        switch (img.compress_format) {
            case COMPRESSED_FORMAT::BC1:
            case COMPRESSED_FORMAT::DXT1:
                format = ::DXGI_FORMAT_BC1_UNORM;
                break;
            case COMPRESSED_FORMAT::BC2:
            case COMPRESSED_FORMAT::DXT3:
                format = ::DXGI_FORMAT_BC2_UNORM;
                break;
            case COMPRESSED_FORMAT::BC3:
            case COMPRESSED_FORMAT::DXT5:
                format = ::DXGI_FORMAT_BC3_UNORM;
                break;
            case COMPRESSED_FORMAT::BC4:
                format = ::DXGI_FORMAT_BC4_UNORM;
                break;
            case COMPRESSED_FORMAT::BC5:
                format = ::DXGI_FORMAT_BC5_UNORM;
                break;
            case COMPRESSED_FORMAT::BC6H:
                format = ::DXGI_FORMAT_BC6H_UF16;
                break;
            case COMPRESSED_FORMAT::BC7:
                format = ::DXGI_FORMAT_BC7_UNORM;
                break;
            default:
                my_assert(0);
        }
    } else {
        switch (img.pixel_format) {
            case PIXEL_FORMAT::R8:
                format = ::DXGI_FORMAT_R8_UNORM;
                break;
            case PIXEL_FORMAT::RG8:
                format = ::DXGI_FORMAT_R8G8_UNORM;
                break;
            case PIXEL_FORMAT::RGB8:
            case PIXEL_FORMAT::RGBA8:
                format = ::DXGI_FORMAT_R8G8B8A8_UNORM;
                break;
            case PIXEL_FORMAT::R16:
                format = img.is_float ? DXGI_FORMAT_R16_FLOAT : DXGI_FORMAT_R16_UNORM;
                break;
            case PIXEL_FORMAT::RG16:
                format = img.is_float ? DXGI_FORMAT_R16G16_FLOAT : DXGI_FORMAT_R16G16_UNORM;
                break;
            case PIXEL_FORMAT::RGB16:
            case PIXEL_FORMAT::RGBA16:
                format = img.is_float ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R16G16B16A16_UNORM;
                break;
            default:
                std::cerr << "Unsupported D3D12 pixel format: "
                          << static_cast<int>(img.pixel_format) << std::endl;
                my_assert(0);
        }
    }

    return format;
}

DXGI_FORMAT My::D3d12RHI::getDxgiFormat(
    const RenderGraph::TextureFormat::Enum& fmt) {
    DXGI_FORMAT format;

    switch (fmt) {
        case RenderGraph::TextureFormat::B5G5R5A1_UNORM:
            format = ::DXGI_FORMAT_B5G5R5A1_UNORM;
            break;
        case RenderGraph::TextureFormat::B5G6R5_UNORM:
            format = ::DXGI_FORMAT_B5G6R5_UNORM;
            break;
        case RenderGraph::TextureFormat::B8G8R8A8_TYPELESS:
            format = ::DXGI_FORMAT_B8G8R8A8_TYPELESS;
            break;
        case RenderGraph::TextureFormat::B8G8R8A8_UNORM:
            format = ::DXGI_FORMAT_B8G8R8A8_UNORM;
            break;
        case RenderGraph::TextureFormat::B8G8R8A8_UNORM_SRGB:
            format = ::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
            break;
        case RenderGraph::TextureFormat::B8G8R8X8_TYPELESS:
            format = ::DXGI_FORMAT_B8G8R8X8_TYPELESS;
            break;
        case RenderGraph::TextureFormat::B8G8R8X8_UNORM:
            format = ::DXGI_FORMAT_B8G8R8X8_UNORM;
            break;
        case RenderGraph::TextureFormat::B8G8R8X8_UNORM_SRGB:
            format = ::DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
            break;
        case RenderGraph::TextureFormat::BC1_TYPELESS:
            format = ::DXGI_FORMAT_BC1_TYPELESS;
            break;
        case RenderGraph::TextureFormat::BC1_UNORM:
            format = ::DXGI_FORMAT_BC1_UNORM;
            break;
        case RenderGraph::TextureFormat::BC1_UNORM_SRGB:
            format = ::DXGI_FORMAT_BC1_UNORM_SRGB;
            break;
        case RenderGraph::TextureFormat::BC2_TYPELESS:
            format = ::DXGI_FORMAT_BC2_TYPELESS;
            break;
        case RenderGraph::TextureFormat::BC2_UNORM:
            format = ::DXGI_FORMAT_BC2_UNORM;
            break;
        case RenderGraph::TextureFormat::BC2_UNORM_SRGB:
            format = ::DXGI_FORMAT_BC2_UNORM_SRGB;
            break;
        case RenderGraph::TextureFormat::BC3_TYPELESS:
            format = ::DXGI_FORMAT_BC3_TYPELESS;
            break;
        case RenderGraph::TextureFormat::BC3_UNORM:
            format = ::DXGI_FORMAT_BC3_UNORM;
            break;
        case RenderGraph::TextureFormat::BC3_UNORM_SRGB:
            format = ::DXGI_FORMAT_BC3_UNORM_SRGB;
            break;
        case RenderGraph::TextureFormat::BC4_TYPELESS:
            format = ::DXGI_FORMAT_BC4_TYPELESS;
            break;
        case RenderGraph::TextureFormat::BC4_UNORM:
            format = ::DXGI_FORMAT_BC4_UNORM;
            break;
        case RenderGraph::TextureFormat::BC4_SNORM:
            format = ::DXGI_FORMAT_BC4_SNORM;
            break;
        case RenderGraph::TextureFormat::BC5_TYPELESS:
            format = ::DXGI_FORMAT_BC5_TYPELESS;
            break;
        case RenderGraph::TextureFormat::BC5_UNORM:
            format = ::DXGI_FORMAT_BC5_UNORM;
            break;
        case RenderGraph::TextureFormat::BC5_SNORM:
            format = ::DXGI_FORMAT_BC5_SNORM;
            break;
        case RenderGraph::TextureFormat::BC6H_TYPELESS:
            format = ::DXGI_FORMAT_BC6H_TYPELESS;
            break;
        case RenderGraph::TextureFormat::BC6H_UF16:
            format = ::DXGI_FORMAT_BC6H_UF16;
            break;
        case RenderGraph::TextureFormat::BC6H_SF16:
            format = ::DXGI_FORMAT_BC6H_SF16;
            break;
        case RenderGraph::TextureFormat::BC7_TYPELESS:
            format = ::DXGI_FORMAT_BC7_TYPELESS;
            break;
        case RenderGraph::TextureFormat::BC7_UNORM:
            format = ::DXGI_FORMAT_BC7_UNORM;
            break;
        case RenderGraph::TextureFormat::BC7_UNORM_SRGB:
            format = ::DXGI_FORMAT_BC7_UNORM_SRGB;
            break;
        case RenderGraph::TextureFormat::D16_UNORM:
            format = ::DXGI_FORMAT_D16_UNORM;
            break;
        case RenderGraph::TextureFormat::D24_UNORM_S8_UINT:
            format = ::DXGI_FORMAT_D24_UNORM_S8_UINT;
            break;
        case RenderGraph::TextureFormat::D24_UNORM_X8_UINT:
            format = ::DXGI_FORMAT_D24_UNORM_S8_UINT;
            break;
        case RenderGraph::TextureFormat::D32_FLOAT:
            format = ::DXGI_FORMAT_D32_FLOAT;
            break;
        case RenderGraph::TextureFormat::D32_FLOAT_S8X24_UINT:
            format = ::DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
            break;
        case RenderGraph::TextureFormat::FORCE_UINT:
            format = ::DXGI_FORMAT_FORCE_UINT;
            break;
        case RenderGraph::TextureFormat::R10G10B10_XR_BIAS_A2_UNORM:
            format = ::DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM;
            break;
        case RenderGraph::TextureFormat::R10G10B10A2_TYPELESS:
            format = ::DXGI_FORMAT_R10G10B10A2_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R10G10B10A2_UINT:
            format = ::DXGI_FORMAT_R10G10B10A2_UINT;
            break;
        case RenderGraph::TextureFormat::R10G10B10A2_UNORM:
            format = ::DXGI_FORMAT_R10G10B10A2_UNORM;
            break;
        case RenderGraph::TextureFormat::R11G11B10_FLOAT:
            format = ::DXGI_FORMAT_R11G11B10_FLOAT;
            break;
        case RenderGraph::TextureFormat::R16_TYPELESS:
            format = ::DXGI_FORMAT_R16_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R16_FLOAT:
            format = ::DXGI_FORMAT_R16_FLOAT;
            break;
        case RenderGraph::TextureFormat::R16_SINT:
            format = ::DXGI_FORMAT_R16_SINT;
            break;
        case RenderGraph::TextureFormat::R16_UINT:
            format = ::DXGI_FORMAT_R16_UINT;
            break;
        case RenderGraph::TextureFormat::R16_UNORM:
            format = ::DXGI_FORMAT_R16_UNORM;
            break;
        case RenderGraph::TextureFormat::R16_SNORM:
            format = ::DXGI_FORMAT_R16_SNORM;
            break;
        case RenderGraph::TextureFormat::R16G16_TYPELESS:
            format = ::DXGI_FORMAT_R16G16_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R16G16_FLOAT:
            format = ::DXGI_FORMAT_R16G16_FLOAT;
            break;
        case RenderGraph::TextureFormat::R16G16_SINT:
            format = ::DXGI_FORMAT_R16G16_SINT;
            break;
        case RenderGraph::TextureFormat::R16G16_UINT:
            format = ::DXGI_FORMAT_R16G16_UINT;
            break;
        case RenderGraph::TextureFormat::R16G16_UNORM:
            format = ::DXGI_FORMAT_R16G16_UNORM;
            break;
        case RenderGraph::TextureFormat::R16G16_SNORM:
            format = ::DXGI_FORMAT_R16G16_SNORM;
            break;
        case RenderGraph::TextureFormat::R16G16B16A16_TYPELESS:
            format = ::DXGI_FORMAT_R16G16B16A16_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R16G16B16A16_FLOAT:
            format = ::DXGI_FORMAT_R16G16B16A16_FLOAT;
            break;
        case RenderGraph::TextureFormat::R16G16B16A16_SINT:
            format = ::DXGI_FORMAT_R16G16B16A16_SINT;
            break;
        case RenderGraph::TextureFormat::R16G16B16A16_UINT:
            format = ::DXGI_FORMAT_R16G16B16A16_UINT;
            break;
        case RenderGraph::TextureFormat::R16G16B16A16_UNORM:
            format = ::DXGI_FORMAT_R16G16B16A16_UNORM;
            break;
        case RenderGraph::TextureFormat::R16G16B16A16_SNORM:
            format = ::DXGI_FORMAT_R16G16B16A16_SNORM;
            break;
        case RenderGraph::TextureFormat::R32_TYPELESS:
            format = ::DXGI_FORMAT_R32_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R32_FLOAT:
            format = ::DXGI_FORMAT_R32_FLOAT;
            break;
        case RenderGraph::TextureFormat::R32_SINT:
            format = ::DXGI_FORMAT_R32_SINT;
            break;
        case RenderGraph::TextureFormat::R32_UINT:
            format = ::DXGI_FORMAT_R32_UINT;
            break;
        case RenderGraph::TextureFormat::R32G32_TYPELESS:
            format = ::DXGI_FORMAT_R32G32_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R32G32_FLOAT:
            format = ::DXGI_FORMAT_R32G32_FLOAT;
            break;
        case RenderGraph::TextureFormat::R32G32_UINT:
            format = ::DXGI_FORMAT_R32G32_UINT;
            break;
        case RenderGraph::TextureFormat::R32G32_SINT:
            format = ::DXGI_FORMAT_R32G32_SINT;
            break;
        case RenderGraph::TextureFormat::R32G32B32_TYPELESS:
            format = ::DXGI_FORMAT_R32G32B32_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R32G32B32_FLOAT:
            format = ::DXGI_FORMAT_R32G32B32_FLOAT;
            break;
        case RenderGraph::TextureFormat::R32G32B32_UINT:
            format = ::DXGI_FORMAT_R32G32B32_UINT;
            break;
        case RenderGraph::TextureFormat::R32G32B32_SINT:
            format = ::DXGI_FORMAT_R32G32B32_SINT;
            break;
        case RenderGraph::TextureFormat::R32G32B32A32_TYPELESS:
            format = ::DXGI_FORMAT_R32G32B32A32_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R32G32B32A32_FLOAT:
            format = ::DXGI_FORMAT_R32G32B32A32_FLOAT;
            break;
        case RenderGraph::TextureFormat::R32G32B32A32_UINT:
            format = ::DXGI_FORMAT_R32G32B32A32_UINT;
            break;
        case RenderGraph::TextureFormat::R32G32B32A32_SINT:
            format = ::DXGI_FORMAT_R32G32B32A32_SINT;
            break;
        case RenderGraph::TextureFormat::R8_TYPELESS:
            format = ::DXGI_FORMAT_R8_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R8_UINT:
            format = ::DXGI_FORMAT_R8_UINT;
            break;
        case RenderGraph::TextureFormat::R8_SINT:
            format = ::DXGI_FORMAT_R8_SINT;
            break;
        case RenderGraph::TextureFormat::R8_UNORM:
            format = ::DXGI_FORMAT_R8_UNORM;
            break;
        case RenderGraph::TextureFormat::R8_SNORM:
            format = ::DXGI_FORMAT_R8_SNORM;
            break;
        case RenderGraph::TextureFormat::R8G8_TYPELESS:
            format = ::DXGI_FORMAT_R8G8_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R8G8_UINT:
            format = ::DXGI_FORMAT_R8G8_UINT;
            break;
        case RenderGraph::TextureFormat::R8G8_SINT:
            format = ::DXGI_FORMAT_R8G8_SINT;
            break;
        case RenderGraph::TextureFormat::R8G8_UNORM:
            format = ::DXGI_FORMAT_R8G8_UNORM;
            break;
        case RenderGraph::TextureFormat::R8G8_SNORM:
            format = ::DXGI_FORMAT_R8G8_SNORM;
            break;
        case RenderGraph::TextureFormat::R8G8B8A8_TYPELESS:
            format = ::DXGI_FORMAT_R8G8B8A8_TYPELESS;
            break;
        case RenderGraph::TextureFormat::R8G8B8A8_UINT:
            format = ::DXGI_FORMAT_R8G8B8A8_UINT;
            break;
        case RenderGraph::TextureFormat::R8G8B8A8_SINT:
            format = ::DXGI_FORMAT_R8G8B8A8_SINT;
            break;
        case RenderGraph::TextureFormat::R8G8B8A8_UNORM:
            format = ::DXGI_FORMAT_R8G8B8A8_UNORM;
            break;
        case RenderGraph::TextureFormat::R8G8B8A8_SNORM:
            format = ::DXGI_FORMAT_R8G8B8A8_SNORM;
            break;
        case RenderGraph::TextureFormat::R8G8B8A8_UNORM_SRGB:
            format = ::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
            break;
        case RenderGraph::TextureFormat::R9G9B9E5_SHAREDEXP:
            format = ::DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
            break;
        case RenderGraph::TextureFormat::S8_UINT:
            format = ::DXGI_FORMAT_R8_UINT;
            break;
        case RenderGraph::TextureFormat::UNKNOWN:
            format = ::DXGI_FORMAT_UNKNOWN;
        default:
            my_assert(0);
            break;
    }

    return format;
}

D3D12_RASTERIZER_DESC My::D3d12RHI::getRasterizerDesc(
    const RenderGraph::RasterizerState& state) {
    D3D12_RASTERIZER_DESC desc;
    desc.AntialiasedLineEnable = false;
    desc.ForcedSampleCount = 0;
    desc.ConservativeRaster = (state.conservative ? D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON : D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF);
    switch (state.cull_mode) {
        case RenderGraph::CullMode::Back:
            desc.CullMode = D3D12_CULL_MODE_BACK;
            break;
        case RenderGraph::CullMode::Front:
            desc.CullMode = D3D12_CULL_MODE_FRONT;
            break;
        case RenderGraph::CullMode::None:
            desc.CullMode = D3D12_CULL_MODE_NONE;
            break;
        default:
            my_assert(0);
    }
    desc.DepthBias = state.depth_bias;
    desc.DepthBiasClamp = state.depth_bias_clamp;
    desc.DepthClipEnable = state.depth_clip_enabled;
    switch (state.fill_mode) {
        case RenderGraph::FillMode::Point:
        case RenderGraph::FillMode::Solid:
            desc.FillMode = D3D12_FILL_MODE_SOLID;
            break;
        case RenderGraph::FillMode::Wireframe:
            desc.FillMode = D3D12_FILL_MODE_WIREFRAME;
            break;
        default:
            my_assert(0);
    }
    desc.SlopeScaledDepthBias = state.slope_scaled_depth_bias;
    desc.FrontCounterClockwise = state.front_counter_clockwise;
    desc.MultisampleEnable = state.multisample_enabled;

    return desc;
}

D3D12_RENDER_TARGET_BLEND_DESC My::D3d12RHI::getRenderTargetBlendDesc(
    const RenderGraph::RenderTargetBlend& blend) {
    D3D12_RENDER_TARGET_BLEND_DESC desc;

    desc.BlendEnable = blend.blend_enable;
    desc.RenderTargetWriteMask = blend.color_write_mask;
    auto getBlendOp = [](RenderGraph::BlendOperation::Enum op)->D3D12_BLEND_OP{
        switch (op) {
            case RenderGraph::BlendOperation::Add:
                return D3D12_BLEND_OP_ADD;
            case RenderGraph::BlendOperation::Subtract:
                return D3D12_BLEND_OP_SUBTRACT;
            case RenderGraph::BlendOperation::RevSubtract:
                return D3D12_BLEND_OP_REV_SUBTRACT;
            case RenderGraph::BlendOperation::Min:
                return D3D12_BLEND_OP_MIN;
            case RenderGraph::BlendOperation::Max:
                return D3D12_BLEND_OP_MAX;
            default:
                my_assert(0);
                return D3D12_BLEND_OP_ADD;
        }
    };
    desc.BlendOp = getBlendOp(blend.blend_operation);
    desc.BlendOpAlpha = getBlendOp(blend.blend_operation_alpha);
    desc.LogicOpEnable = false;
    desc.LogicOp = D3D12_LOGIC_OP_NOOP;

    auto getBlend = [](RenderGraph::Blend::Enum bld)->D3D12_BLEND{
        switch (bld) {
            case RenderGraph::Blend::One:
                return D3D12_BLEND_ONE;
            case RenderGraph::Blend::Zero:
                return D3D12_BLEND_ZERO;
            case RenderGraph::Blend::BlendFactor:
                return D3D12_BLEND_BLEND_FACTOR;
            case RenderGraph::Blend::InvBlendFactor:
                return D3D12_BLEND_INV_BLEND_FACTOR;
            case RenderGraph::Blend::SrcColor:
                return D3D12_BLEND_SRC_COLOR;
            case RenderGraph::Blend::Src1Color:
                return D3D12_BLEND_SRC1_COLOR;
            case RenderGraph::Blend::SrcAlpha:
                return D3D12_BLEND_SRC_ALPHA;
            case RenderGraph::Blend::Src1Alpha:
                return D3D12_BLEND_SRC1_ALPHA;
            case RenderGraph::Blend::SrcAlphaSta:
                return D3D12_BLEND_SRC_ALPHA_SAT;
            case RenderGraph::Blend::InvSrcColor:
                return D3D12_BLEND_INV_SRC_COLOR;
            case RenderGraph::Blend::InvSrcAlpha:
                return D3D12_BLEND_INV_SRC_ALPHA;
            case RenderGraph::Blend::InvSrc1Color:
                return D3D12_BLEND_INV_SRC1_COLOR;
            case RenderGraph::Blend::InvSrc1Alpha:
                return D3D12_BLEND_INV_SRC1_ALPHA;
            case RenderGraph::Blend::DestColor:
                return D3D12_BLEND_DEST_COLOR;
            case RenderGraph::Blend::DestAlpha:
                return D3D12_BLEND_DEST_ALPHA;
            case RenderGraph::Blend::InvDestColor:
                return D3D12_BLEND_INV_DEST_COLOR;
            case RenderGraph::Blend::InvDestAlpha:
                return D3D12_BLEND_INV_DEST_ALPHA;
            default:
                my_assert(0);
                return D3D12_BLEND_ONE;
        }
    };
    desc.SrcBlend = getBlend(blend.src_blend);
    desc.SrcBlendAlpha = getBlend(blend.src_blend_alpha);
    desc.DestBlend = getBlend(blend.dst_blend);
    desc.DestBlendAlpha = getBlend(blend.dst_blend_alpha);

    return desc;
}

D3D12_DEPTH_STENCILOP_DESC My::D3d12RHI::getDepthStencilOpDesc(
    const RenderGraph::DepthStencilOperation& dsop) {
    D3D12_DEPTH_STENCILOP_DESC desc;

    auto getStencilOp = [](RenderGraph::StencilOperation::Enum op)->D3D12_STENCIL_OP{
        switch(op) {
            case RenderGraph::StencilOperation::Decr:
                return D3D12_STENCIL_OP_DECR;
            case RenderGraph::StencilOperation::DecrSat:
                return D3D12_STENCIL_OP_DECR_SAT;
            case RenderGraph::StencilOperation::Incr:
                return D3D12_STENCIL_OP_INCR;
            case RenderGraph::StencilOperation::IncrSat:
                return D3D12_STENCIL_OP_INCR_SAT;
            case RenderGraph::StencilOperation::Invert:
                return D3D12_STENCIL_OP_INVERT;
            case RenderGraph::StencilOperation::Keep:
                return D3D12_STENCIL_OP_KEEP;
            case RenderGraph::StencilOperation::Replace:
                return D3D12_STENCIL_OP_REPLACE;
            case RenderGraph::StencilOperation::Zero:
                return D3D12_STENCIL_OP_ZERO;
            default:
                my_assert(0);
                return D3D12_STENCIL_OP_ZERO;
        }
    };
    
    desc.StencilDepthFailOp = getStencilOp(dsop.depth_fail);
    desc.StencilFailOp = getStencilOp(dsop.fail);
    desc.StencilPassOp = getStencilOp(dsop.pass);
    desc.StencilFunc = getCompareFunc(dsop.func);

    return desc;
}

D3D12_COMPARISON_FUNC My::D3d12RHI::getCompareFunc(
    const RenderGraph::ComparisonFunction::Enum& cmp) {
    D3D12_COMPARISON_FUNC func;

    switch (cmp) {
        case RenderGraph::ComparisonFunction::Always:
            func = D3D12_COMPARISON_FUNC_ALWAYS;
            break;
        case RenderGraph::ComparisonFunction::Equal:
            func = D3D12_COMPARISON_FUNC_EQUAL;
            break;
        case RenderGraph::ComparisonFunction::Greater:
            func = D3D12_COMPARISON_FUNC_GREATER;
            break;
        case RenderGraph::ComparisonFunction::GreaterEqual:
            func = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
            break;
        case RenderGraph::ComparisonFunction::Less:
            func = D3D12_COMPARISON_FUNC_LESS;
            break;
        case RenderGraph::ComparisonFunction::LessEqual:
            func = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            break;
        case RenderGraph::ComparisonFunction::Never:
            func = D3D12_COMPARISON_FUNC_NEVER;
            break;
        case RenderGraph::ComparisonFunction::NotEqual:
            func = D3D12_COMPARISON_FUNC_NOT_EQUAL;
            break;
        default:
            my_assert(0);
            func = D3D12_COMPARISON_FUNC_NEVER;
    }

    return func;
}

D3D12_DEPTH_WRITE_MASK My::D3d12RHI::getDepthWriteMask(
    const RenderGraph::DepthWriteMask::Enum& mask) {
    D3D12_DEPTH_WRITE_MASK result;

    switch (mask) {
        case RenderGraph::DepthWriteMask::All:
            result = D3D12_DEPTH_WRITE_MASK_ALL;
            break;
        case RenderGraph::DepthWriteMask::Zero:
            result = D3D12_DEPTH_WRITE_MASK_ZERO;
            break;
        default:
            my_assert(0);
            result = D3D12_DEPTH_WRITE_MASK_ALL;
    }

    return result;
}

D3D12_PRIMITIVE_TOPOLOGY_TYPE My::D3d12RHI::getTopologyType(
    const RenderGraph::TopologyType::Enum& topology) {
    D3D12_PRIMITIVE_TOPOLOGY_TYPE result;

    switch (topology)
    {
    case RenderGraph::TopologyType::Line:
        result = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
        break;
    case RenderGraph::TopologyType::Patch:
        result = D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
        break;
    case RenderGraph::TopologyType::Point:
        result = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
        break;
    case RenderGraph::TopologyType::Triangle:
        result = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        break;
    case RenderGraph::TopologyType::Unknown:
        result = D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED;
        break;
    
    default:
        my_assert(0);
        result = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        break;
    }
    
    return result;
}

D3d12RHI::D3d12RHI() {}
D3d12RHI::~D3d12RHI() {}

void D3d12RHI::CreateDevice() {
    if (const auto* path = _wgetenv(L"GEFS_SCREENSHOT_PATH")) {
        m_screenshotPath = path;
        m_screenshotStart = std::chrono::steady_clock::now();
    }
    m_screenshotWaitFor.clear();
    if (const auto* path = _wgetenv(L"GEFS_SCREENSHOT_WAIT_FOR")) {
        m_screenshotWaitFor = path;
    }
#if defined(D3D12_RHI_DEBUG)
    // Enable the D3D12 debug layer.
    {
        if (SUCCEEDED(
                D3D12GetDebugInterface(IID_PPV_ARGS(&m_pDebugController)))) {
            m_pDebugController->EnableDebugLayer();
        }
    }
#endif

    RequireInitialization(CreateDXGIFactory1(IID_PPV_ARGS(&m_pFactory)),
                          "CreateDXGIFactory1");

    Microsoft::WRL::ComPtr<IDXGIAdapter1> hardwareAdapter;
    GetHardwareAdapter(m_pFactory, hardwareAdapter.GetAddressOf());

    if (FAILED(D3D12CreateDevice(hardwareAdapter.Get(), D3D_FEATURE_LEVEL_12_0,
                                 IID_PPV_ARGS(&m_pDev)))) {
        std::cerr << "Using WARP software rendering" << std::endl;
        Microsoft::WRL::ComPtr<IDXGIAdapter> warpAdapter;
        RequireInitialization(
            m_pFactory->EnumWarpAdapter(IID_PPV_ARGS(&warpAdapter)),
            "EnumWarpAdapter");
        RequireInitialization(
            D3D12CreateDevice(warpAdapter.Get(), D3D_FEATURE_LEVEL_12_0,
                              IID_PPV_ARGS(&m_pDev)),
            "D3D12CreateDevice");
    }

    static const D3D_FEATURE_LEVEL s_featureLevels[] = {D3D_FEATURE_LEVEL_12_1,
                                                        D3D_FEATURE_LEVEL_12_0};

    D3D12_FEATURE_DATA_FEATURE_LEVELS featLevels = {
        _countof(s_featureLevels), s_featureLevels, D3D_FEATURE_LEVEL_12_0};

    D3D_FEATURE_LEVEL featureLevel = D3D_FEATURE_LEVEL_12_0;
    RequireInitialization(m_pDev->CheckFeatureSupport(
        D3D12_FEATURE_FEATURE_LEVELS, &featLevels, sizeof(featLevels)),
        "CheckFeatureSupport");
    featureLevel = featLevels.MaxSupportedFeatureLevel;
    switch (featureLevel) {
        case D3D_FEATURE_LEVEL_12_0:
            std::cerr << "Device Feature Level: 12.0" << std::endl;
            break;
        case D3D_FEATURE_LEVEL_12_1:
            std::cerr << "Device Feature Level: 12.1" << std::endl;
            break;
    }
}

void D3d12RHI::EnableDebugLayer() {
#if defined(D3D12_RHI_DEBUG)
    if (m_pDebugController) {
        m_pDev->QueryInterface(IID_PPV_ARGS(&m_pDebugDev));

        ID3D12InfoQueue* d3dInfoQueue;
        if (SUCCEEDED(m_pDev->QueryInterface(IID_PPV_ARGS(&d3dInfoQueue)))) {
            ID3D12InfoQueue1* queue1 = nullptr;
            if (SUCCEEDED(d3dInfoQueue->QueryInterface(IID_PPV_ARGS(&queue1)))) {
                DWORD cookie;
                queue1->RegisterMessageCallback(
                    [](D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_SEVERITY severity,
                       D3D12_MESSAGE_ID, LPCSTR description, void*) {
                        if (severity <= D3D12_MESSAGE_SEVERITY_ERROR)
                            std::cerr << "D3D12 ERROR: " << description << std::endl;
                    }, D3D12_MESSAGE_CALLBACK_FLAG_NONE, nullptr, &cookie);
                queue1->Release();
            }
            d3dInfoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION,
                                             true);
            d3dInfoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR,
                                             true);
            d3dInfoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_WARNING,
                                             false);

            D3D12_MESSAGE_ID blockedIds[] = {
                D3D12_MESSAGE_ID_CLEARRENDERTARGETVIEW_MISMATCHINGCLEARVALUE,
                D3D12_MESSAGE_ID_CLEARDEPTHSTENCILVIEW_MISMATCHINGCLEARVALUE,
                D3D12_MESSAGE_ID_COPY_DESCRIPTORS_INVALID_RANGES};

            D3D12_INFO_QUEUE_FILTER filter = {};
            filter.DenyList.pIDList = blockedIds;
            filter.DenyList.NumIDs = 3;
            d3dInfoQueue->AddRetrievalFilterEntries(&filter);
            d3dInfoQueue->AddStorageFilterEntries(&filter);
            d3dInfoQueue->Release();
        }
    }
#endif
}

void D3d12RHI::CreateCommandQueues() {
    // Describe and create the command queue.
    D3D12_COMMAND_QUEUE_DESC queueDesc{};
    queueDesc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;

    RequireInitialization(m_pDev->CreateCommandQueue(
        &queueDesc, IID_PPV_ARGS(&m_pGraphicsCommandQueue)),
        "Create graphics command queue");

    m_pGraphicsCommandQueue->SetName(L"Graphics Command Queue");

    if (std::getenv("GEFS_TRACE_D3D12_GPU_TIMING")) {
        D3D12_QUERY_HEAP_DESC query{};
        query.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        query.Count = 2 * GfxConfiguration::kMaxInFlightFrameCount;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC buffer{};
        buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        buffer.Width = query.Count * sizeof(UINT64);
        buffer.Height = 1;
        buffer.DepthOrArraySize = 1;
        buffer.MipLevels = 1;
        buffer.SampleDesc.Count = 1;
        buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(m_pGraphicsCommandQueue->GetTimestampFrequency(&m_frameTimestampFrequency)) ||
            !m_frameTimestampFrequency ||
            FAILED(m_pDev->CreateQueryHeap(&query, IID_PPV_ARGS(&m_frameTimestamps))) ||
            FAILED(m_pDev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&m_frameTimestampResults)))) {
            std::cerr << "D3D12 GPU timestamp tracing unavailable\n";
            SafeRelease(&m_frameTimestamps);
        }
    }

    queueDesc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;

    RequireInitialization(m_pDev->CreateCommandQueue(
        &queueDesc, IID_PPV_ARGS(&m_pComputeCommandQueue)),
        "Create compute command queue");

    m_pComputeCommandQueue->SetName(L"Compute Command Queue");

    queueDesc.Type = D3D12_COMMAND_LIST_TYPE_COPY;

    RequireInitialization(m_pDev->CreateCommandQueue(
        &queueDesc, IID_PPV_ARGS(&m_pCopyCommandQueue)),
        "Create copy command queue");

    m_pCopyCommandQueue->SetName(L"Copy Command Queue");
}

void D3d12RHI::CreateSwapChain() {
    uint32_t width, height;
    m_fQueryFramebufferSize(width, height);

    m_ViewPort = {
        0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height),
        0.0f, 1.0f};

    m_ScissorRect = {0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};

    // create a struct to hold information about the swap chain
    DXGI_SWAP_CHAIN_DESC1 scd;

    // clear out the struct for use
    ZeroMemory(&scd, sizeof(DXGI_SWAP_CHAIN_DESC1));

    // fill the swap chain description struct
    scd.Width = width;
    scd.Height = height;
    scd.Format = m_eSurfaceFormat;
    scd.Stereo = FALSE;
    scd.SampleDesc.Count =
        1;  // multi-samples can not be used when in SwapEffect sets to
            // DXGI_SWAP_EFFECT_FLOP_DISCARD
    scd.SampleDesc.Quality =
        0;  // multi-samples can not be used when in SwapEffect sets to
            // DXGI_SWAP_EFFECT_FLOP_DISCARD
    scd.BufferUsage =
        DXGI_USAGE_RENDER_TARGET_OUTPUT;  // how swap chain is to be used
    scd.BufferCount =
        GfxConfiguration::kMaxInFlightFrameCount;  // back buffer count
    scd.Scaling = DXGI_SCALING_STRETCH;
    scd.SwapEffect =
        DXGI_SWAP_EFFECT_FLIP_DISCARD;  // DXGI_SWAP_EFFECT_FLIP_DISCARD only
                                        // supported after Win10 use
                                        // DXGI_SWAP_EFFECT_DISCARD on platforms
                                        // early than Win10
    scd.AlphaMode = DXGI_ALPHA_MODE_UNSPECIFIED;
    scd.Flags =
        DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;  // allow full-screen transition

    Microsoft::WRL::ComPtr<IDXGISwapChain1> swapChain;
    HWND hWnd = m_fGetWindowHandler();

    RequireInitialization(m_pFactory->CreateSwapChainForHwnd(
            m_pGraphicsCommandQueue,  // Swap chain needs the queue so
                                      // that it can force a flush on it
            hWnd, &scd, NULL, NULL, swapChain.GetAddressOf()),
            "CreateSwapChainForHwnd");
    RequireInitialization(swapChain->QueryInterface(IID_PPV_ARGS(&m_pSwapChain)),
                          "Query IDXGISwapChain3");
}

void D3d12RHI::CreateSyncObjects(const std::function<HANDLE()>& createEvent) {
    RequireInitialization(m_pDev->CreateFence(0, D3D12_FENCE_FLAG_NONE,
                                            IID_PPV_ARGS(&m_pGraphicsFence)),
                          "CreateFence");

    m_nGraphicsFenceValues.fill(1);

    for (auto* event : {&m_hGraphicsFenceEvent, &m_hComputeFenceEvent,
                        &m_hCopyFenceEvent}) {
        *event = createEvent();
        if (!*event || *event == INVALID_HANDLE_VALUE) {
            const DWORD error = GetLastError();
            throw std::system_error(
                error ? error : ERROR_NOT_ENOUGH_MEMORY,
                std::system_category(), "Create D3D12 fence event");
        }
    }
}

void D3d12RHI::CreateRenderTargets() {
    m_pRenderTargets.resize(GfxConfiguration::kMaxInFlightFrameCount);

    for (int32_t i = 0; i < GfxConfiguration::kMaxInFlightFrameCount; i++) {
        RequireInitialization(
            m_pSwapChain->GetBuffer(i, IID_PPV_ARGS(&m_pRenderTargets[i])),
            "Get swapchain buffer");

        m_pRenderTargets[i]->SetName(
            (std::wstring(L"Render Target ") + std::to_wstring(i)).c_str());
    }

    // A freshly (re)created swapchain starts at back buffer 0; sync the frame
    // index so the first frame after session reconstruction targets the
    // current back buffer (the RHI outlives the replaced graphics manager).
    m_nCurrentFrame = m_pSwapChain->GetCurrentBackBufferIndex();

    uint32_t width, height;
    m_fQueryFramebufferSize(width, height);

    auto config = m_fGetGfxConfigHandler();
    if (config.msaaSamples > 1) {
        D3D12_RESOURCE_DESC textureDesc{};
        textureDesc.MipLevels = 1;
        textureDesc.Format = m_eSurfaceFormat;
        textureDesc.Width = width;
        textureDesc.Height = height;
        textureDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        textureDesc.DepthOrArraySize = 1;
        textureDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        textureDesc.SampleDesc.Count = config.msaaSamples;
        textureDesc.SampleDesc.Quality =
            DXGI_STANDARD_MULTISAMPLE_QUALITY_PATTERN;

        // Create intermediate MSAA RT
        D3D12_CLEAR_VALUE optimizedClearValue = {m_eSurfaceFormat,
                                                 {0.2f, 0.3f, 0.4f, 1.0f}};

        D3D12_HEAP_PROPERTIES prop{};
        prop.Type = D3D12_HEAP_TYPE_DEFAULT;
        prop.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        prop.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        prop.CreationNodeMask = 1;
        prop.VisibleNodeMask = 1;

        ID3D12Resource* pMsaaRT;
        RequireInitialization(m_pDev->CreateCommittedResource(
            &prop, D3D12_HEAP_FLAG_NONE, &textureDesc,
            D3D12_RESOURCE_STATE_RENDER_TARGET, &optimizedClearValue,
            IID_PPV_ARGS(&pMsaaRT)), "Create MSAA render target");

        pMsaaRT->SetName(L"MSAA Render Target");

        m_pRenderTargets.push_back(pMsaaRT);
    }
}

void D3d12RHI::CreateDepthStencils() {
    uint32_t width, height;
    m_fQueryFramebufferSize(width, height);

    auto config = m_fGetGfxConfigHandler();

    D3D12_CLEAR_VALUE depthOptimizedClearValue{};
    depthOptimizedClearValue.Format = ::DXGI_FORMAT_D32_FLOAT;
    depthOptimizedClearValue.DepthStencil.Depth = 1.0f;
    depthOptimizedClearValue.DepthStencil.Stencil = 0;

    D3D12_HEAP_PROPERTIES prop{};
    prop.Type = D3D12_HEAP_TYPE_DEFAULT;
    prop.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    prop.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    prop.CreationNodeMask = 1;
    prop.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC resourceDesc{};
    resourceDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    resourceDesc.Alignment = 0;
    resourceDesc.Width = width;
    resourceDesc.Height = height;
    resourceDesc.DepthOrArraySize = 1;
    resourceDesc.MipLevels = 1;
    resourceDesc.Format = ::DXGI_FORMAT_D32_FLOAT;
    resourceDesc.SampleDesc.Count = config.msaaSamples;
    if (config.msaaSamples > 1) {
        resourceDesc.SampleDesc.Quality =
            DXGI_STANDARD_MULTISAMPLE_QUALITY_PATTERN;
    } else {
        resourceDesc.SampleDesc.Quality = 0;
    }
    resourceDesc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    resourceDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

    RequireInitialization(m_pDev->CreateCommittedResource(
        &prop, D3D12_HEAP_FLAG_NONE, &resourceDesc,
        D3D12_RESOURCE_STATE_DEPTH_WRITE, &depthOptimizedClearValue,
        IID_PPV_ARGS(&m_pDepthStencilBuffer)), "Create depth stencil");

    m_pDepthStencilBuffer->SetName(L"DepthStencilBuffer");
}

void D3d12RHI::CreateFramebuffers() {
    auto config = m_fGetGfxConfigHandler();
    // Describe and create a render target view (RTV) descriptor heap.
    D3D12_DESCRIPTOR_HEAP_DESC rtvHeapDesc{};
    rtvHeapDesc.NumDescriptors =
        (config.msaaSamples > 1) ? 2 : 1;  // 1 for present + 1 for MSAA
    rtvHeapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    rtvHeapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;

    // Describe and create RTV descriptor heap, then fill with RTV descriptors.
    m_pRtvHeaps.resize(GfxConfiguration::kMaxInFlightFrameCount);
    m_nRtvDescriptorSize = m_pDev->GetDescriptorHandleIncrementSize(
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    for (int i = 0; i < GfxConfiguration::kMaxInFlightFrameCount; i++) {
        RequireInitialization(m_pDev->CreateDescriptorHeap(
            &rtvHeapDesc, IID_PPV_ARGS(&m_pRtvHeaps[i])),
            "Create RTV heap");

        m_pRtvHeaps[i]->SetName(
            (std::wstring(L"RTV Descriptor Heap") + std::to_wstring(i))
                .c_str());

        D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle =
            m_pRtvHeaps[i]->GetCPUDescriptorHandleForHeapStart();

        m_pDev->CreateRenderTargetView(m_pRenderTargets[i], nullptr, rtvHandle);

        if (m_fGetGfxConfigHandler().msaaSamples > 1) {
            rtvHandle.ptr += m_nRtvDescriptorSize;

            m_pDev->CreateRenderTargetView(m_pRenderTargets.back(), nullptr,
                                           rtvHandle);
        }
    }

    // Describe and create a depth stencil view (DSV) descriptor heap.
    D3D12_DESCRIPTOR_HEAP_DESC dsvHeapDesc{};
    dsvHeapDesc.NumDescriptors = 1;  // 1 for scene
    dsvHeapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    dsvHeapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;

    RequireInitialization(
        m_pDev->CreateDescriptorHeap(&dsvHeapDesc, IID_PPV_ARGS(&m_pDsvHeap)),
        "Create DSV heap");
    m_pDsvHeap->SetName(L"DSV Descriptor Heap");

    D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle =
        m_pDsvHeap->GetCPUDescriptorHandleForHeapStart();

    m_pDev->CreateDepthStencilView(m_pDepthStencilBuffer, nullptr, dsvHandle);
}

void D3d12RHI::CreateCommandPools() {
    // Graphics
    m_pGraphicsCommandAllocators.resize(
        GfxConfiguration::kMaxInFlightFrameCount);

    for (uint32_t i = 0; i < GfxConfiguration::kMaxInFlightFrameCount; i++) {
        RequireInitialization(m_pDev->CreateCommandAllocator(
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            IID_PPV_ARGS(&m_pGraphicsCommandAllocators[i])),
            "Create graphics allocator");
        m_pGraphicsCommandAllocators[i]->SetName(
            (std::wstring(L"Graphics Command Allocator") + std::to_wstring(i))
                .c_str());
    }

    // Compute
    RequireInitialization(m_pDev->CreateCommandAllocator(
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        IID_PPV_ARGS(&m_pComputeCommandAllocator)), "Create compute allocator");

    m_pComputeCommandAllocator->SetName(L"Compute Command Allocator");

    // Copy
    RequireInitialization(m_pDev->CreateCommandAllocator(
        D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&m_pCopyCommandAllocator)),
        "Create copy allocator");

    m_pCopyCommandAllocator->SetName(L"Copy Command Allocator");
}

void D3d12RHI::CreateCommandLists() {
    // Graphics
    m_pGraphicsCommandLists.resize(1);

    RequireInitialization(m_pDev->CreateCommandList1(
        0, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_FLAG_NONE,
        IID_PPV_ARGS(&m_pGraphicsCommandLists[0])), "Create graphics list");

    m_pGraphicsCommandLists[0]->SetName(
        (std::wstring(L"Graphics Command List ") + std::to_wstring(0)).c_str());

    // Compute
    RequireInitialization(m_pDev->CreateCommandList1(
        0, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_FLAG_NONE,
        IID_PPV_ARGS(&m_pComputeCommandList)), "Create compute list");

    m_pComputeCommandList->SetName(L"Compute Command List");

    // Copy
    RequireInitialization(m_pDev->CreateCommandList1(
        0, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_FLAG_NONE,
        IID_PPV_ARGS(&m_pCopyCommandList)), "Create copy list");

    m_pCopyCommandList->SetName(L"Copy Command List");
}

void D3d12RHI::beginSingleTimeCommands() {
    my_assert(SUCCEEDED(m_pCopyCommandAllocator->Reset()));
    my_assert(SUCCEEDED(m_pCopyCommandList->Reset(m_pCopyCommandAllocator, nullptr)));
}

void D3d12RHI::endSingleTimeCommands(double* waitMs) {
    my_assert(SUCCEEDED(m_pCopyCommandList->Close()));
    ID3D12CommandList* ppCommandLists[] = {m_pCopyCommandList};
    m_pCopyCommandQueue->ExecuteCommandLists(_countof(ppCommandLists),
                                             ppCommandLists);

    ID3D12Fence* pCopyQueueFence;
    my_assert(SUCCEEDED(m_pDev->CreateFence(0, D3D12_FENCE_FLAG_NONE,
                                            IID_PPV_ARGS(&pCopyQueueFence))));

    my_assert(SUCCEEDED(m_pCopyCommandQueue->Signal(pCopyQueueFence, 1)));

    my_assert(
        SUCCEEDED(pCopyQueueFence->SetEventOnCompletion(1, m_hCopyFenceEvent)));

    const auto started = waitMs ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    WaitForSingleObject(m_hCopyFenceEvent, INFINITE);
    if (waitMs) *waitMs += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();

    SafeRelease(&pCopyQueueFence);
}

ID3D12Resource* D3d12RHI::CreateTextureImage(Image& img, bool useMipChain) {
    // Describe and create a Texture2D.
    D3D12_HEAP_PROPERTIES prop{};
    prop.Type = D3D12_HEAP_TYPE_DEFAULT;
    prop.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    prop.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    prop.CreationNodeMask = 1;
    prop.VisibleNodeMask = 1;

    DXGI_FORMAT format = getDxgiFormat(img);

    D3D12_RESOURCE_DESC textureDesc{};
    textureDesc.MipLevels = useMipChain && !img.compressed && img.pixel_format == PIXEL_FORMAT::RGBA8
        ? static_cast<uint16_t>((std::max)(img.mipmaps.size(), size_t{1})) : 1;
    textureDesc.Format = format;
    textureDesc.Width = img.Width;
    textureDesc.Height = img.Height;
    textureDesc.Flags = D3D12_RESOURCE_FLAG_NONE;
    textureDesc.DepthOrArraySize = 1;
    textureDesc.SampleDesc.Count = 1;
    textureDesc.SampleDesc.Quality = 0;
    textureDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;

    ID3D12Resource* pTextureBuffer;
    ID3D12Resource* pTextureUploadHeap;

    my_assert(SUCCEEDED(m_pDev->CreateCommittedResource(
        &prop, D3D12_HEAP_FLAG_NONE, &textureDesc,
        D3D12_RESOURCE_STATE_COMMON, nullptr,
        IID_PPV_ARGS(&pTextureBuffer))));

    const UINT subresourceCount =
        textureDesc.DepthOrArraySize * textureDesc.MipLevels;
    const UINT64 uploadBufferSize =
        GetRequiredIntermediateSize(pTextureBuffer, 0, subresourceCount);

    prop.Type = D3D12_HEAP_TYPE_UPLOAD;

    D3D12_RESOURCE_DESC resourceDesc{};
    resourceDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    resourceDesc.Alignment = 0;
    resourceDesc.Width = uploadBufferSize;
    resourceDesc.Height = 1;
    resourceDesc.DepthOrArraySize = 1;
    resourceDesc.MipLevels = 1;
    resourceDesc.Format = ::DXGI_FORMAT_UNKNOWN;
    resourceDesc.SampleDesc.Count = 1;
    resourceDesc.SampleDesc.Quality = 0;
    resourceDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    resourceDesc.Flags = D3D12_RESOURCE_FLAG_NONE;

    my_assert(SUCCEEDED(m_pDev->CreateCommittedResource(
        &prop, D3D12_HEAP_FLAG_NONE, &resourceDesc,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
        IID_PPV_ARGS(&pTextureUploadHeap))));

    // Copy data to the intermediate upload heap and then schedule a copy
    // from the upload heap to the Texture2D.
    std::vector<uint8_t> converted;
    std::vector<D3D12_SUBRESOURCE_DATA> textureData;
    if (subresourceCount == 1) {
        textureData.push_back(PrepareTextureData(img, converted));
    } else {
        textureData.reserve(subresourceCount);
        for (const auto& mip : img.mipmaps) {
            my_assert(mip.offset <= img.data_size && mip.data_size <= img.data_size - mip.offset);
            textureData.push_back({img.data + mip.offset, static_cast<LONG_PTR>(mip.pitch),
                                   static_cast<LONG_PTR>(mip.data_size)});
        }
    }

    beginSingleTimeCommands();
    UpdateSubresources(m_pCopyCommandList, pTextureBuffer, pTextureUploadHeap,
                       0, 0, subresourceCount, textureData.data());
    endSingleTimeCommands();

    SafeRelease(&pTextureUploadHeap);

    return pTextureBuffer;
}

ID3D12Resource* D3d12RHI::CreateDepthTextureArray(uint32_t width, uint32_t height,
                                                 uint16_t layers) {
    my_assert(width && height && layers);
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = width;
    desc.Height = height;
    desc.DepthOrArraySize = layers;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_R32_TYPELESS;
    desc.SampleDesc.Count = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_CLEAR_VALUE clear{};
    clear.Format = DXGI_FORMAT_D32_FLOAT;
    clear.DepthStencil.Depth = 1.0f;
    ID3D12Resource* resource = nullptr;
    my_assert(SUCCEEDED(m_pDev->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
        &clear, IID_PPV_ARGS(&resource))));
    return resource;
}

ID3D12Resource* D3d12RHI::GenerateTextureMipmaps(ID3D12Resource* source,
                                                  ID3D12PipelineState* pipeline,
                                                  ID3D12RootSignature* root) {
    my_assert(source && pipeline && root);
    auto desc = source->GetDesc();
    my_assert(desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
              desc.DepthOrArraySize == 1 && desc.MipLevels == 1);
    const auto sourceFormat = desc.Format;
    uint16_t levels = 1;
    for (UINT64 size = (std::max)(desc.Width, static_cast<UINT64>(desc.Height));
         size > 1; size >>= 1) {
        ++levels;
    }
    desc.MipLevels = levels;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    D3D12_HEAP_PROPERTIES properties{};
    properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    properties.CreationNodeMask = properties.VisibleNodeMask = 1;
    ID3D12Resource* output = nullptr;
    my_assert(SUCCEEDED(m_pDev->CreateCommittedResource(
        &properties, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
        nullptr, IID_PPV_ARGS(&output))));
    auto* heap = CreateDescriptorHeap(levels * 2, L"Material Mipmap Descriptors");
    const auto increment = m_pDev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    BeginCompute();
    SetComputePipelineState(pipeline, root);
    ID3D12DescriptorHeap* heaps[] = {heap};
    m_pComputeCommandList->SetDescriptorHeaps(1, heaps);
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = source;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    m_pComputeCommandList->ResourceBarrier(1, &barrier);

    for (uint32_t mip = 0; mip < levels; ++mip) {
        auto cpu = GetCpuDescriptorHandle(heap, mip * 2);
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = mip == 0 ? sourceFormat : desc.Format;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Texture2D.MostDetailedMip = mip == 0 ? 0 : mip - 1;
        srv.Texture2D.MipLevels = 1;
        m_pDev->CreateShaderResourceView(mip == 0 ? source : output, &srv, cpu);
        cpu.ptr += increment;
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = desc.Format;
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        uav.Texture2D.MipSlice = mip;
        m_pDev->CreateUnorderedAccessView(output, nullptr, &uav, cpu);

        barrier.Transition.pResource = output;
        barrier.Transition.Subresource = mip;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        m_pComputeCommandList->ResourceBarrier(1, &barrier);
        m_pComputeCommandList->SetComputeRootDescriptorTable(
            0, GetGpuDescriptorHandle(heap, mip * 2));
        const auto width = static_cast<uint32_t>((std::max)(UINT64(1), desc.Width >> mip));
        const auto height = (std::max)(1u, desc.Height >> mip);
        Dispatch((width + 7) / 8, (height + 7) / 8, 1);
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        m_pComputeCommandList->ResourceBarrier(1, &barrier);
    }
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    m_pComputeCommandList->ResourceBarrier(1, &barrier);
    barrier.Transition.pResource = source;
    m_pComputeCommandList->ResourceBarrier(1, &barrier);
    submitComputeCommands();
    SafeRelease(&heap);
    return output;
}

ID3D12Resource* D3d12RHI::CreateTextureCubeArray(DXGI_FORMAT format, uint32_t width,
                                                  uint32_t height, uint16_t cubes,
                                                  uint16_t mipLevels) {
    my_assert(width && height && cubes && cubes <= UINT16_MAX / 6 && mipLevels);
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = width;
    desc.Height = height;
    desc.DepthOrArraySize = cubes * 6;
    desc.MipLevels = mipLevels;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    ID3D12Resource* resource = nullptr;
    my_assert(SUCCEEDED(m_pDev->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
        nullptr, IID_PPV_ARGS(&resource))));
    return resource;
}

void D3d12RHI::UploadTextureSubresource(ID3D12Resource* texture, const Image& image,
                                        uint32_t imageMip, uint32_t subresource) {
    my_assert(texture && image.data && imageMip < image.mipmaps.size());
    const auto& mip = image.mipmaps[imageMip];
    my_assert(mip.offset + mip.data_size <= image.data_size);
    const UINT64 uploadSize = GetRequiredIntermediateSize(texture, subresource, 1);
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_UPLOAD;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = uploadSize;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* upload = nullptr;
    my_assert(SUCCEEDED(m_pDev->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ,
        nullptr, IID_PPV_ARGS(&upload))));
    D3D12_SUBRESOURCE_DATA data{};
    data.pData = image.data + mip.offset;
    data.RowPitch = mip.pitch;
    data.SlicePitch = mip.data_size;
    beginSingleTimeCommands();
    my_assert(UpdateSubresources(m_pCopyCommandList, texture, upload, 0,
                                 subresource, 1, &data) != 0);
    endSingleTimeCommands();
    SafeRelease(&upload);
}

void My::D3d12RHI::UpdateTexture(ID3D12Resource* texture, Image& img) {
    ID3D12Resource* pTextureUploadHeap;

    D3D12_HEAP_PROPERTIES prop;
    D3D12_HEAP_FLAGS flags;
    texture->GetHeapProperties(&prop, &flags);

    D3D12_RESOURCE_DESC textureDesc = texture->GetDesc();
    const UINT subresourceCount =
        textureDesc.DepthOrArraySize * textureDesc.MipLevels;
    const UINT64 uploadBufferSize =
        GetRequiredIntermediateSize(texture, 0, subresourceCount);

    prop.Type = D3D12_HEAP_TYPE_UPLOAD;

    D3D12_RESOURCE_DESC resourceDesc{};
    resourceDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    resourceDesc.Alignment = 0;
    resourceDesc.Width = uploadBufferSize;
    resourceDesc.Height = 1;
    resourceDesc.DepthOrArraySize = 1;
    resourceDesc.MipLevels = 1;
    resourceDesc.Format = ::DXGI_FORMAT_UNKNOWN;
    resourceDesc.SampleDesc.Count = 1;
    resourceDesc.SampleDesc.Quality = 0;
    resourceDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    resourceDesc.Flags = D3D12_RESOURCE_FLAG_NONE;
    my_assert(SUCCEEDED(m_pDev->CreateCommittedResource(
        &prop, D3D12_HEAP_FLAG_NONE, &resourceDesc,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
        IID_PPV_ARGS(&pTextureUploadHeap))));

    // Copy data to the intermediate upload heap and then schedule a copy
    // from the upload heap to the Texture2D.
    std::vector<uint8_t> converted;
    auto textureData = PrepareTextureData(img, converted);

    beginSingleTimeCommands();
    UpdateSubresources(m_pCopyCommandList, texture, pTextureUploadHeap,
                       0, 0, subresourceCount, &textureData);
    endSingleTimeCommands();

    SafeRelease(&pTextureUploadHeap);
}

ID3D12DescriptorHeap* D3d12RHI::CreateTextureSampler(uint32_t num_samplers) {
    ID3D12DescriptorHeap* pHeap;
    // Describe and create a sampler descriptor heap.
    D3D12_DESCRIPTOR_HEAP_DESC samplerHeapDesc{};
    samplerHeapDesc.NumDescriptors =
        num_samplers;  // this is the max D3d12 HW support currently
    samplerHeapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    samplerHeapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;

    my_assert(SUCCEEDED(m_pDev->CreateDescriptorHeap(
        &samplerHeapDesc, IID_PPV_ARGS(&pHeap))));
    pHeap->SetName(L"Sampler Descriptor Heap");

    // Describe and create a sampler.
    D3D12_SAMPLER_DESC samplerDesc{};
    samplerDesc.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    samplerDesc.AddressU = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    samplerDesc.AddressV = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    samplerDesc.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    samplerDesc.MinLOD = 0;
    samplerDesc.MaxLOD = D3D12_FLOAT32_MAX;
    samplerDesc.MipLODBias = 0.0f;
    samplerDesc.MaxAnisotropy = 1;
    samplerDesc.ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;

    // create samplers
    m_nSamplerDescriptorSize = m_pDev->GetDescriptorHandleIncrementSize(
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

    D3D12_CPU_DESCRIPTOR_HANDLE samplerHandle =
        pHeap->GetCPUDescriptorHandleForHeapStart();
    for (int32_t i = 0; i < num_samplers; i++) {
        samplerDesc.Filter = i == 1 ? D3D12_FILTER_ANISOTROPIC : D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samplerDesc.MaxAnisotropy = i == 1 ? 8 : 1;
        samplerDesc.AddressU = samplerDesc.AddressV = samplerDesc.AddressW =
            i == 2 ? D3D12_TEXTURE_ADDRESS_MODE_CLAMP : D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        samplerDesc.ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        if (i == 3) {
            samplerDesc.Filter = D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
            samplerDesc.ComparisonFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            samplerDesc.AddressU = samplerDesc.AddressV = samplerDesc.AddressW =
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        }
        m_pDev->CreateSampler(&samplerDesc, samplerHandle);
        samplerHandle.ptr += m_nSamplerDescriptorSize;
    }

    return pHeap;
}

ID3D12RootSignature* D3d12RHI::CreateRootSignature(
    const D3D12_SHADER_BYTECODE& shader) {
    // create the root signature
    ID3D12RootSignature* pRootSignature;
    my_assert(SUCCEEDED(m_pDev->CreateRootSignature(
        0, shader.pShaderBytecode, shader.BytecodeLength,
        IID_PPV_ARGS(&pRootSignature))));

    return pRootSignature;
}

ID3D12PipelineState* D3d12RHI::CreateGraphicsPipeline(
    D3D12_GRAPHICS_PIPELINE_STATE_DESC& psod) {
    ID3D12PipelineState* pPipelineState;

    my_assert(SUCCEEDED(m_pDev->CreateGraphicsPipelineState(
        &psod, IID_PPV_ARGS(&pPipelineState))));

    return pPipelineState;
}

ID3D12PipelineState* D3d12RHI::CreateComputePipeline(
    D3D12_COMPUTE_PIPELINE_STATE_DESC& psod) {
    ID3D12PipelineState* pPipelineState;

    my_assert(SUCCEEDED(m_pDev->CreateComputePipelineState(
        &psod, IID_PPV_ARGS(&pPipelineState))));

    return pPipelineState;
}

ID3D12DescriptorHeap* D3d12RHI::CreateDescriptorHeap(size_t num_descriptors,
                                    std::wstring_view heap_group_name) {
    ID3D12DescriptorHeap* pHeap;
    // Describe and create a CBV SRV UAV descriptor heap.
    D3D12_DESCRIPTOR_HEAP_DESC cbvSrvUavHeapDesc{};
    cbvSrvUavHeapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    cbvSrvUavHeapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    cbvSrvUavHeapDesc.NumDescriptors = num_descriptors;
    m_nCbvSrvUavDescriptorSize = m_pDev->GetDescriptorHandleIncrementSize(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    my_assert(SUCCEEDED(m_pDev->CreateDescriptorHeap(
        &cbvSrvUavHeapDesc, IID_PPV_ARGS(&pHeap))));
    pHeap->SetName(heap_group_name.data());

    return pHeap;
}

void My::D3d12RHI::CreateDescriptorSet(ID3D12DescriptorHeap* pHeap,
                                       size_t offset,
                                       ID3D12Resource** ppShaderResources,
                                       size_t shaderResourceCount) {
    D3D12_CPU_DESCRIPTOR_HANDLE cbvSrvUavHandle = pHeap->GetCPUDescriptorHandleForHeapStart();
    cbvSrvUavHandle.ptr += offset * m_nCbvSrvUavDescriptorSize;
    // SRVs
    for (size_t i = 0; i < shaderResourceCount; i++) {
        m_pDev->CreateShaderResourceView(ppShaderResources[i], NULL, cbvSrvUavHandle);
        cbvSrvUavHandle.ptr += m_nCbvSrvUavDescriptorSize;
    }
}

void D3d12RHI::CreateDescriptorSet(ID3D12DescriptorHeap* pHeap,
                                    size_t offset,
                                    ConstantBuffer** pConstantBuffers,
                                    size_t constantBufferCount) {
    D3D12_CPU_DESCRIPTOR_HANDLE cbvHandle = pHeap->GetCPUDescriptorHandleForHeapStart();
    cbvHandle.ptr += offset * m_nCbvSrvUavDescriptorSize;
    // CBVs
    for (size_t i = 0; i < constantBufferCount; i++) {
        D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc;
        cbvDesc.BufferLocation = pConstantBuffers[i][m_nCurrentFrame].buffer->GetGPUVirtualAddress();
        cbvDesc.SizeInBytes = ALIGN(pConstantBuffers[i][m_nCurrentFrame].size, 256);

        m_pDev->CreateConstantBufferView(&cbvDesc, cbvHandle);

        cbvHandle.ptr += m_nCbvSrvUavDescriptorSize;
    }
}

D3D12_CPU_DESCRIPTOR_HANDLE My::D3d12RHI::GetCpuDescriptorHandle(ID3D12DescriptorHeap* pHeap,
    size_t offset) {
    D3D12_CPU_DESCRIPTOR_HANDLE cbvSrvUavHandle = pHeap->GetCPUDescriptorHandleForHeapStart();
    cbvSrvUavHandle.ptr += offset * m_nCbvSrvUavDescriptorSize;

    return cbvSrvUavHandle;
}

D3D12_GPU_DESCRIPTOR_HANDLE My::D3d12RHI::GetGpuDescriptorHandle(ID3D12DescriptorHeap* pHeap, size_t offset) {
    D3D12_GPU_DESCRIPTOR_HANDLE cbvSrvUavHandle = pHeap->GetGPUDescriptorHandleForHeapStart();
    cbvSrvUavHandle.ptr += offset * m_nCbvSrvUavDescriptorSize;

    return cbvSrvUavHandle;
}

void D3d12RHI::waitOnFrame() {
    if (m_pGraphicsCommandQueue && m_pGraphicsFence &&
        m_hGraphicsFenceEvent &&
        m_hGraphicsFenceEvent != INVALID_HANDLE_VALUE) {
        auto fence_value = *std::max_element(m_nGraphicsFenceValues.begin(),
                                              m_nGraphicsFenceValues.end()) + 1;

        my_assert(SUCCEEDED(
            m_pGraphicsCommandQueue->Signal(m_pGraphicsFence, fence_value)));

        my_assert(SUCCEEDED(m_pGraphicsFence->SetEventOnCompletion(
            fence_value, m_hGraphicsFenceEvent)));

        std::ignore =
            WaitForSingleObjectEx(m_hGraphicsFenceEvent, INFINITE, FALSE);

        m_nGraphicsFenceValues.fill(fence_value + 1);
    }
}

void D3d12RHI::moveToNextFrame() {
    auto current_fence_value = m_nGraphicsFenceValues[m_nCurrentFrame];

    my_assert(SUCCEEDED(m_pGraphicsCommandQueue->Signal(m_pGraphicsFence,
                                                        current_fence_value)));

    m_nCurrentFrame = m_pSwapChain->GetCurrentBackBufferIndex();

    if (m_pGraphicsFence->GetCompletedValue() <
        m_nGraphicsFenceValues[m_nCurrentFrame]) {
        my_assert(SUCCEEDED(m_pGraphicsFence->SetEventOnCompletion(
            m_nGraphicsFenceValues[m_nCurrentFrame], m_hGraphicsFenceEvent)));

        std::ignore =
            WaitForSingleObjectEx(m_hGraphicsFenceEvent, INFINITE, FALSE);
    }

    m_nGraphicsFenceValues[m_nCurrentFrame] = current_fence_value + 1;
}

void D3d12RHI::CleanupSwapChain() {
    waitOnFrame();

    for (auto& heap : m_pRtvHeaps) {
        SafeRelease(&heap);
    }

    for (auto& rt : m_pRenderTargets) {
        SafeRelease(&rt);
    }

    SafeRelease(&m_pDsvHeap);

    SafeRelease(&m_pDepthStencilBuffer);

    SafeRelease(&m_pSwapChain);
}

void D3d12RHI::RecreateSwapChain() {
    if (m_pSwapChain) {
        CleanupSwapChain();
        CreateSwapChain();
        CreateRenderTargets();
        CreateDepthStencils();
        CreateFramebuffers();

        m_nCurrentFrame = m_pSwapChain->GetCurrentBackBufferIndex();
    }
}

void D3d12RHI::ResetAllBuffers() {
    for (auto& buf : m_pRawBuffers) {
        SafeRelease(&buf);
    }
    m_pRawBuffers.clear();
}

void D3d12RHI::WaitForIdle() {
    waitOnFrame();
}

void D3d12RHI::DestroyAll() {
    CleanupSwapChain();

    if (m_fDestroyResourceHandler) {
        auto destroyResources = std::move(m_fDestroyResourceHandler);
        m_fDestroyResourceHandler = {};
        destroyResources();
    }

    ResetAllBuffers();

    SafeRelease(&m_frameTimestampResults);
    SafeRelease(&m_frameTimestamps);
    m_frameTimestampReady.fill(false);
    SafeRelease(&m_pGraphicsFence);

    for (auto& commandList : m_pGraphicsCommandLists) {
        SafeRelease(&commandList);
    }
    SafeRelease(&m_pComputeCommandList);
    SafeRelease(&m_pCopyCommandList);

    SafeRelease(&m_pCopyCommandAllocator);
    SafeRelease(&m_pComputeCommandAllocator);

    for (auto& commandAllocator : m_pGraphicsCommandAllocators) {
        SafeRelease(&commandAllocator);
    }

    for (auto* event : {&m_hComputeFenceEvent, &m_hCopyFenceEvent,
                        &m_hGraphicsFenceEvent}) {
        if (*event && *event != INVALID_HANDLE_VALUE) {
            if (!CloseHandle(*event)) {
                std::cerr << "D3D12 fence event cleanup failed: "
                          << GetLastError() << '\n';
            }
        }
        *event = INVALID_HANDLE_VALUE;
    }

    SafeRelease(&m_pGraphicsCommandQueue);
    SafeRelease(&m_pComputeCommandQueue);
    SafeRelease(&m_pCopyCommandQueue);

    SafeRelease(&m_pDev);
    SafeRelease(&m_pFactory);

#if defined(D3D12_RHI_DEBUG)
    SafeRelease(&m_pDebugController);

    if (m_pDebugDev) {
        m_pDebugDev->ReportLiveDeviceObjects(D3D12_RLDO_DETAIL);
    }

    SafeRelease(&m_pDebugDev);
#endif
}

void D3d12RHI::BeginPass(const Vector3f& clearColor, bool clear) {
    auto& m_pCmdList = m_pGraphicsCommandLists[0];

    m_pCmdList->RSSetViewports(1, &m_ViewPort);
    m_pCmdList->RSSetScissorRects(1, &m_ScissorRect);

    // bind the frame buffer
    D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle;
    D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle;

    rtvHandle.ptr =
        m_pRtvHeaps[m_nCurrentFrame]->GetCPUDescriptorHandleForHeapStart().ptr;

    if (m_fGetGfxConfigHandler().msaaSamples > 1) {
        // point to MASS buffer
        rtvHandle.ptr += m_nRtvDescriptorSize;
    }

    // set frame buffers
    dsvHandle = m_pDsvHeap->GetCPUDescriptorHandleForHeapStart();
    m_pCmdList->OMSetRenderTargets(1, &rtvHandle, FALSE, &dsvHandle);

    if (clear) {
        const float color[] = {clearColor[0], clearColor[1], clearColor[2], 1.0f};
        m_pCmdList->ClearRenderTargetView(rtvHandle, color, 0, nullptr);
        m_pCmdList->ClearDepthStencilView(dsvHandle, D3D12_CLEAR_FLAG_DEPTH, 1.0f,
                                          0, 0, nullptr);
    }

}

void D3d12RHI::SetPipelineState(ID3D12PipelineState* pPipelineState) {
    auto& m_pCmdList = m_pGraphicsCommandLists[0];

    m_pCmdList->SetPipelineState(pPipelineState);
}

void D3d12RHI::SetRootSignature(ID3D12RootSignature* pRootSignature) {
    auto& m_pCmdList = m_pGraphicsCommandLists[0];
    m_pCmdList->SetGraphicsRootSignature(pRootSignature);
}

void D3d12RHI::Draw(const D3D12_VERTEX_BUFFER_VIEW& vertexBufferView,
                    const D3D12_INDEX_BUFFER_VIEW& indexBufferView,
                    ID3D12DescriptorHeap* pCbvSrvUavHeap,
                    ID3D12DescriptorHeap* pSamplerHeap,
                    D3D_PRIMITIVE_TOPOLOGY primitive_topology,
                    uint32_t index_count_per_instance) {
    auto config = m_fGetGfxConfigHandler();

    auto& m_pCmdList = m_pGraphicsCommandLists[0];

    // set which vertex buffer to use
    m_pCmdList->IASetVertexBuffers(0, 1, &vertexBufferView);

    // set which index to use
    m_pCmdList->IASetIndexBuffer(&indexBufferView);

    // set primitive topology
    m_pCmdList->IASetPrimitiveTopology(primitive_topology);

    // set descriptor heaps
    std::array<ID3D12DescriptorHeap*, 2> ppHeaps = { pCbvSrvUavHeap, pSamplerHeap };

    m_pCmdList->SetDescriptorHeaps(ppHeaps.size(),
                                   ppHeaps.data());

    // Bind Descriptor Set
    auto descriptorHandler = pCbvSrvUavHeap
                                 ->GetGPUDescriptorHandleForHeapStart();
    m_pCmdList->SetGraphicsRootDescriptorTable(0, descriptorHandler);

    // Sampler
    descriptorHandler = pSamplerHeap->GetGPUDescriptorHandleForHeapStart();
    m_pCmdList->SetGraphicsRootDescriptorTable(1, descriptorHandler);

    // draw the vertex buffer to the back buffer
    m_pCmdList->DrawIndexedInstanced(index_count_per_instance, 1, 0, 0, 0);
}

void D3d12RHI::EndPass() { auto& m_pCmdList = m_pGraphicsCommandLists[0]; }

void D3d12RHI::Present() {
    auto& m_pCmdList = m_pGraphicsCommandLists[0];
    FrameTiming timing{};
    timing.serial = ++m_frameSerial;

    if (m_frameTimestamps) {
        const UINT first = 2 * m_nCurrentFrame;
        m_pCmdList->EndQuery(m_frameTimestamps, D3D12_QUERY_TYPE_TIMESTAMP, first + 1);
        m_pCmdList->ResolveQueryData(m_frameTimestamps, D3D12_QUERY_TYPE_TIMESTAMP, first, 2,
                                     m_frameTimestampResults, first * sizeof(UINT64));
        m_frameTimestampReady[m_nCurrentFrame] = true;
    }

    Microsoft::WRL::ComPtr<ID3D12Resource> readback;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    bool captureReady = std::chrono::steady_clock::now() - m_screenshotStart >=
                        std::chrono::seconds(45);
    if (!m_screenshotPath.empty() && !m_screenshotWaitFor.empty()) {
        std::error_code error;
        captureReady = std::filesystem::exists(m_screenshotWaitFor, error);
        if (error) {
            std::cerr << "[D3d12RHI] Screenshot gate FAILED: " << error.message() << std::endl;
            m_screenshotPath.clear();
            PostMessage(m_fGetWindowHandler(), WM_CLOSE, 0, 0);
        }
    }
    const bool capture = !m_screenshotPath.empty() && captureReady;
    if (capture) {
        auto desc = m_pRenderTargets[m_nCurrentFrame]->GetDesc();
        UINT64 size = 0;
        m_pDev->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, nullptr, &size);
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC buffer{};
        buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        buffer.Width = size;
        buffer.Height = 1;
        buffer.DepthOrArraySize = 1;
        buffer.MipLevels = 1;
        buffer.SampleDesc.Count = 1;
        buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        const HRESULT hr = m_pDev->CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST,
            nullptr, IID_PPV_ARGS(readback.GetAddressOf()));
        if (FAILED(hr)) {
            std::cerr << "[D3d12RHI] Screenshot readback allocation FAILED: "
                      << hr << std::endl;
            m_screenshotPath.clear();
            PostMessage(m_fGetWindowHandler(), WM_CLOSE, 0, 0);
        } else {
            D3D12_RESOURCE_BARRIER copyBarrier{};
            copyBarrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            copyBarrier.Transition.pResource = m_pRenderTargets[m_nCurrentFrame];
            copyBarrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
            copyBarrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            copyBarrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            m_pCmdList->ResourceBarrier(1, &copyBarrier);
            D3D12_TEXTURE_COPY_LOCATION source{};
            source.pResource = m_pRenderTargets[m_nCurrentFrame];
            source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            D3D12_TEXTURE_COPY_LOCATION destination{};
            destination.pResource = readback.Get();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            destination.PlacedFootprint = footprint;
            m_pCmdList->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
            std::swap(copyBarrier.Transition.StateBefore, copyBarrier.Transition.StateAfter);
            m_pCmdList->ResourceBarrier(1, &copyBarrier);
        }
    }

    D3D12_RESOURCE_BARRIER barrier;

    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    barrier.Transition.pResource = m_pRenderTargets[m_nCurrentFrame];
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

    m_pCmdList->ResourceBarrier(1, &barrier);

    const auto submitStarted = std::chrono::steady_clock::now();
    my_assert(SUCCEEDED(m_pCmdList->Close()));
    ID3D12CommandList* ppCommandLists[] = {m_pCmdList};
    m_pGraphicsCommandQueue->ExecuteCommandLists(_countof(ppCommandLists),
                                                 ppCommandLists);
    timing.submitMs = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - submitStarted)
                          .count();

    if (readback) {
        WaitForIdle();
        const HRESULT hr = saveScreenshot(readback.Get(), footprint);
        if (FAILED(hr)) {
            std::cerr << "[D3d12RHI] Screenshot FAILED: " << hr << std::endl;
        } else {
            std::wcerr << L"[D3d12RHI] Screenshot saved: " << m_screenshotPath
                       << std::endl;
        }
        m_screenshotPath.clear();
        PostMessage(m_fGetWindowHandler(), WM_CLOSE, 0, 0);
    }

    // swap the back buffer and the front buffer
    const auto presentStarted = std::chrono::steady_clock::now();
    my_assert(SUCCEEDED(m_pSwapChain->Present(1, 0)));
    timing.presentMs = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - presentStarted)
                           .count();

    const auto frameWaitStarted = std::chrono::steady_clock::now();
    moveToNextFrame();
    timing.frameWaitMs = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - frameWaitStarted)
                             .count();
    m_lastFrameTiming = timing;
}

HRESULT D3d12RHI::saveScreenshot(
    ID3D12Resource* readback, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint) {
    if (footprint.Footprint.Format != DXGI_FORMAT_R8G8B8A8_UNORM) {
        return E_NOTIMPL;
    }
    const UINT64 rowBytes = static_cast<UINT64>(footprint.Footprint.Width) * 4;
    const UINT64 byteCount = rowBytes * footprint.Footprint.Height;
    if (!rowBytes || !footprint.Footprint.Height ||
        rowBytes > footprint.Footprint.RowPitch ||
        byteCount > (std::numeric_limits<UINT>::max)()) {
        return E_INVALIDARG;
    }
    // GetCopyableFootprints does not include padding after the final row.
    const UINT64 mappedBytes = static_cast<UINT64>(footprint.Footprint.RowPitch) *
                               (footprint.Footprint.Height - 1) + rowBytes;
    const UINT64 bufferSize = readback->GetDesc().Width;
    if (footprint.Offset > bufferSize || mappedBytes > bufferSize - footprint.Offset) {
        return E_INVALIDARG;
    }
    const HRESULT comResult = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(comResult) && comResult != RPC_E_CHANGED_MODE) {
        return comResult;
    }
    bool outputOpened = false;
    const HRESULT result = [&]() -> HRESULT {
        using Microsoft::WRL::ComPtr;
        ComPtr<IWICImagingFactory> factory;
        HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr,
            CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.GetAddressOf()));
        if (FAILED(hr)) return hr;
        ComPtr<IWICStream> stream;
        hr = factory->CreateStream(stream.GetAddressOf());
        if (FAILED(hr)) return hr;
        hr = stream->InitializeFromFilename(m_screenshotPath.c_str(), GENERIC_WRITE);
        if (FAILED(hr)) return hr;
        outputOpened = true;
        ComPtr<IWICBitmapEncoder> encoder;
        hr = factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, encoder.GetAddressOf());
        if (FAILED(hr)) return hr;
        hr = encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache);
        if (FAILED(hr)) return hr;
        ComPtr<IWICBitmapFrameEncode> frame;
        hr = encoder->CreateNewFrame(frame.GetAddressOf(), nullptr);
        if (FAILED(hr)) return hr;
        hr = frame->Initialize(nullptr);
        if (FAILED(hr)) return hr;
        hr = frame->SetSize(footprint.Footprint.Width, footprint.Footprint.Height);
        if (FAILED(hr)) return hr;
        WICPixelFormatGUID format = GUID_WICPixelFormat32bppBGRA;
        hr = frame->SetPixelFormat(&format);
        if (FAILED(hr)) return hr;
        if (!IsEqualGUID(format, GUID_WICPixelFormat32bppBGRA)) {
            std::cerr << "[D3d12RHI] PNG encoder rejected BGRA pixel format"
                      << std::endl;
            return E_NOTIMPL;
        }
        std::vector<BYTE> pixels(static_cast<size_t>(byteCount));
        void* data = nullptr;
        D3D12_RANGE range{static_cast<SIZE_T>(footprint.Offset),
                         static_cast<SIZE_T>(footprint.Offset + mappedBytes)};
        hr = readback->Map(0, &range, &data);
        if (FAILED(hr)) return hr;
        const auto* source = static_cast<const BYTE*>(data) + footprint.Offset;
        for (UINT y = 0; y < footprint.Footprint.Height; ++y) {
            auto* row = pixels.data() + static_cast<size_t>(y) * rowBytes;
            memcpy(row, source + static_cast<size_t>(y) * footprint.Footprint.RowPitch,
                   static_cast<size_t>(rowBytes));
            for (UINT x = 0; x < footprint.Footprint.Width; ++x) {
                std::swap(row[x * 4], row[x * 4 + 2]);
                row[x * 4 + 3] = 255;
            }
        }
        D3D12_RANGE written{0, 0};
        readback->Unmap(0, &written);
        hr = frame->WritePixels(footprint.Footprint.Height, static_cast<UINT>(rowBytes),
            static_cast<UINT>(byteCount), pixels.data());
        if (FAILED(hr)) return hr;
        hr = frame->Commit();
        if (FAILED(hr)) return hr;
        return encoder->Commit();
    }();
    if (FAILED(result) && outputOpened && !DeleteFileW(m_screenshotPath.c_str())) {
        std::cerr << "[D3d12RHI] Failed to remove incomplete screenshot: "
                  << GetLastError() << std::endl;
    }
    if (SUCCEEDED(comResult)) CoUninitialize();
    return result;
}

void D3d12RHI::msaaResolve() {
    auto& m_pCmdList = m_pGraphicsCommandLists[0];

    D3D12_RESOURCE_BARRIER barrier[2];

    barrier[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier[0].Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    barrier[0].Transition.pResource = m_pRenderTargets.back();
    barrier[0].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barrier[0].Transition.StateAfter = D3D12_RESOURCE_STATE_RESOLVE_SOURCE;
    barrier[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

    barrier[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier[1].Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    barrier[1].Transition.pResource = m_pRenderTargets[m_nCurrentFrame];
    barrier[1].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barrier[1].Transition.StateAfter = D3D12_RESOURCE_STATE_RESOLVE_DEST;
    barrier[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    m_pCmdList->ResourceBarrier(2, barrier);

    m_pCmdList->ResolveSubresource(m_pRenderTargets[m_nCurrentFrame], 0,
                                   m_pRenderTargets.back(), 0,
                                   m_eSurfaceFormat);

    barrier[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier[0].Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    barrier[0].Transition.pResource = m_pRenderTargets.back();
    barrier[0].Transition.StateBefore = D3D12_RESOURCE_STATE_RESOLVE_SOURCE;
    barrier[0].Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barrier[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

    barrier[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier[1].Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    barrier[1].Transition.pResource = m_pRenderTargets[m_nCurrentFrame];
    barrier[1].Transition.StateBefore = D3D12_RESOURCE_STATE_RESOLVE_DEST;
    barrier[1].Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barrier[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    m_pCmdList->ResourceBarrier(2, barrier);
}

ID3D12Resource* D3d12RHI::CreateUniformBuffers(size_t bufferSize, std::wstring_view bufferName) {
    D3D12_HEAP_PROPERTIES prop = {D3D12_HEAP_TYPE_UPLOAD,
                                  D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                                  D3D12_MEMORY_POOL_UNKNOWN, 1, 1};

    ID3D12Resource* pRes;
    D3D12_RESOURCE_DESC resourceDesc{};
    resourceDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    resourceDesc.Alignment = 0;
    resourceDesc.Height = 1;
    resourceDesc.DepthOrArraySize = 1;
    resourceDesc.MipLevels = 1;
    resourceDesc.Format = ::DXGI_FORMAT_UNKNOWN;
    resourceDesc.SampleDesc.Count = 1;
    resourceDesc.SampleDesc.Quality = 0;
    resourceDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    resourceDesc.Flags = D3D12_RESOURCE_FLAG_NONE;
    resourceDesc.Width = ALIGN(bufferSize, 256);

    my_assert(SUCCEEDED(m_pDev->CreateCommittedResource(
        &prop, D3D12_HEAP_FLAG_NONE, &resourceDesc,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
        IID_PPV_ARGS(&pRes))));

    pRes->SetName(bufferName.data());

    return pRes;
}

void D3d12RHI::UpdateUniformBufer(ConstantBuffer* constantBuffers, const void* buffer) {
    // 上传数据
    void* data;
    D3D12_RANGE readRange = {0, 0};
    my_assert(SUCCEEDED(
        constantBuffers[m_nCurrentFrame].buffer->Map(0, &readRange, &data)));

    std::memcpy(data, buffer, constantBuffers[m_nCurrentFrame].size);

    constantBuffers[m_nCurrentFrame].buffer->Unmap(0, &readRange);
}

ID3D12Resource* D3d12RHI::AllocateGeometryBuffer(size_t bytes, GeometryUploads* uploads) {
    D3D12_HEAP_PROPERTIES prop{};
    prop.Type = D3D12_HEAP_TYPE_DEFAULT;
    prop.CreationNodeMask = prop.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC resourceDesc{};
    resourceDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    resourceDesc.Width = bytes;
    resourceDesc.Height = 1;
    resourceDesc.DepthOrArraySize = 1;
    resourceDesc.MipLevels = 1;
    resourceDesc.SampleDesc.Count = 1;
    resourceDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ID3D12Resource* buffer = nullptr;
    auto* timing = uploads ? uploads->timing : nullptr;
    const auto started = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto allocated = m_pDev->CreateCommittedResource(
            &prop, D3D12_HEAP_FLAG_NONE, &resourceDesc,
            D3D12_RESOURCE_STATE_COMMON, nullptr,
            IID_PPV_ARGS(&buffer));
    if (timing) timing->allocationMs += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    return SUCCEEDED(allocated) ? buffer : nullptr;
}

void D3d12RHI::queueGeometrySlice(GeometryUploads* uploads, ID3D12Resource* buffer,
                                   size_t offset, const void* data, size_t bytes) {
    const auto capacity = buffer->GetDesc().Width;
    if (!uploads || !bytes || offset > capacity || bytes > capacity - offset) {
        throw std::invalid_argument("Invalid D3D12 geometry upload range");
    }
    uploads->copies.push_back({buffer, data, bytes, offset});
}

ID3D12Resource* D3d12RHI::createGeometryBuffer(const void* data, size_t bytes,
                                               GeometryUploads* uploads) {
    Microsoft::WRL::ComPtr<ID3D12Resource> buffer;
    buffer.Attach(AllocateGeometryBuffer(bytes, uploads));
    if (!buffer) return nullptr;
    if (uploads) {
        uploads->copies.push_back({buffer.Get(), data, bytes, 0});
        return buffer.Detach();
    }

    D3D12_HEAP_PROPERTIES prop{};
    prop.Type = D3D12_HEAP_TYPE_UPLOAD;
    prop.CreationNodeMask = prop.VisibleNodeMask = 1;
    auto resourceDesc = buffer->GetDesc();
    Microsoft::WRL::ComPtr<ID3D12Resource> staging;
    if (FAILED(m_pDev->CreateCommittedResource(
            &prop, D3D12_HEAP_FLAG_NONE, &resourceDesc,
            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
            IID_PPV_ARGS(&staging)))) {
        return nullptr;
    }
    D3D12_SUBRESOURCE_DATA subresource{};
    subresource.pData = data;
    beginSingleTimeCommands();
    UpdateSubresources<1>(m_pCopyCommandList, buffer.Get(), staging.Get(), 0, 0, 1, &subresource);
    endSingleTimeCommands();
    return buffer.Detach();
}

void D3d12RHI::CommitGeometryUploads(GeometryUploads& uploads) {
    if (uploads.copies.empty()) return;
    const auto started = uploads.timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    size_t bytes = 0;
    for (const auto& copy : uploads.copies) bytes += copy.bytes;

    D3D12_HEAP_PROPERTIES prop{};
    prop.Type = D3D12_HEAP_TYPE_UPLOAD;
    prop.CreationNodeMask = prop.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    Microsoft::WRL::ComPtr<ID3D12Resource> staging;
    RequireInitialization(m_pDev->CreateCommittedResource(
        &prop, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ,
        nullptr, IID_PPV_ARGS(&staging)), "Create geometry batch staging buffer");
    const D3D12_RANGE noRead{0, 0};
    void* mapped = nullptr;
    RequireInitialization(staging->Map(0, &noRead, &mapped), "Map geometry batch staging buffer");

    size_t offset = 0;
    beginSingleTimeCommands();
    for (const auto& copy : uploads.copies) {
        std::memcpy(static_cast<uint8_t*>(mapped) + offset, copy.data, copy.bytes);
        m_pCopyCommandList->CopyBufferRegion(copy.destination, copy.destinationOffset,
                                           staging.Get(), offset, copy.bytes);
        offset += copy.bytes;
    }
    staging->Unmap(0, nullptr);
    double waitMs = 0;
    endSingleTimeCommands(uploads.timing ? &waitMs : nullptr);
    if (uploads.timing) {
        uploads.timing->copySetupMs += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count() - waitMs;
        uploads.timing->copyWaitMs += waitMs;
    }
    uploads.copies.clear();
}

D3d12RHI::VertexBuffer D3d12RHI::CreateVertexBuffer(const void* pData,
                                                    size_t element_size,
                                                    int32_t stride_size,
                                                    GeometryUploads* uploads,
                                                    ID3D12Resource* packedBuffer, size_t offset) {
    VertexBuffer vertexBuffer{};
    const auto bytes = element_size * stride_size;
    if (packedBuffer) queueGeometrySlice(uploads, packedBuffer, offset, pData, bytes);
    else vertexBuffer.buffer = createGeometryBuffer(pData, bytes, uploads);
    auto* buffer = packedBuffer ? packedBuffer : vertexBuffer.buffer;
    if (!buffer) return vertexBuffer;
    vertexBuffer.descriptor.BufferLocation =
        buffer->GetGPUVirtualAddress() + offset;
    vertexBuffer.descriptor.StrideInBytes = (UINT)(stride_size);
    vertexBuffer.descriptor.SizeInBytes = (UINT)element_size * stride_size;

    return vertexBuffer;
}

D3d12RHI::IndexBuffer D3d12RHI::CreateIndexBuffer(const void* pData,
                                                  size_t element_size,
                                                  int32_t index_size,
                                                  GeometryUploads* uploads,
                                                  ID3D12Resource* packedBuffer, size_t offset) {
    IndexBuffer indexBuffer{};
    const auto bytes = element_size * index_size;
    if (packedBuffer) queueGeometrySlice(uploads, packedBuffer, offset, pData, bytes);
    else indexBuffer.buffer = createGeometryBuffer(pData, bytes, uploads);
    auto* buffer = packedBuffer ? packedBuffer : indexBuffer.buffer;
    if (!buffer) return indexBuffer;
    indexBuffer.descriptor.BufferLocation =
        buffer->GetGPUVirtualAddress() + offset;
    switch (index_size) {
        case 2:
            indexBuffer.descriptor.Format = ::DXGI_FORMAT_R16_UINT;
            break;
        case 4:
            indexBuffer.descriptor.Format = ::DXGI_FORMAT_R32_UINT;
            break;
        default:
            my_assert(0);
    }
    indexBuffer.descriptor.SizeInBytes = element_size * index_size;
    indexBuffer.indexCount = element_size;

    return indexBuffer;
}

void D3d12RHI::BeginFrame() {
    my_assert(SUCCEEDED(m_pGraphicsCommandAllocators[m_nCurrentFrame]->Reset()));
    my_assert(SUCCEEDED(m_pGraphicsCommandLists[0]->Reset(
        m_pGraphicsCommandAllocators[m_nCurrentFrame], nullptr)));
    if (m_frameTimestamps) {
        const UINT first = 2 * m_nCurrentFrame;
        if (m_frameTimestampReady[m_nCurrentFrame]) {
            // The frame-slot fence has completed before its command allocator is reused.
            void* data = nullptr;
            const D3D12_RANGE read{first * sizeof(UINT64), (first + 2) * sizeof(UINT64)};
            if (SUCCEEDED(m_frameTimestampResults->Map(0, &read, &data))) {
                const auto* ticks = static_cast<const UINT64*>(data) + first;
                std::cout << "D3D12_GPU_FRAME ms="
                          << (ticks[1] - ticks[0]) * 1000.0 / m_frameTimestampFrequency << '\n';
                const D3D12_RANGE written{0, 0};
                m_frameTimestampResults->Unmap(0, &written);
            }
        }
        m_pGraphicsCommandLists[0]->EndQuery(m_frameTimestamps, D3D12_QUERY_TYPE_TIMESTAMP, first);
    }
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = m_pRenderTargets[m_nCurrentFrame];
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    m_pGraphicsCommandLists[0]->ResourceBarrier(1, &barrier);
}

void D3d12RHI::BeginCompute() {
    my_assert(SUCCEEDED(m_pComputeCommandAllocator->Reset()));
    my_assert(SUCCEEDED(m_pComputeCommandList->Reset(
        m_pComputeCommandAllocator, nullptr)));
}

void D3d12RHI::SetComputePipelineState(ID3D12PipelineState* pipelineState,
                                       ID3D12RootSignature* rootSignature) {
    m_pComputeCommandList->SetPipelineState(pipelineState);
    m_pComputeCommandList->SetComputeRootSignature(rootSignature);
}

void D3d12RHI::BindComputeTexture(ID3D12Resource* texture,
                                  ID3D12DescriptorHeap* descriptorHeap) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = texture;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    m_pComputeCommandList->ResourceBarrier(1, &barrier);

    D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
    view.Format = texture->GetDesc().Format;
    view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    m_pDev->CreateUnorderedAccessView(
        texture, nullptr, &view, descriptorHeap->GetCPUDescriptorHandleForHeapStart());
    ID3D12DescriptorHeap* heaps[] = {descriptorHeap};
    m_pComputeCommandList->SetDescriptorHeaps(1, heaps);
    m_pComputeCommandList->SetComputeRootDescriptorTable(
        0, descriptorHeap->GetGPUDescriptorHandleForHeapStart());
}

void D3d12RHI::Dispatch(uint32_t width, uint32_t height, uint32_t depth) {
    m_pComputeCommandList->Dispatch(width, height, depth);
}

void D3d12RHI::EndCompute(ID3D12Resource* texture) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = texture;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    m_pComputeCommandList->ResourceBarrier(1, &barrier);
    submitComputeCommands();
    std::cerr << "Compute completed" << std::endl;
}

void D3d12RHI::submitComputeCommands() {
    const HRESULT closed = m_pComputeCommandList->Close();
    my_assert(SUCCEEDED(closed));
    if (FAILED(closed)) {
        // A reused allocator refuses Close() while a previous submission is
        // still executing; the shared compute fence event would then stay
        // unsignalled and wait forever on slower drivers (observed with
        // WARP). Reset the list back to the recording state and drop this
        // submission instead of deadlocking.
        m_pComputeCommandList->Reset(m_pComputeCommandAllocator, nullptr);
        return;
    }
    ID3D12CommandList* lists[] = {m_pComputeCommandList};
    m_pComputeCommandQueue->ExecuteCommandLists(1, lists);

    ID3D12Fence* fence = nullptr;
    my_assert(SUCCEEDED(m_pDev->CreateFence(
        0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))));
    my_assert(SUCCEEDED(m_pComputeCommandQueue->Signal(fence, 1)));
    // Per-submission event: a stale completion of an earlier queue signal
    // cannot wake this wait (auto-reset events race when reused across
    // submissions on slow software drivers).
    HANDLE event = nullptr;
    my_assert((event = CreateEventW(nullptr, FALSE, FALSE, nullptr)) != nullptr);
    my_assert(SUCCEEDED(fence->SetEventOnCompletion(1, event)));
    my_assert(WaitForSingleObject(event, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(event);
    // Drain any stale signal queued on the shared member event so future
    // users never observe a completion that does not belong to them.
    ResetEvent(m_hComputeFenceEvent);
    SafeRelease(&fence);
}

void D3d12RHI::EndFrame(bool resolveSwapChain) {
    // MSAA Resolve
    if (resolveSwapChain && m_fGetGfxConfigHandler().msaaSamples > 1) {
        msaaResolve();
    }
}

#include "imgui_impl_dx12.h"

void D3d12RHI::DrawGUI(ID3D12DescriptorHeap* pCbvRsvHeap) {
    auto& m_pCmdList = m_pGraphicsCommandLists[0];

    // now draw GUI overlay
    D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle;
    // bind the final RTV
    rtvHandle =
        m_pRtvHeaps[m_nCurrentFrame]->GetCPUDescriptorHandleForHeapStart();
    m_pCmdList->OMSetRenderTargets(1, &rtvHandle, FALSE, nullptr);

    // set descriptor heaps
    ID3D12DescriptorHeap* ppHeaps[] = {pCbvRsvHeap};
    m_pCmdList->SetDescriptorHeaps(static_cast<int32_t>(_countof(ppHeaps)),
                                   ppHeaps);

    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), m_pCmdList);
}
