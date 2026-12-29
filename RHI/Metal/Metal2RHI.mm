#import <MetalKit/MetalKit.h>
#import <ImageIO/ImageIO.h>
#import <simd/simd.h>

#import "Metal2RHI.h"

#import "Metal2GraphicsManager.h"

#include <array>
#include <cstring>
#include <limits>
#include <stack>
#include <stdexcept>
#include "IApplication.hpp"
#include "PointShadowMatrices.hpp"
#include "SceneSkinning.hpp"

#include "imgui_impl_metal.h"

using namespace My;

static MTLPixelFormat getMtlPixelFormat(const COMPRESSED_FORMAT compressed_format) {
    MTLPixelFormat format;

    switch (compressed_format) {
        case COMPRESSED_FORMAT::DXT1:
        case COMPRESSED_FORMAT::BC1:
            format = MTLPixelFormatBC1_RGBA;
            break;
        case COMPRESSED_FORMAT::DXT3:
        case COMPRESSED_FORMAT::BC2:
            format = MTLPixelFormatBC2_RGBA;
            break;
        case COMPRESSED_FORMAT::DXT5:
        case COMPRESSED_FORMAT::BC3:
            format = MTLPixelFormatBC3_RGBA;
            break;
        case COMPRESSED_FORMAT::BC4:
            format = MTLPixelFormatBC4_RUnorm;
            break;
        case COMPRESSED_FORMAT::BC5:
            format = MTLPixelFormatBC5_RGUnorm;
            break;
        case COMPRESSED_FORMAT::BC6H:
            format = MTLPixelFormatBC6H_RGBUfloat;
            break;
        case COMPRESSED_FORMAT::BC7:
            format = MTLPixelFormatBC7_RGBAUnorm;
            break;
        case COMPRESSED_FORMAT::ASTC_4x4:
            format = MTLPixelFormatASTC_4x4_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_5x4:
            format = MTLPixelFormatASTC_5x4_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_5x5:
            format = MTLPixelFormatASTC_5x5_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_6x5:
            format = MTLPixelFormatASTC_6x5_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_6x6:
            format = MTLPixelFormatASTC_6x6_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_8x5:
            format = MTLPixelFormatASTC_8x5_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_8x6:
            format = MTLPixelFormatASTC_8x6_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_8x8:
            format = MTLPixelFormatASTC_8x8_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_10x5:
            format = MTLPixelFormatASTC_10x5_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_10x6:
            format = MTLPixelFormatASTC_10x6_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_10x8:
            format = MTLPixelFormatASTC_10x8_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_10x10:
            format = MTLPixelFormatASTC_10x10_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_12x10:
            format = MTLPixelFormatASTC_12x10_sRGB;
            break;
        case COMPRESSED_FORMAT::ASTC_12x12:
            format = MTLPixelFormatASTC_12x12_sRGB;
            break;
        default:
            assert(0);
    }

    return format;
}

static MTLPixelFormat getMtlPixelFormat(const PIXEL_FORMAT pixel_format) {
    MTLPixelFormat format;

    switch (pixel_format) {
        case PIXEL_FORMAT::R8:
            format = MTLPixelFormatR8Unorm;
            break;
        case PIXEL_FORMAT::RG8:
            format = MTLPixelFormatRG8Unorm;
            break;
        case PIXEL_FORMAT::RGBA8:
            format = MTLPixelFormatRGBA8Unorm;
            break;
        case PIXEL_FORMAT::RGBA16:
            format = MTLPixelFormatRGBA16Float;
            break;
        case PIXEL_FORMAT::RGBA32:
            format = MTLPixelFormatRGBA32Float;
            break;
        case PIXEL_FORMAT::D32:
            format = MTLPixelFormatDepth32Float;
            break;
        case PIXEL_FORMAT::RG32:
            format = MTLPixelFormatRG32Float;
            break;
        default:
            assert(0);
    }

    return format;
}

// The max number of command buffers in flight
static const NSUInteger GEFSMaxBuffersInFlight = GfxConfiguration::kMaxInFlightFrameCount;

@implementation Metal2RHI {
    std::vector<dispatch_semaphore_t> _inFlightSemaphores;
    id<MTLCommandQueue> _graphicsQueue;
    std::vector<id<MTLCommandBuffer>> _commandBuffers;
    id<MTLCommandBuffer> _computeCommandBuffer;
    id<MTLRenderCommandEncoder> _renderEncoder;
    id<MTLComputeCommandEncoder> _computeEncoder;

    // Metal objects
    id<MTLBuffer> _uniformBuffers[GEFSMaxBuffersInFlight];
    id<MTLBuffer> _lightInfo[GEFSMaxBuffersInFlight];
    id<MTLBuffer> _instanceTransformBuffers[GEFSMaxBuffersInFlight];
    NSUInteger _instanceTransformBufferSizes[GEFSMaxBuffersInFlight];
    ShadowMapConstants shadow_map_constants;
    NSUInteger _shadowInstanceCount;
    std::vector<id<MTLBuffer>> _vertexBuffers;
    std::vector<std::array<id<MTLBuffer>, GEFSMaxBuffersInFlight>> _skinnedVertexBuffers;
    std::vector<id<MTLBuffer>> _indexBuffers;
    id<MTLSamplerState> _sampler0;
    id<MTLComputePipelineState> _materialTextureCopyPipeline;

    MTKView* _mtkView;

    // Optional headless capture: launch with `-screenshot <path>` and optionally
    // `-screenshotDelay <seconds>` to save a rendered frame as PNG and quit.
    NSString* _screenshotPath;
    NSString* _screenshotWaitFor;
    CFTimeInterval _screenshotTime;
    // Optional `-screenshotFrame <n>`: capture the n-th GUI frame instead of waiting a wall-clock delay.
    NSInteger _screenshotFrame;
    NSInteger _frameCount;
    BOOL _screenshotRequested;
    BOOL _initialized;
}

- (MTLPixelFormat)getMtlPixelFormat:(const Image &)img {
    MTLPixelFormat format;

    if (img.compressed) {
        format = getMtlPixelFormat(img.compress_format);
    } else {
        format = getMtlPixelFormat(img.pixel_format);
    }

    return format;
}

/// Initialize with the MetalKit view from which we'll obtain our Metal device.  We'll also use this
/// mtkView object to set the pixel format and other properties of our drawable
- (nullable instancetype)initWithMetalKitView:(nonnull MTKView*)mtkView
                                      device:(id<MTLDevice>)device {
    self = [super init];
    if (self) {
        if (!mtkView || !device) {
            NSLog(@"Metal initialization requires a view and device");
            [self release];
            return nil;
        }
        _mtkView = mtkView;
        _device = device;

        NSUserDefaults* defaults = [NSUserDefaults standardUserDefaults];
        _screenshotPath = [[defaults stringForKey:@"screenshot"] copy];
        _screenshotWaitFor = [[defaults stringForKey:@"screenshotWaitFor"] copy];
        if (_screenshotPath) {
            double delay = [defaults objectForKey:@"screenshotDelay"]
                               ? [defaults doubleForKey:@"screenshotDelay"]
                               : 45.0;
            _screenshotTime = CACurrentMediaTime() + delay;
            _screenshotFrame = [defaults integerForKey:@"screenshotFrame"];
            // The drawable texture is read back with a blit
            _mtkView.framebufferOnly = NO;
        }
        _inFlightSemaphores.resize(GEFSMaxBuffersInFlight);
        for (int32_t i = 0; i < GEFSMaxBuffersInFlight; i++) {
            _inFlightSemaphores[i] = dispatch_semaphore_create(GEFSMaxBuffersInFlight);
        }
    }

    return self;
}

/// Create our metal render state objects including our shaders and render state pipeline objects
- (BOOL)loadMetal {
    // Create and load our basic Metal state objects

    for (NSUInteger i = 0; i < GEFSMaxBuffersInFlight; i++) {
        // Create and allocate our uniform buffer object.  Indicate shared storage so that both the
        // CPU can access the buffer
        _uniformBuffers[i] = [_device newBufferWithLength:kSizePerFrameConstantBuffer
                                                  options:MTLResourceStorageModeShared];
        if (!_uniformBuffers[i]) {
            NSLog(@"Metal uniform buffer allocation failed at frame %lu", i);
            return NO;
        }

        _uniformBuffers[i].label = [NSString stringWithFormat:@"uniformBuffer %lu", i];

        _lightInfo[i] = [_device newBufferWithLength:kSizeLightInfo
                                             options:MTLResourceStorageModeShared];
        if (!_lightInfo[i]) {
            NSLog(@"Metal light buffer allocation failed at frame %lu", i);
            return NO;
        }

        _lightInfo[i].label = [NSString stringWithFormat:@"lightInfo %lu", i];
    }

    ////////////////////////////
    // Sampler

    MTLSamplerDescriptor* samplerDescriptor = [MTLSamplerDescriptor new];
    samplerDescriptor.minFilter = MTLSamplerMinMagFilterLinear;
    samplerDescriptor.magFilter = MTLSamplerMinMagFilterLinear;
    samplerDescriptor.mipFilter = MTLSamplerMipFilterLinear;
    samplerDescriptor.rAddressMode = MTLSamplerAddressModeRepeat;
    samplerDescriptor.sAddressMode = MTLSamplerAddressModeRepeat;
    samplerDescriptor.tAddressMode = MTLSamplerAddressModeRepeat;

    _sampler0 = [_device newSamplerStateWithDescriptor:samplerDescriptor];
    [samplerDescriptor release];
    if (!_sampler0) {
        NSLog(@"Metal sampler allocation failed");
        return NO;
    }

    // Create the command queue
    _graphicsQueue = [_device newCommandQueue];
    if (!_graphicsQueue) {
        NSLog(@"Metal command queue allocation failed");
        return NO;
    }

    // Create command lists
    _commandBuffers.resize(GEFSMaxBuffersInFlight);
    for (NSUInteger i = 0; i < GEFSMaxBuffersInFlight; i++) {
        _commandBuffers[i] = [[_graphicsQueue commandBuffer] retain];
        if (!_commandBuffers[i]) {
            NSLog(@"Metal command buffer allocation failed at frame %lu", i);
            return NO;
        }
        _commandBuffers[i].label = [NSString stringWithFormat:@"Per Frame Command Buffer %lu", i];
    }
    return YES;
}

- (BOOL)initialize {
    if (_initialized) {
        NSLog(@"Metal RHI is already initialized");
        return NO;
    }
    if (![self loadMetal]) {
        [self finalize];
        return NO;
    }
    _initialized = YES;
    return YES;
}

- (void)waitForIdle {
    for (auto buffer : _commandBuffers) {
        if (buffer.status == MTLCommandBufferStatusCommitted ||
            buffer.status == MTLCommandBufferStatusScheduled) {
            [buffer waitUntilCompleted];
        }
    }
    if (_computeCommandBuffer.status == MTLCommandBufferStatusCommitted ||
        _computeCommandBuffer.status == MTLCommandBufferStatusScheduled) {
        [_computeCommandBuffer waitUntilCompleted];
    }
}

- (void)releaseSceneGeometry {
    [self waitForIdle];
    for (auto buffer : _vertexBuffers) [buffer release];
    _vertexBuffers.clear();
    for (auto& buffers : _skinnedVertexBuffers)
        for (auto buffer : buffers) [buffer release];
    _skinnedVertexBuffers.clear();
    for (auto buffer : _indexBuffers) [buffer release];
    _indexBuffers.clear();
}

- (void)finalize {
    [self releaseSceneGeometry];
    for (auto buffer : _commandBuffers) [buffer release];
    _commandBuffers.clear();
    [_computeCommandBuffer release];
    _computeCommandBuffer = nil;
    [_materialTextureCopyPipeline release];
    _materialTextureCopyPipeline = nil;
    for (NSUInteger i = 0; i < GEFSMaxBuffersInFlight; ++i) {
        [_uniformBuffers[i] release];
        _uniformBuffers[i] = nil;
        [_lightInfo[i] release];
        _lightInfo[i] = nil;
        [_instanceTransformBuffers[i] release];
        _instanceTransformBuffers[i] = nil;
        _instanceTransformBufferSizes[i] = 0;
    }
    [_sampler0 release];
    _sampler0 = nil;
    [_graphicsQueue release];
    _graphicsQueue = nil;
    _initialized = NO;
}

- (void)dealloc {
    [self finalize];
    for (auto semaphore : _inFlightSemaphores) {
        if (semaphore) dispatch_release(semaphore);
    }
    [_screenshotPath release];
    [_screenshotWaitFor release];
    [super dealloc];
}

- (void)createVertexBuffer:(const SceneObjectVertexArray&)v_property_array {
    [self createVertexBuffer:v_property_array skinned:NO];
}

- (void)createVertexBuffer:(const SceneObjectVertexArray&)v_property_array
                  skinned:(BOOL)skinned {
    id<MTLBuffer> vertexBuffer;
    auto dataSize = v_property_array.GetDataSize();
    auto pData = v_property_array.GetData();
    vertexBuffer = [_device newBufferWithBytes:pData
                                        length:dataSize
                                       options:MTLResourceStorageModeShared];
    vertexBuffer.label = [NSString stringWithCString:v_property_array.GetAttributeName().c_str()
                                            encoding:[NSString defaultCStringEncoding]];
    _vertexBuffers.push_back(vertexBuffer);
    std::array<id<MTLBuffer>, GEFSMaxBuffersInFlight> dynamicBuffers{};
    if (skinned) {
        for (auto& buffer : dynamicBuffers) {
            buffer = [_device newBufferWithLength:dataSize options:MTLResourceStorageModeShared];
            if (!buffer) {
                for (auto allocated : dynamicBuffers) [allocated release];
                throw std::runtime_error("Metal skin vertex buffer allocation failed");
            }
        }
    }
    _skinnedVertexBuffers.push_back(dynamicBuffers);
}

- (void)createIndexBuffer:(const SceneObjectIndexArray&)index_array {
    id<MTLBuffer> indexBuffer;
    auto dataSize = index_array.GetDataSize();
    auto pData = index_array.GetData();
    indexBuffer = [_device newBufferWithBytes:pData
                                       length:dataSize
                                      options:MTLResourceStorageModeShared];
    _indexBuffers.push_back(indexBuffer);
}

- (id<MTLTexture>)createTexture:(const Image&)image {
    id<MTLTexture> texture;

    @autoreleasepool {
        if (!image.data || !image.Width || !image.Height) {
            NSLog(@"Cannot upload an empty texture");
            throw std::runtime_error("Cannot upload an empty texture");
        }
        size_t maxMipLevels = 1;
        for (auto dimension = std::max(image.Width, image.Height); dimension > 1; dimension >>= 1) {
            ++maxMipLevels;
        }
        if (image.mipmaps.size() > maxMipLevels) {
            NSLog(@"Invalid texture mip count: %zu", image.mipmaps.size());
            throw std::runtime_error("Invalid texture mip count");
        }
        MTLTextureDescriptor* textureDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:[self getMtlPixelFormat:image]
                                                               width:image.Width
                                                              height:image.Height
                                                           mipmapped:NO];
        textureDesc.mipmapLevelCount = std::max(image.mipmaps.size(), size_t{1});
        textureDesc.usage = MTLTextureUsageShaderRead;

        texture = [_device newTextureWithDescriptor:textureDesc];
        if (!texture) {
            NSLog(@"Failed to allocate texture (%ux%u)", image.Width, image.Height);
            throw std::runtime_error("Failed to allocate texture");
        }

        if (image.mipmaps.empty()) {
            [texture replaceRegion:MTLRegionMake2D(0, 0, image.Width, image.Height)
                       mipmapLevel:0
                         withBytes:image.data
                       bytesPerRow:image.pitch];
        } else {
            for (size_t level = 0; level < image.mipmaps.size(); ++level) {
                const auto& mip = image.mipmaps[level];
                if (mip.Width != std::max(1u, image.Width >> level) ||
                    mip.Height != std::max(1u, image.Height >> level) ||
                    mip.offset > image.data_size || mip.data_size > image.data_size - mip.offset) {
                    [texture release];
                    NSLog(@"Invalid texture mip at level %zu", level);
                    throw std::runtime_error("Invalid texture mip");
                }
                [texture replaceRegion:MTLRegionMake2D(0, 0, mip.Width, mip.Height)
                           mipmapLevel:level
                             withBytes:image.data + mip.offset
                           bytesPerRow:mip.pitch];
            }
        }
    }

    return texture;
}

- (id<MTLComputePipelineState>)materialTextureCopyPipeline {
    if (!_materialTextureCopyPipeline) {
        NSError* error = nil;
        NSString* path = [[NSBundle mainBundle] pathForResource:@"Main" ofType:@"metallib"];
        id<MTLLibrary> library = path ? [_device newLibraryWithFile:path error:&error] : nil;
        id<MTLFunction> function = [library newFunctionWithName:@"material_texture_copy_comp_main"];
        if (function) {
            _materialTextureCopyPipeline = [_device newComputePipelineStateWithFunction:function
                                                                                  error:&error];
        }
        [function release];
        [library release];
        if (!_materialTextureCopyPipeline) {
            NSLog(@"Failed to create material texture copy pipeline: %@", error);
            throw std::runtime_error("Failed to create material texture copy pipeline");
        }
    }
    return _materialTextureCopyPipeline;
}

- (Texture2D)createMaterialTexture:(const Image&)image {
    id<MTLComputePipelineState> copyPipeline = nil;
    if (image.compressed && image.mipmaps.size() <= 1 &&
        (image.Width > 1 || image.Height > 1)) {
        copyPipeline = [self materialTextureCopyPipeline];
    }
    id<MTLTexture> source = [self createTexture:image];
    id<MTLTexture> texture = source;
    PIXEL_FORMAT pixelFormat = image.pixel_format;
    if (source.mipmapLevelCount == 1 && (image.Width > 1 || image.Height > 1)) {
        MTLPixelFormat format = source.pixelFormat;
        if (image.compressed) {
            switch (format) {
                case MTLPixelFormatBC1_RGBA:
                case MTLPixelFormatBC2_RGBA:
                case MTLPixelFormatBC3_RGBA:
                case MTLPixelFormatBC7_RGBAUnorm:
                    format = MTLPixelFormatRGBA8Unorm;
                    pixelFormat = PIXEL_FORMAT::RGBA8;
                    break;
                case MTLPixelFormatBC4_RUnorm:
                    format = MTLPixelFormatR8Unorm;
                    pixelFormat = PIXEL_FORMAT::R8;
                    break;
                case MTLPixelFormatBC5_RGUnorm:
                    format = MTLPixelFormatRG8Unorm;
                    pixelFormat = PIXEL_FORMAT::RG8;
                    break;
                default:
                    format = MTLPixelFormatRGBA16Float;
                    pixelFormat = PIXEL_FORMAT::RGBA16;
                    break;
            }
        }
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                               width:image.Width
                                                              height:image.Height
                                                           mipmapped:YES];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageShaderRead;
        if (image.compressed) desc.usage |= MTLTextureUsageShaderWrite;
        texture = [_device newTextureWithDescriptor:desc];
        if (!texture) {
            [source release];
            NSLog(@"Failed to allocate mipmapped material texture");
            throw std::runtime_error("Failed to allocate mipmapped material texture");
        }
        id<MTLCommandBuffer> commandBuffer = [_graphicsQueue commandBuffer];
        commandBuffer.label = @"Generate material mipmaps";
        if (image.compressed) {
            // BC formats cannot be mipmapped by a blit. Sample into an uncompressed base level first.
            id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
            [encoder setComputePipelineState:copyPipeline];
            [encoder setTexture:source atIndex:0];
            [encoder setTexture:texture atIndex:1];
            [encoder setSamplerState:_sampler0 atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake((image.Width + 7) / 8, (image.Height + 7) / 8, 1)
                    threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [encoder endEncoding];
        }
        id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
        if (!image.compressed) {
            [blit copyFromTexture:source
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(image.Width, image.Height, 1)
                       toTexture:texture
                destinationSlice:0
                destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        [blit generateMipmapsForTexture:texture];
        [blit endEncoding];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        [source release];
        if (commandBuffer.status != MTLCommandBufferStatusCompleted) {
            [texture release];
            NSLog(@"Material mip generation failed: %@", commandBuffer.error);
            throw std::runtime_error("Material mip generation failed");
        }
    }
    Texture2D result;
    result.handler = reinterpret_cast<TextureHandler>(texture);
    result.format = texture.pixelFormat;
    result.pixel_format = pixelFormat;
    result.width = image.Width;
    result.height = image.Height;
    result.mips = static_cast<uint32_t>(texture.mipmapLevelCount);
    return result;
}

- (void)updateTexture:(const _Nonnull id<MTLTexture>)texture image:(const My::Image &)image {
    @autoreleasepool {
        // upload the data
        MTLRegion region = {
            {0, 0, 0},                      // MTLOrigin
            {image.Width, image.Height, 1}  // MTLSize
        };

        [texture replaceRegion:region mipmapLevel:0 withBytes:image.data bytesPerRow:image.pitch];
    }
}

- (TextureCubeArray)createSkyBox:(const std::vector<std::shared_ptr<My::Image>>&)images;
{
    TextureCubeArray texture_out;
    id<MTLTexture> texture;

    assert(images.size() == 18);  // 6 sky-cube + 6 irrandiance + 6 radiance

    MTLPixelFormat format = [self getMtlPixelFormat:*images[0]];
    auto width = images[0]->Width;
    auto height = images[0]->Height;

    @autoreleasepool {
        MTLTextureDescriptor* textureDesc = [[MTLTextureDescriptor alloc] init];

        textureDesc.textureType = MTLTextureTypeCubeArray;
        textureDesc.arrayLength = 2;
        textureDesc.pixelFormat = format;
        textureDesc.width = width;
        textureDesc.height = height;
        textureDesc.mipmapLevelCount = std::max(images[16]->mipmaps.size(), (size_t)2);

        // create the texture obj
        texture = [_device newTextureWithDescriptor:textureDesc];

        // now upload the skybox
        for (int32_t slice = 0; slice < 6; slice++) {
            assert(images[slice]->mipmaps.size() == 1);
            MTLRegion region = {
                {0, 0, 0},                                        // MTLOrigin
                {images[slice]->Width, images[slice]->Height, 1}  // MTLSize
            };

            [texture replaceRegion:region
                       mipmapLevel:0
                             slice:slice
                         withBytes:images[slice]->data
                       bytesPerRow:images[slice]->pitch
                     bytesPerImage:images[slice]->data_size];
        }

        // now upload the irradiance map as 2nd mip of skybox
        for (int32_t slice = 6; slice < 12; slice++) {
            assert(images[slice]->mipmaps.size() == 1);
            MTLRegion region = {
                {0, 0, 0},                                        // MTLOrigin
                {images[slice]->Width, images[slice]->Height, 1}  // MTLSize
            };

            [texture replaceRegion:region
                       mipmapLevel:1
                             slice:slice - 6
                         withBytes:images[slice]->data
                       bytesPerRow:images[slice]->pitch
                     bytesPerImage:images[slice]->data_size];
        }

        // now upload the radiance map 2nd cubemap
        for (int32_t slice = 12; slice < 18; slice++) {
            int level = 0;
            for (auto& mip : images[slice]->mipmaps) {
                MTLRegion region = {
                    {0, 0, 0},                  // MTLOrigin
                    {mip.Width, mip.Height, 1}  // MTLSize
                };

                [texture replaceRegion:region
                           mipmapLevel:level++
                                 slice:slice - 6
                             withBytes:images[slice]->data + mip.offset
                           bytesPerRow:mip.pitch
                         bytesPerImage:mip.data_size];
            }
        }
    }

    texture_out.handler = reinterpret_cast<TextureHandler>(texture);
    texture_out.format = format;
    texture_out.width = width;
    texture_out.height = height;
    texture_out.pixel_format = images[0]->pixel_format;
    texture_out.size = 2;
    texture_out.mips = std::max(images[16]->mipmaps.size(), (size_t)2);

    return texture_out;
}

- (void)beginFrame:(My::Frame&)frame {
    if (frame.frameIndex < 0 ||
        frame.frameIndex >= GEFSMaxBuffersInFlight ||
        frame.instanceTransformData.empty() ||
        frame.instanceTransformRanges.size() != frame.batchContexts.size()) {
        throw std::logic_error("Invalid Metal instance transform frame data");
    }
    if (frame.instanceTransformData.size() >
        (std::numeric_limits<size_t>::max)() /
            sizeof(frame.instanceTransformData.front())) {
        throw std::overflow_error(
            "Metal instance transform stream is too large");
    }
    const auto transformByteCount =
        frame.instanceTransformData.size() *
        sizeof(frame.instanceTransformData.front());
    @autoreleasepool {
        // Wait to ensure only GEFSMaxBuffersInFlight are getting processed by any stage in the
        // Metal pipeline (App, Metal, Drivers, GPU, etc)
        dispatch_semaphore_wait(_inFlightSemaphores[frame.frameIndex], DISPATCH_TIME_FOREVER);

        auto& instanceBuffer =
            _instanceTransformBuffers[frame.frameIndex];
        if (!instanceBuffer ||
            _instanceTransformBufferSizes[frame.frameIndex] <
                transformByteCount) {
            [instanceBuffer release];
            instanceBuffer = [_device newBufferWithLength:transformByteCount
                                                   options:MTLResourceStorageModeShared];
            if (!instanceBuffer) {
                throw std::runtime_error(
                    "Metal instance transform buffer allocation failed");
            }
            _instanceTransformBufferSizes[frame.frameIndex] =
                transformByteCount;
        }
        std::memcpy(instanceBuffer.contents,
                    frame.instanceTransformData.data(), transformByteCount);

        for (const auto& context : frame.batchContexts) {
            if (!context->skinnedVertices) continue;
            auto prior = _commandBuffers[frame.frameIndex];
            if (prior.status == MTLCommandBufferStatusCommitted ||
                prior.status == MTLCommandBufferStatusScheduled) [prior waitUntilCompleted];
            const auto& batch = dynamic_cast<const MtlDrawBatchContext&>(*context);
            const auto& attributes = context->skinnedVertices->attributes;
            for (size_t i = 0; i < batch.property_count; ++i) {
                auto buffer = _skinnedVertexBuffers[batch.property_offset + i][frame.frameIndex];
                if (!buffer) continue;
                std::memcpy(buffer.contents, attributes[i].data(),
                            attributes[i].size() * sizeof(float));
            }
        }

        // now fill the per frame buffers
        [self setPerFrameConstants:frame.frameContext frameIndex:frame.frameIndex];
        [self setLightInfo:frame.lightInfo frameIndex:frame.frameIndex];

        MTLRenderPassDescriptor* renderPassDescriptor = _mtkView.currentRenderPassDescriptor;
        ImGui_ImplMetal_NewFrame(renderPassDescriptor);
    }

    [_commandBuffers[frame.frameIndex] release];
    _commandBuffers[frame.frameIndex] = [[_graphicsQueue commandBuffer] retain];
    _commandBuffers[frame.frameIndex].label =
        [NSString stringWithFormat:@"Per Frame Command Buffer %d", frame.frameIndex];
}

- (void)endFrame:(Frame&)frame {
    @autoreleasepool {
        MTLRenderPassDescriptor* renderPassDescriptor = _mtkView.currentRenderPassDescriptor;
        renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionLoad;
        renderPassDescriptor.depthAttachment.loadAction = MTLLoadActionLoad;

        id<MTLRenderCommandEncoder> renderEncoder = [_commandBuffers[frame.frameIndex]
            renderCommandEncoderWithDescriptor:renderPassDescriptor];
        renderEncoder.label = @"GuiRenderEncoder";

        auto imgui_draw_data = ImGui::GetDrawData();
        if (imgui_draw_data) {
            ImGui_ImplMetal_RenderDrawData(imgui_draw_data, _commandBuffers[frame.frameIndex],
                                           renderEncoder);
        }

        [renderEncoder endEncoding];

        ++_frameCount;
        const BOOL reached = _screenshotFrame > 0 ? _frameCount >= _screenshotFrame
                                                  : CACurrentMediaTime() >= _screenshotTime;
        if (_screenshotPath && !_screenshotRequested && reached &&
            (!_screenshotWaitFor || [[NSFileManager defaultManager] fileExistsAtPath:_screenshotWaitFor])) {
            _screenshotRequested = YES;
            [self encodeScreenshot:_mtkView.currentDrawable.texture
                     commandBuffer:_commandBuffers[frame.frameIndex]];
        }

        [_commandBuffers[frame.frameIndex] presentDrawable:_mtkView.currentDrawable];

        // Add completion hander which signals _inFlightSemaphore when Metal and the GPU has fully
        // finished processing the commands we're encoding this frame.
        __block dispatch_semaphore_t block_sema = _inFlightSemaphores[frame.frameIndex];
        [_commandBuffers[frame.frameIndex] addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
          dispatch_semaphore_signal(block_sema);
        }];

        [_commandBuffers[frame.frameIndex] commit];
    }
}

- (void)encodeScreenshot:(id<MTLTexture>)source commandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    const NSUInteger width = source.width;
    const NSUInteger height = source.height;
    const NSUInteger bytesPerRow = width * 4;
    id<MTLBuffer> buffer = [_device newBufferWithLength:bytesPerRow * height
                                                options:MTLResourceStorageModeShared];

    id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
    [blit copyFromTexture:source
                 sourceSlice:0
                 sourceLevel:0
                sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(width, height, 1)
                    toBuffer:buffer
           destinationOffset:0
      destinationBytesPerRow:bytesPerRow
    destinationBytesPerImage:bytesPerRow * height];
    [blit endEncoding];

    NSString* path = _screenshotPath;
    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> finished) {
      // Drawable pixel format is BGRA8Unorm
      CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
      CGContextRef context = CGBitmapContextCreate(
          buffer.contents, width, height, 8, bytesPerRow, colorSpace,
          kCGImageAlphaNoneSkipFirst | kCGBitmapByteOrder32Little);
      CGImageRef image = CGBitmapContextCreateImage(context);
      NSURL* url = [NSURL fileURLWithPath:path];
      CGImageDestinationRef destination =
          CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, NULL);
      bool saved = false;
      if (destination && image) {
          CGImageDestinationAddImage(destination, image, NULL);
          saved = CGImageDestinationFinalize(destination);
      }
      NSLog(@"[Metal2RHI] Screenshot %s: %@ (%lux%lu)", saved ? "saved" : "FAILED", path,
            (unsigned long)width, (unsigned long)height);
      if (destination) CFRelease(destination);
      if (image) CGImageRelease(image);
      if (context) CGContextRelease(context);
      CGColorSpaceRelease(colorSpace);

      dispatch_async(dispatch_get_main_queue(), ^{
        [NSApp terminate:nil];
      });
    }];
}

- (void)beginPass:(Frame&)frame {
    MTLRenderPassDescriptor* renderPassDescriptor;

    if (frame.renderToTexture) {
        renderPassDescriptor = [MTLRenderPassDescriptor new];
        if (frame.bGBuffer && frame.gbufferTextures.size() == 2) {
            // K-33 deferred geometry pass: both G-buffer attachments are filled
            // in one subpass and resolved later; the depth stays attached so the
            // lighting pass can depth-test against it.
            renderPassDescriptor.colorAttachments[0].texture =
                (id<MTLTexture>)frame.gbufferTextures[0].handler;
            renderPassDescriptor.colorAttachments[1].texture =
                (id<MTLTexture>)frame.gbufferTextures[1].handler;
            renderPassDescriptor.depthAttachment.texture =
                (id<MTLTexture>)frame.depthTexture.handler;
        } else if (frame.enableMSAA) {
            renderPassDescriptor.colorAttachments[0].texture =
                (id<MTLTexture>)frame.colorTextures[1].handler;
            renderPassDescriptor.colorAttachments[0].resolveTexture =
                (id<MTLTexture>)frame.colorTextures[0].handler;
            renderPassDescriptor.depthAttachment.texture =
                (id<MTLTexture>)frame.depthTexture.handler;
        } else {
            renderPassDescriptor.colorAttachments[0].texture =
                (id<MTLTexture>)frame.colorTextures[0].handler;
            renderPassDescriptor.depthAttachment.texture =
                (id<MTLTexture>)frame.depthTexture.handler;
        }
    } else {
        // Obtain a renderPassDescriptor generated from the view's drawable textures
        renderPassDescriptor = _mtkView.currentRenderPassDescriptor;
    }

    if (renderPassDescriptor != nil) {
        renderPassDescriptor.colorAttachments[0].clearColor = MTLClearColorMake(
            frame.clearColor[0], frame.clearColor[1], frame.clearColor[2], 1.0f);
        if (frame.bGBuffer) {
            // Neutral clears matching the other backends: no albedo, and
            // straight-up octahedral normal with zero rough/metal.
            renderPassDescriptor.colorAttachments[0].clearColor =
                MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            renderPassDescriptor.colorAttachments[1].clearColor =
                MTLClearColorMake(0.5, 0.5, 0.0, 0.0);
            renderPassDescriptor.colorAttachments[1].loadAction =
                frame.clearRT ? MTLLoadActionClear : MTLLoadActionLoad;
            renderPassDescriptor.colorAttachments[1].storeAction =
                MTLStoreActionStore;
        }
        if (frame.clearRT) {
            renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
            // K-33: the deferred lighting resolve clears color but reads the
            // depth the G-buffer pass wrote, so it loads instead of clearing.
            renderPassDescriptor.depthAttachment.loadAction =
                frame.clearDepth ? MTLLoadActionClear : MTLLoadActionLoad;
        } else {
            renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionLoad;
            renderPassDescriptor.depthAttachment.loadAction = MTLLoadActionDontCare;
        }
        if (frame.enableMSAA) {
            renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        } else {
            renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
        }
        // K-33: the G-buffer pass has to keep its depth for the resolve pass;
        // every other pass may discard it.
        renderPassDescriptor.depthAttachment.storeAction =
            frame.bGBuffer ? MTLStoreActionStore : MTLStoreActionDontCare;

        _renderEncoder = [_commandBuffers[frame.frameIndex]
            renderCommandEncoderWithDescriptor:renderPassDescriptor];
        _renderEncoder.label = @"Render Pass Render Encoder";
    }

    [_renderEncoder pushDebugGroup:@"Begin Pass"];

    MTLViewport viewport{
        0.0,
        0.0,
        static_cast<double>([renderPassDescriptor.colorAttachments[0].texture width]),
        static_cast<double>([renderPassDescriptor.colorAttachments[0].texture height]),
        0.0,
        1.0};
    [_renderEncoder setViewport:viewport];

    [renderPassDescriptor release];
}

- (void)endPass:(Frame&)frame {
    [_renderEncoder popDebugGroup];
    [_renderEncoder endEncoding];
    [_renderEncoder release];
}

- (void)beginCompute {
    // Create a new command buffer for each render pass to the current drawable
    [_computeCommandBuffer release];
    _computeCommandBuffer = [[_graphicsQueue commandBuffer] retain];
    _computeCommandBuffer.label = @"MyComputeCommand";

    _computeEncoder = [_computeCommandBuffer computeCommandEncoder];
    _computeEncoder.label = @"MyComputeEncoder";
}

- (void)endCompute {
    [_computeEncoder endEncoding];

    // Finalize rendering here & push the command buffer to the GPU
    [_computeCommandBuffer commit];
}

- (void)setPipelineState:(const MetalPipelineState&)pipelineState frameContext:(const Frame&)frame {
    _shadowInstanceCount = 1;
    switch (pipelineState.pipelineType) {
        case PIPELINE_TYPE::GRAPHIC: {
            switch (pipelineState.cullFaceMode) {
                case CULL_FACE_MODE::NONE:
                    [_renderEncoder setCullMode:MTLCullModeNone];
                    break;
                case CULL_FACE_MODE::FRONT:
                    [_renderEncoder setCullMode:MTLCullModeFront];
                    break;
                case CULL_FACE_MODE::BACK:
                    [_renderEncoder setCullMode:MTLCullModeBack];
                    break;
                default:
                    assert(0);
            }

            [_renderEncoder setFrontFacingWinding:MTLWindingClockwise];

            [_renderEncoder setRenderPipelineState:pipelineState.mtlRenderPipelineState];
            [_renderEncoder setDepthStencilState:pipelineState.depthState];

            [_renderEncoder setVertexBuffer:_uniformBuffers[frame.frameIndex] offset:0 atIndex:10];

            [_renderEncoder setFragmentBuffer:_uniformBuffers[frame.frameIndex]
                                       offset:0
                                      atIndex:10];

            [_renderEncoder setVertexBuffer:_lightInfo[frame.frameIndex] offset:0 atIndex:12];

            [_renderEncoder setFragmentBuffer:_lightInfo[frame.frameIndex] offset:0 atIndex:12];

            switch (pipelineState.flag) {
                case PIPELINE_FLAG::SHADOW:
                    [_renderEncoder setVertexBytes:static_cast<const void*>(&shadow_map_constants)
                                            length:sizeof(ShadowMapConstants)
                                           atIndex:13];
                    [_renderEncoder setFragmentBytes:static_cast<const void*>(&shadow_map_constants)
                                              length:sizeof(ShadowMapConstants)
                                             atIndex:13];
                    if (frame.lightInfo.lights[shadow_map_constants.light_index].lightType ==
                        LightType::Omni) {
                        _shadowInstanceCount = 6;
                    }
                    break;
                case PIPELINE_FLAG::NONE:
                    break;
                case PIPELINE_FLAG::DEBUG_DRAW:
                    break;
                default:
                    assert(0);
            }

            [_renderEncoder setFragmentSamplerState:_sampler0 atIndex:0];

            if (frame.skybox.handler) {
                [_renderEncoder setFragmentTexture:(id<MTLTexture>)frame.skybox.handler atIndex:10];
            }

            if (frame.brdfLUT.handler) {
                [_renderEncoder setFragmentTexture:(id<MTLTexture>)frame.brdfLUT.handler atIndex:6];
            }
        } break;
        case PIPELINE_TYPE::COMPUTE: {
            [_computeEncoder setComputePipelineState:pipelineState.mtlComputePipelineState];
        } break;
        default:
            assert(0);
    }
}

- (void)setPerFrameConstants:(const DrawFrameContext&)context frameIndex:(const int32_t)frameIndex {
    std::memcpy(_uniformBuffers[frameIndex].contents,
                &static_cast<const PerFrameConstants&>(context), sizeof(PerFrameConstants));
}

- (void)setLightInfo:(const LightInfo&)lightInfo frameIndex:(const int32_t)frameIndex {
    std::memcpy(_lightInfo[frameIndex].contents, &lightInfo, sizeof(LightInfo));
}

- (void)drawSkyBox:(const Frame&)frame {
    // Push a debug group allowing us to identify render commands in the GPU Frame Capture tool
    [_renderEncoder pushDebugGroup:@"DrawSkyBox"];

    [_renderEncoder setVertexBytes:static_cast<const void*>(My::SceneObjectSkyBox::skyboxVertices.data())
                            length:sizeof(My::SceneObjectSkyBox::skyboxVertices)
                           atIndex:0];

    id<MTLBuffer> indexBuffer;
    indexBuffer = [_device newBufferWithBytes:My::SceneObjectSkyBox::skyboxIndices.data()
                                       length:sizeof(My::SceneObjectSkyBox::skyboxIndices)
                                      options:MTLResourceStorageModeShared];

    if (indexBuffer != nil) {
        // Draw skybox
        [_renderEncoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                   indexCount:My::SceneObjectSkyBox::skyboxIndices.size()
                                    indexType:MTLIndexTypeUInt16
                                  indexBuffer:indexBuffer
                            indexBufferOffset:0];
    }

    [indexBuffer release];

    [_renderEncoder popDebugGroup];
}

// Called whenever the view needs to render
- (void)drawBatch:(const Frame&)frame {
    // Push a debug group allowing us to identify render commands in the GPU Frame Capture tool
    [_renderEncoder pushDebugGroup:@"DrawMesh"];
    for (size_t batchIndex = 0; batchIndex < frame.batchContexts.size();
         ++batchIndex) {
        const auto& pDbc = frame.batchContexts[batchIndex];
        if (!pDbc->node->Visible()) continue;
        if (pDbc->meshLOD != SelectDrawBatchMeshLOD(frame, *pDbc)) continue;
        const auto& instanceRange =
            frame.instanceTransformRanges.at(batchIndex);
        if (!instanceRange.count) continue;
        const auto& batchConstants =
            static_cast<const PerBatchConstants&>(*pDbc);
        [_renderEncoder setVertexBytes:&batchConstants
                                length:sizeof(PerBatchConstants)
                               atIndex:11];

        const auto& dbc = dynamic_cast<const MtlDrawBatchContext&>(*pDbc);
        if (instanceRange.offset > frame.instanceTransformData.size() ||
            instanceRange.count >
                frame.instanceTransformData.size() - instanceRange.offset) {
            throw std::logic_error("Invalid Metal draw batch instance range");
        }
        const NSUInteger instanceBufferOffset =
            static_cast<NSUInteger>(instanceRange.offset) *
            sizeof(frame.instanceTransformData.front());

        // Set mesh's vertex buffers
        for (uint32_t bufferIndex = 0; bufferIndex < dbc.property_count; bufferIndex++) {
            id<MTLBuffer> vertexBuffer = _vertexBuffers[dbc.property_offset + bufferIndex];
            if (pDbc->skinnedVertices) {
                auto dynamicBuffer = _skinnedVertexBuffers[dbc.property_offset + bufferIndex][frame.frameIndex];
                if (dynamicBuffer) vertexBuffer = dynamicBuffer;
            }
            [_renderEncoder setVertexBuffer:vertexBuffer offset:0 atIndex:bufferIndex];
        }
        [_renderEncoder setVertexBuffer:
            _instanceTransformBuffers[frame.frameIndex]
                                  offset:instanceBufferOffset
                                 atIndex:4];

        // Set any textures read/sampled from our render pipeline
        if (dbc.material.diffuseMap.handler) {
            [_renderEncoder setFragmentTexture:(id<MTLTexture>)dbc.material.diffuseMap.handler
                                       atIndex:0];
        }

        if (dbc.material.normalMap.handler) {
            [_renderEncoder setFragmentTexture:(id<MTLTexture>)dbc.material.normalMap.handler
                                       atIndex:1];
        }

        if (dbc.material.metallicMap.handler) {
            [_renderEncoder setFragmentTexture:(id<MTLTexture>)dbc.material.metallicMap.handler
                                       atIndex:2];
        }

        if (dbc.material.roughnessMap.handler) {
            [_renderEncoder setFragmentTexture:(id<MTLTexture>)dbc.material.roughnessMap.handler
                                       atIndex:3];
        }

        // K-33: during the deferred lighting resolve, indices 4 and 5 carry the
        // G-buffer instead of the material's ao/height textures (the resolve
        // shader reads them as gbuffer0/gbuffer1).
        const bool gbufferSlot =
            frame.resolveGBuffer && frame.gbufferTextures.size() == 2;

        if (gbufferSlot) {
            [_renderEncoder setFragmentTexture:
                (id<MTLTexture>)frame.gbufferTextures[0].handler atIndex:4];
            [_renderEncoder setFragmentTexture:
                (id<MTLTexture>)frame.gbufferTextures[1].handler atIndex:5];
        } else {
            if (dbc.material.aoMap.handler) {
                [_renderEncoder setFragmentTexture:(id<MTLTexture>)dbc.material.aoMap.handler
                                           atIndex:4];
            }

            // K-33: index 5 completes the material texture set the other backends
            // bind, so the pipeline's binding is always populated.
            if (dbc.material.heightMap.handler) {
                [_renderEncoder setFragmentTexture:(id<MTLTexture>)dbc.material.heightMap.handler
                                           atIndex:5];
            }
        }

        [_renderEncoder setFragmentSamplerState:_sampler0 atIndex:0];

        // Draw our mesh
        if (!_shadowInstanceCount ||
            instanceRange.count >
                (std::numeric_limits<NSUInteger>::max)() /
                    _shadowInstanceCount) {
            throw std::overflow_error("Metal draw instance count is too large");
        }
        [_renderEncoder drawIndexedPrimitives:dbc.index_mode
                                   indexCount:dbc.index_count
                                    indexType:dbc.index_type
                                  indexBuffer:_indexBuffers[dbc.index_offset]
                            indexBufferOffset:0
                                instanceCount:instanceRange.count *
                                              _shadowInstanceCount];
    }

    [_renderEncoder popDebugGroup];
}

- (void)generateTextureArray:(Texture2DArray&)texture_array {
    id<MTLTexture> texture;
    MTLPixelFormat format = getMtlPixelFormat(texture_array.pixel_format);

    @autoreleasepool {
        MTLTextureDescriptor* textureDesc = [[MTLTextureDescriptor alloc] init];

        textureDesc.textureType = MTLTextureType2DArray;
        textureDesc.arrayLength = texture_array.size;
        textureDesc.pixelFormat = format;
        textureDesc.width = texture_array.width;
        textureDesc.height = texture_array.height;
        textureDesc.storageMode = MTLStorageModePrivate;
        textureDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

        // create the texture obj
        texture = [_device newTextureWithDescriptor:textureDesc];
    }

    texture_array.handler = reinterpret_cast<TextureHandler>(texture);
    texture_array.format = format;
}

- (void)generateCubemapArray:(TextureCubeArray&)texture_array {
    id<MTLTexture> texture;
    MTLPixelFormat format = getMtlPixelFormat(texture_array.pixel_format);

    @autoreleasepool {
        MTLTextureDescriptor* textureDesc = [[MTLTextureDescriptor alloc] init];

        textureDesc.textureType = MTLTextureTypeCubeArray;
        textureDesc.arrayLength = texture_array.size;
        textureDesc.pixelFormat = format;
        textureDesc.width = texture_array.width;
        textureDesc.height = texture_array.height;
        textureDesc.storageMode = MTLStorageModePrivate;
        textureDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

        // create the texture obj
        texture = [_device newTextureWithDescriptor:textureDesc];
    }

    texture_array.handler = reinterpret_cast<TextureHandler>(texture);
    texture_array.format = format;
}

- (void)beginShadowMap:(const int32_t)light_index
             shadowmap:(const id<MTLTexture>)shadowmap
                 width:(const uint32_t)width
                height:(const uint32_t)height
           layer_index:(const int32_t)layer_index
                 frame:(const Frame&)frame {
    const auto& light = frame.lightInfo.lights[light_index];
    const bool cube = light.lightType == LightType::Omni;
    MTLRenderPassDescriptor* renderPassDescriptor = [MTLRenderPassDescriptor new];
    renderPassDescriptor.colorAttachments[0] = Nil;
    renderPassDescriptor.depthAttachment.texture = shadowmap;
    renderPassDescriptor.depthAttachment.level = 0;
    renderPassDescriptor.depthAttachment.slice = cube ? layer_index * 6 : layer_index;
    renderPassDescriptor.renderTargetArrayLength = cube ? 6 : 1;
    renderPassDescriptor.depthAttachment.clearDepth = 1.0;
    renderPassDescriptor.depthAttachment.loadAction = MTLLoadActionClear;
    renderPassDescriptor.depthAttachment.storeAction = MTLStoreActionStore;

    _renderEncoder =
        [_commandBuffers[frame.frameIndex] renderCommandEncoderWithDescriptor:renderPassDescriptor];
    _renderEncoder.label = @"Offline Render Encoder";

    [renderPassDescriptor release];

    [_renderEncoder pushDebugGroup:@"BeginShadowMap"];

    MTLViewport viewport{
        0.0, 0.0, static_cast<double>(shadowmap.width), static_cast<double>(shadowmap.height),
        0.0, 1.0};
    [_renderEncoder setViewport:viewport];

    shadow_map_constants = {};
    shadow_map_constants.light_index = light_index;
    shadow_map_constants.shadowmap_layer_index = static_cast<float>(layer_index);
    shadow_map_constants.near_plane = 1.0;
    shadow_map_constants.far_plane = POINT_SHADOW_FAR_PLANE;
    if (cube) {
        const Vector3f position{light.lightPosition[0], light.lightPosition[1],
                                light.lightPosition[2]};
        BuildPointShadowMatrices(shadow_map_constants.shadowMatrices, position,
                                  light.lightProjectionMatrix);
    }
}

- (void)endShadowMap:(const id<MTLTexture>)shadowmap
         layer_index:(const int32_t)layer_index
               frame:(const Frame&)frame {
    [_renderEncoder popDebugGroup];
    [_renderEncoder endEncoding];
    [_renderEncoder release];
}

- (void)setShadowMaps:(const Frame&)frame {
    if (frame.frameContext.shadowMap.handler) {
        [_renderEncoder setFragmentTexture:(id<MTLTexture>)frame.frameContext.shadowMap.handler
                                   atIndex:7];
    }

    if (frame.frameContext.globalShadowMap.handler) {
        [_renderEncoder
            setFragmentTexture:(id<MTLTexture>)frame.frameContext.globalShadowMap.handler
                       atIndex:8];
    }

    if (frame.frameContext.cubeShadowMap.handler) {
        [_renderEncoder setFragmentTexture:(id<MTLTexture>)frame.frameContext.cubeShadowMap.handler
                                   atIndex:9];
    }
}

- (void)releaseTexture:(id<MTLTexture>)texture {
    [texture release];
}

- (void)generateTextureForWrite:(Texture2D&)texture {
    id<MTLTexture> texture_out;
    MTLPixelFormat format = getMtlPixelFormat(texture.pixel_format);

    @autoreleasepool {
        MTLTextureDescriptor* textureDesc = [MTLTextureDescriptor new];

        textureDesc.pixelFormat = format;
        textureDesc.width = texture.width;
        textureDesc.height = texture.height;
        textureDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

        // create the texture obj
        texture_out = [_device newTextureWithDescriptor:textureDesc];
    }

    texture.handler = reinterpret_cast<TextureHandler>(texture_out);
    texture.format = format;
}

- (void)bindTextureForWrite:(const id<MTLTexture>)texture atIndex:(const uint32_t)atIndex {
    [_computeEncoder setTexture:texture atIndex:atIndex];
}

- (void)bindFragmentTexture:(const id<MTLTexture>)texture atIndex:(const uint32_t)atIndex {
    [_renderEncoder setFragmentTexture:texture atIndex:atIndex];
}

- (void)dispatch:(const uint32_t)width height:(const uint32_t)height depth:(const uint32_t)depth {
    [_computeEncoder pushDebugGroup:@"dispatch"];

    // Set the compute kernel's threadgroup size
    MTLSize threadgroupSize = MTLSizeMake(1, 1, 1);
    MTLSize threadgroupCount;

    // Calculate the number of rows and columns of threadgroups given the width of the input image
    // Ensure that you cover the entire image (or more) so you process every pixel
    threadgroupCount.width = (width + threadgroupSize.width - 1) / threadgroupSize.width;
    threadgroupCount.height = (height + threadgroupSize.height - 1) / threadgroupSize.height;
    threadgroupCount.depth = (depth + threadgroupSize.depth - 1) / threadgroupSize.depth;

    [_computeEncoder dispatchThreadgroups:threadgroupCount threadsPerThreadgroup:threadgroupSize];

    [_computeEncoder popDebugGroup];
}

- (void)present {
    [_mtkView setNeedsDisplay:YES];
}

- (void)createTextureView:(Texture2D&)texture_view
            texture_array:(const TextureArrayBase&)texture_array
                    slice:(const uint32_t)slice
                      mip:(const uint32_t)mip {
    id<MTLTexture> texture = (id<MTLTexture>)texture_array.handler;
    texture_view.handler =
        (TextureHandler)[texture newTextureViewWithPixelFormat:(MTLPixelFormat)texture_array.format
                                                   textureType:MTLTextureType2D
                                                        levels:{mip, 1}
                                                        slices:{slice, 1}];
    texture_view.format = texture_array.format;
    texture_view.width = texture_array.width;
    texture_view.height = texture_array.height;
}

- (void)generateTexture:(Texture2D&)texture {
    id<MTLTexture> texture_out;
    MTLPixelFormat format = getMtlPixelFormat(texture.pixel_format);

    @autoreleasepool {
        MTLTextureDescriptor* textureDesc = [MTLTextureDescriptor new];
        textureDesc.width = texture.width;
        textureDesc.height = texture.height;
        textureDesc.pixelFormat = format;
        textureDesc.storageMode = MTLStorageModePrivate;
        textureDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        if (texture.samples > 1) {
            textureDesc.textureType = MTLTextureType2DMultisample;
            textureDesc.sampleCount = texture.samples;
        } else {
            textureDesc.textureType = MTLTextureType2D;
        }

        // create the texture obj
        texture_out = [_device newTextureWithDescriptor:textureDesc];
    }

    texture.handler = reinterpret_cast<TextureHandler>(texture_out);
    texture.format = format;
}

@end
