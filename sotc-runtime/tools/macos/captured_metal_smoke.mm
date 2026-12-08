// SPDX-License-Identifier: GPL-2.0-or-later
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

constexpr size_t inputSize = 16;
constexpr size_t outputSize = 8;

static id<MTLTexture> makeTexture(id<MTLDevice> device, size_t size, MTLTextureUsage usage) {
    auto *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                   width:size height:size mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = usage;
    return [device newTextureWithDescriptor:desc];
}

static id<MTLFunction> loadShader(id<MTLDevice> device, const char *path) {
    NSError *error = nil;
    NSURL *url = [NSURL fileURLWithFileSystemRepresentation:path isDirectory:NO relativeToURL:nil];
    id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
    id<MTLFunction> shader = [library newFunctionWithName:@"main0"];
    if (!shader)
        std::fprintf(stderr, "Cannot load main0 from %s: %s\n", path, error.localizedDescription.UTF8String ?: "missing shader");
    return shader;
}

static int checkDepthPipeline(id<MTLDevice> device, const char *vertex, const char *fragment) {
    auto *descriptor = [MTLRenderPipelineDescriptor new];
    descriptor.vertexFunction = loadShader(device, vertex);
    descriptor.fragmentFunction = loadShader(device, fragment);
    descriptor.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    descriptor.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    if (!descriptor.vertexFunction || !descriptor.fragmentFunction)
        return 1;

    NSError *error = nil;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!pipeline) {
        std::fprintf(stderr, "Cannot link Metal depth pipeline: %s\n", error.localizedDescription.UTF8String ?: "unknown error");
        return 1;
    }
    std::printf("PASS: linked captured vertex and rewritten fragment shader on %s\n", device.name.UTF8String);
    return 0;
}

static int checkReduction(id<MTLDevice> device, const char *path, bool maximum) {
    id<MTLFunction> shader = loadShader(device, path);
    if (!shader)
        return 1;
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:shader error:&error];
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < outputSize * outputSize) {
        std::fprintf(stderr, "Cannot create compute pipeline: %s\n", error.localizedDescription.UTF8String ?: "unsupported group size");
        return 1;
    }

    id<MTLTexture> input = makeTexture(device, inputSize, MTLTextureUsageShaderRead);
    id<MTLTexture> output = makeTexture(device, outputSize, MTLTextureUsageShaderWrite);
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    if (!input || !output || !encoder) {
        std::fputs("Cannot allocate Metal resources\n", stderr);
        return 1;
    }

    std::array<float, inputSize * inputSize> values{};
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>((73 * i + 101) % 257) / 256.0f;
    [input replaceRegion:MTLRegionMake2D(0, 0, inputSize, inputSize) mipmapLevel:0
               withBytes:values.data() bytesPerRow:inputSize * sizeof(float)];
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:input atIndex:0];
    [encoder setTexture:output atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(outputSize, outputSize, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "Metal dispatch failed: %s\n", commands.error.localizedDescription.UTF8String ?: "unknown error");
        return 1;
    }

    std::array<float, outputSize * outputSize> actual{};
    [output getBytes:actual.data() bytesPerRow:outputSize * sizeof(float)
          fromRegion:MTLRegionMake2D(0, 0, outputSize, outputSize) mipmapLevel:0];
    for (size_t y = 0; y < outputSize; ++y) {
        for (size_t x = 0; x < outputSize; ++x) {
            size_t i = 2 * y * inputSize + 2 * x;
            const auto samples = {values[i], values[i + 1], values[i + inputSize], values[i + inputSize + 1]};
            const float expected = maximum ? std::max(samples) : std::min(samples);
            const float result = actual[y * outputSize + x];
            if (result != expected) {
                std::fprintf(stderr, "%s at (%zu, %zu): expected %.8g, got %.8g\n", path, x, y, expected, result);
                return 1;
            }
        }
    }
    std::printf("PASS %s: all %zu texels matched on %s\n", maximum ? "maximum" : "minimum",
                outputSize * outputSize, device.name.UTF8String);
    return 0;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        id<MTLDevice> metal = MTLCreateSystemDefaultDevice();
        if (!metal) {
            std::fputs("No Metal device\n", stderr);
            return 1;
        }
        if (argc == 4 && std::strcmp(argv[1], "depth") == 0)
            return checkDepthPipeline(metal, argv[2], argv[3]);
        if (argc == 3 && (std::strcmp(argv[1], "min") == 0 || std::strcmp(argv[1], "max") == 0))
            return checkReduction(metal, argv[2], std::strcmp(argv[1], "max") == 0);
        std::fprintf(stderr, "Usage: %s min|max compute.metallib OR %s depth vertex.metallib fragment.metallib\n", argv[0], argv[0]);
        return 2;
    }
}
