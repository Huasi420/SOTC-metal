#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "sotc_readback_check.h"
#include <cstdio>
#include <cstdlib>

namespace Metal {
uint64_t SotcBufferLength(void* buffer) { return [(__bridge id<MTLBuffer>)buffer length]; }

void SotcReduceTexture(void* command_buffer, void* texture, uint32_t w, uint32_t h,
                       uint32_t level, uint32_t slice, const char* output) {
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLTexture> tex = (__bridge id<MTLTexture>)texture;
    const bool array = tex.textureType == MTLTextureType2DArray;
    if (!array && tex.textureType != MTLTextureType2D) return;
    NSString* type;
    NSString* load;
    switch (tex.pixelFormat) {
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatDepth32Float:
        type = @"depth2d"; load = @"as_type<uint>(value)"; break;
    case MTLPixelFormatR32Uint:
        type = @"texture2d"; load = @"value.x"; break;
    case MTLPixelFormatRGBA16Float:
        type = @"texture2d"; load = @"uint(as_type<ushort>(half(value.x))) ^ (uint(as_type<ushort>(half(value.y))) << 8) ^ (uint(as_type<ushort>(half(value.z))) << 16)"; break;
    default: std::fprintf(stderr,"SotC reduction: unsupported format %lu\n",(unsigned long)tex.pixelFormat); return;
    }
    // A second blit and the texel load are compared on the GPU. The scratch buffer is
    // shared, hazard-tracked and private to this observer. One row limits trace size.
    if (tex.pixelFormat == MTLPixelFormatR32Uint && std::getenv("SOTC_READBACK_WITNESS")) {
        const NSUInteger stride = (w * sizeof(uint32_t) + 255) & ~NSUInteger(255);
        auto scratch = [cb.device newBufferWithLength:stride options:MTLResourceStorageModeShared];
        auto pair = [cb.device newBufferWithLength:w * 2 * sizeof(uint32_t)
                                           options:MTLResourceStorageModeShared];
        auto blit = [cb blitCommandEncoder];
        [blit copyFromTexture:tex sourceSlice:slice sourceLevel:level sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(w,1,1) toBuffer:scratch destinationOffset:0
            destinationBytesPerRow:stride destinationBytesPerImage:stride];
        [blit endEncoding];
        NSString* shader = [NSString stringWithFormat:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void pairs(texture2d%@<uint,access::read> t [[texture(0)]],"
            "device const uint* b [[buffer(0)]], device uint2* out [[buffer(1)]],"
            "constant uint2& p [[buffer(2)]], uint x [[thread_position_in_grid]]) {"
            "out[x]=uint2(t.read(uint2(x,0),%@p.x).x,b[x]);}",array?@"_array":@"",array?@"p.y,":@""];
        NSError* error = nil;
        auto library = [cb.device newLibraryWithSource:shader options:nil error:&error];
        auto pipeline = library ? [cb.device newComputePipelineStateWithFunction:
            [library newFunctionWithName:@"pairs"] error:&error] : nil;
        if (pipeline) {
            auto enc = [cb computeCommandEncoder];
            enc.label = @"SotC direct texel and independent tracked blit";
            uint32_t location[2] = { level, slice };
            [enc setComputePipelineState:pipeline];
            [enc setTexture:tex atIndex:0];
            [enc setBuffer:scratch offset:0 atIndex:0];
            [enc setBuffer:pair offset:0 atIndex:1];
            [enc setBytes:location length:sizeof(location) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(w,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            NSString* path = [@(output) stringByAppendingString:@".pairs"];
            NSString* metadata = [NSString stringWithFormat:
                @"format=%lu usage=%lu hazard=%lu storage=%lu type=%lu swizzle=%lu,%lu,%lu,%lu level=%u slice=%u",
                (unsigned long)tex.pixelFormat,(unsigned long)tex.usage,(unsigned long)tex.hazardTrackingMode,
                (unsigned long)tex.storageMode,(unsigned long)tex.textureType,(unsigned long)tex.swizzle.red,
                (unsigned long)tex.swizzle.green,(unsigned long)tex.swizzle.blue,(unsigned long)tex.swizzle.alpha,level,slice];
            // The game queue records with unretained references. Keep private observer
            // resources alive through execution, including the source of the second read.
            NSArray* keep = @[tex, scratch, pipeline, pair];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done){
                [keep count];
                if (done.status != MTLCommandBufferStatusCompleted) return;
                [[NSData dataWithBytes:pair.contents length:pair.length] writeToFile:path atomically:YES];
                [metadata writeToFile:[path stringByAppendingString:@".txt"] atomically:YES
                             encoding:NSUTF8StringEncoding error:nil];
            }];
        } else {
            NSLog(@"SotC paired readback: %@", error);
        }
    }
    // One thread per row, independent of the texture-to-buffer blit and its row pitch.
    NSString* source=[NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void reduce_rows(%@%@<%@,access::read> t [[texture(0)]], device uint* o [[buffer(0)]],"
        " constant uint4& p [[buffer(1)]], uint y [[thread_position_in_grid]]) {"
        " if(y>=p.y)return; uint hash=2166136261u; for(uint x=0;x<p.x;++x){"
        " auto value=t.read(uint2(x,y),%@p.z); hash=(hash^(%@))*16777619u;} o[y]=hash;}",
        type,array?@"_array":@"",tex.pixelFormat==MTLPixelFormatR32Uint?@"uint":@"float",
        array?@"p.w,":@"",load];
    NSError* error=nil;
    id<MTLLibrary> lib=[cb.device newLibraryWithSource:source options:nil error:&error];
    id<MTLComputePipelineState> pipeline=lib ? [cb.device newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"reduce_rows"] error:&error] : nil;
    if(!pipeline){NSLog(@"SotC reduction: %@",error);return;}
    id<MTLBuffer> rows=[cb.device newBufferWithLength:h*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    e.label=@"SotC independent attachment fingerprint";
    uint32_t p[4]={w,h,level,slice};
    [e setComputePipelineState:pipeline];[e setTexture:tex atIndex:0];
    [e setBuffer:rows offset:0 atIndex:0];[e setBytes:p length:sizeof(p) atIndex:1];
    [e dispatchThreads:MTLSizeMake(h,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e endEncoding];
    NSString* path=[NSString stringWithUTF8String:output];
    NSArray* keep = @[tex, pipeline, rows];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done){
        [keep count];
        if(done.status!=MTLCommandBufferStatusCompleted){NSLog(@"SotC reduction: %@",done.error);return;}
        NSData* result=[NSData dataWithBytes:rows.contents length:rows.length];
        [result writeToFile:path atomically:YES];
    }];
}
}
