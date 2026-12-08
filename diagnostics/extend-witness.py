from pathlib import Path
p=Path('metal-renderer/gpu/shadps4/video_core/renderer_metal/sotc_readback_check.mm')
s=p.read_text()
idx=s.index('    // One thread')
s=s[:idx]+'''    // A second blit and the texel load are compared on the GPU. The scratch buffer is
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
            @"#include <metal_stdlib>\\nusing namespace metal;\\n"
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
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done){
                if (done.status != MTLCommandBufferStatusCompleted) return;
                [[NSData dataWithBytes:pair.contents length:pair.length] writeToFile:path atomically:YES];
                [metadata writeToFile:[path stringByAppendingString:@".txt"] atomically:YES
                             encoding:NSUTF8StringEncoding error:nil];
            }];
        } else {
            NSLog(@"SotC paired readback: %@", error);
        }
    }
'''+s[idx:]
p.write_text(s.replace('#include <cstdio>','#include <cstdio>\n#include <cstdlib>'))
