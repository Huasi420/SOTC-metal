#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// Dispatch the isolated SPIRV-Cross vertex function as a compute function on
// the bytes exported by the draw probe. The in-game pipeline is untouched.
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    @autoreleasepool {
        NSString* sourcePath = @(argv[1]);
        NSString* scene = @(argv[2]);
        NSString* output = @(argv[3]);
        NSError* error = nil;
        auto device = MTLCreateSystemDefaultDevice();
        auto source = [NSString stringWithContentsOfFile:sourcePath encoding:NSUTF8StringEncoding error:&error];
        auto lib = source ? [device newLibraryWithSource:source options:nil error:&error] : nil;
        auto function = [lib newFunctionWithName:@"replay"];
        auto pipeline = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
        if (!pipeline) { NSLog(@"%@", error); return 1; }
        NSArray* names = @[@"one-push.bin", @"one-binding0.bin", @"one-binding1.bin",
                           @"one-binding3.bin", @"one-indices.bin"];
        auto queue = [device newCommandQueue];
        auto cb = [queue commandBuffer];
        auto encoder = [cb computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        NSUInteger count = 0;
        for (NSUInteger i = 0; i < names.count; ++i) {
            auto data = [NSData dataWithContentsOfFile:[scene stringByAppendingPathComponent:names[i]]];
            if (!data.length) return 2;
            [encoder setBuffer:[device newBufferWithBytes:data.bytes length:data.length options:MTLResourceStorageModeShared] offset:0 atIndex:i];
            if (i == names.count - 1) count = data.length / sizeof(uint16_t);
        }
        auto result = [device newBufferWithLength:count * 4 * sizeof(float) options:MTLResourceStorageModeShared];
        [encoder setBuffer:result offset:0 atIndex:5];
        [encoder dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [encoder endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return 1; }
        return [[NSData dataWithBytes:result.contents length:result.length] writeToFile:output atomically:YES] ? 0 : 1;
    }
}
