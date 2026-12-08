#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "sotc_readback_check.h"
#include <cstdio>
int main(int argc, char** argv) { @autoreleasepool {
    if(argc!=2)return 2;
    NSString* dir=@(argv[1]);
    auto device=MTLCreateSystemDefaultDevice();auto queue=[device newCommandQueue];NSError* error=nil;
    auto manager=[MTLCaptureManager sharedCaptureManager];
    BOOL supported=[manager supportsDestination:MTLCaptureDestinationGPUTraceDocument];
    auto cd=[MTLCaptureDescriptor new];cd.captureObject=queue;cd.destination=MTLCaptureDestinationGPUTraceDocument;
    cd.outputURL=[NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"pattern.gputrace"]];
    BOOL tracing=NO;
    NSLog(@"device=%@ Xcode trace supported=%d started=%d %@",device.name,supported,tracing,error);
    NSString* source=@"#include <metal_stdlib>\nusing namespace metal;\n"
    "vertex float4 vs(uint i [[vertex_id]]) { float2 p[3]={{-1,-1},{3,-1},{-1,3}}; return float4(p[i],0,1);}"
    "struct O { uint c [[color(0)]]; float d [[depth(any)]]; };"
    "fragment O fs(float4 p [[position]]) {uint x=p.x,y=p.y; return {13u*x+71u*y, ((x^y)&1)?0.75f:0.25f};}";
    auto lib=[device newLibraryWithSource:source options:nil error:&error];
    auto pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=[lib newFunctionWithName:@"vs"];pd.fragmentFunction=[lib newFunctionWithName:@"fs"];
    pd.colorAttachments[0].pixelFormat=MTLPixelFormatR32Uint;
    pd.depthAttachmentPixelFormat=pd.stencilAttachmentPixelFormat=MTLPixelFormatDepth32Float_Stencil8;
    auto pipe=[device newRenderPipelineStateWithDescriptor:pd error:&error];if(!pipe){NSLog(@"%@",error);return 1;}
    auto make=[&](MTLPixelFormat format){auto t=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:64 height:32 mipmapped:NO];t.storageMode=MTLStorageModePrivate;t.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;return [device newTextureWithDescriptor:t];};
    auto color=make(MTLPixelFormatR32Uint),depth=make(MTLPixelFormatDepth32Float_Stencil8);
    auto pdsc=[MTLRenderPassDescriptor new];pdsc.colorAttachments[0].texture=color;
    pdsc.depthAttachment.texture=pdsc.stencilAttachment.texture=depth;
    pdsc.depthAttachment.loadAction=pdsc.colorAttachments[0].loadAction=MTLLoadActionClear;
    pdsc.depthAttachment.storeAction=pdsc.colorAttachments[0].storeAction=MTLStoreActionStore;
    tracing=getenv("SOTC_CAPTURE_FIXTURE") && supported && [manager startCaptureWithDescriptor:cd error:&error];
    NSLog(@"one command buffer, Xcode trace start=%d %@",tracing,error);
    auto cb=[queue commandBuffer];cb.label=@"fixture-0 draw-0";
    auto enc=[cb renderCommandEncoderWithDescriptor:pdsc];auto ds=[MTLDepthStencilDescriptor new];
    ds.depthWriteEnabled=YES;ds.depthCompareFunction=MTLCompareFunctionAlways;
    [enc setRenderPipelineState:pipe];[enc setDepthStencilState:[device newDepthStencilStateWithDescriptor:ds]];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[enc endEncoding];
    for(int i=0;i<2;i++){
        id<MTLTexture> t=i?depth:color;NSString* name=i?@"depth":@"color";
        auto buf=[device newBufferWithLength:8192 options:MTLResourceStorageModeShared];
        auto blit=[cb blitCommandEncoder];[blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(64,32,1) toBuffer:buf destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:8192 options:i?MTLBlitOptionDepthFromDepthStencil:MTLBlitOptionNone];[blit endEncoding];
        Metal::SotcReduceTexture((__bridge void*)cb,(__bridge void*)t,64,32,0,0,[[dir stringByAppendingPathComponent:[name stringByAppendingString:@".gpu-rows"]] fileSystemRepresentation]);
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done){if(done.status==MTLCommandBufferStatusCompleted)[[NSData dataWithBytes:buf.contents length:8192] writeToFile:[dir stringByAppendingPathComponent:[name stringByAppendingString:@".raw"]] atomically:YES];}];
    }
    [cb commit];[cb waitUntilCompleted];if(tracing)[manager stopCapture];NSLog(@"status=%lu %@",(unsigned long)cb.status,cb.error);
    return cb.status==MTLCommandBufferStatusCompleted?0:1;
}}
