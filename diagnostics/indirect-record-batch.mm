#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct Record {
    uint32_t source, count_source, destination, element_limit, count_limit;
};

static constexpr NSUInteger RecordsPerBatch = 96;
static constexpr NSUInteger InputWords = 256;
static constexpr NSUInteger OutputStride = 8;
static constexpr NSUInteger OutputBytes = RecordsPerBatch * OutputStride * sizeof(uint32_t);

static NSString* const BatchKernel = @R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Record { uint source, count_source, destination, element_limit, count_limit; };
kernel void build_indirect_records(const device Record* records [[buffer(0)]],
                                   const device uint* input [[buffer(1)]],
                                   device uint* output [[buffer(2)]],
                                   uint id [[thread_position_in_grid]]) {
    const Record record = records[id];
    const uint count = record.count_limit == 0 ? 1 : min(record.count_limit, input[record.count_source]);
    const uint elements = min(record.element_limit, input[record.source] * count);
    device uint* result = output + record.destination;
    result[0] = max((elements + 63u) >> 6u, 1u);
    result[1] = 1u;
    result[2] = 1u;
    result[3] = elements;
    result[4] = count;
}
)METAL";

static double Run(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline,
                  id<MTLBuffer> input, id<MTLBuffer> output, id<MTLBuffer> table,
                  id<MTLBuffer> flatTable, bool batch) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    if (batch) {
        [encoder setBuffer:table offset:0 atIndex:0];
        [encoder setBuffer:input offset:0 atIndex:1];
        [encoder setBuffer:output offset:0 atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(RecordsPerBatch, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        const auto* records = static_cast<const Record*>(table.contents);
        std::array<uint32_t, 48> push{};
        constexpr NSUInteger flatStride = 256;
        [encoder setBytes:push.data() length:sizeof(push) atIndex:0];
        [encoder setBuffer:input offset:0 atIndex:1];
        [encoder setBuffer:input offset:0 atIndex:2];
        std::memset(flatTable.contents, 0, flatTable.length);
        for (NSUInteger i = 0; i < RecordsPerBatch; ++i) {
            auto* flat = reinterpret_cast<uint32_t*>(static_cast<char*>(flatTable.contents) +
                                                      i * flatStride);
            const auto& record = records[i];
            flat[18] = record.source;
            flat[19] = record.count_source;
            flat[20] = record.element_limit;
            flat[21] = record.count_limit;
            flat[33] = 5;
            [encoder setBuffer:output offset:record.destination * sizeof(uint32_t) atIndex:3];
            [encoder setBuffer:flatTable offset:i * flatStride atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "%s\n", command.error.localizedDescription.UTF8String);
        return -1;
    }
    return (command.GPUEndTime - command.GPUStartTime) * 1e6;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "Pass the original compute shader's Metal source file.\n");
        return 2;
    }
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError* error = nil;
        NSString* originalSource = [NSString stringWithContentsOfFile:@(argv[1])
                                                               encoding:NSUTF8StringEncoding error:&error];
        id<MTLLibrary> original = originalSource ? [device newLibraryWithSource:originalSource
                                                                        options:nil error:&error] : nil;
        if (!original) {
            fprintf(stderr, "Original shader: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLLibrary> batch = [device newLibraryWithSource:BatchKernel options:nil error:&error];
        if (!batch) {
            fprintf(stderr, "Batch shader: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLComputePipelineState> a = [device newComputePipelineStateWithFunction:
            [original newFunctionWithName:@"main0"] error:&error];
        id<MTLComputePipelineState> b = [device newComputePipelineStateWithFunction:
            [batch newFunctionWithName:@"build_indirect_records"] error:&error];
        if (!a || !b) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> input = [device newBufferWithLength:InputWords * sizeof(uint32_t) options:0];
        id<MTLBuffer> table = [device newBufferWithLength:RecordsPerBatch * sizeof(Record) options:0];
        id<MTLBuffer> flatTable = [device newBufferWithLength:RecordsPerBatch * 256 options:0];
        id<MTLBuffer> scalarOutput = [device newBufferWithLength:OutputBytes options:0];
        id<MTLBuffer> batchOutput = [device newBufferWithLength:OutputBytes options:0];
        auto* values = static_cast<uint32_t*>(input.contents);
        auto* records = static_cast<Record*>(table.contents);
        std::vector<double> scalarTimes, batchTimes;
        for (uint32_t trial = 0; trial < 30; ++trial) {
            for (uint32_t i = 0; i < InputWords; ++i) {
                values[i] = i % 5 == 0 ? i : (trial + 1) * 0x9e3779b9u + i * 257u;
            }
            for (uint32_t i = 0; i < RecordsPerBatch; ++i) {
                const uint32_t elementLimit = i % 4 == 0 ? 0 : i % 4 == 1 ? 1023 : 0xffffffffu;
                const uint32_t countLimit = i % 3 == 0 ? 0 : i % 3 == 1 ? 4 : 0xffffffffu;
                const uint32_t slot = (i * 37 + trial) % RecordsPerBatch;
                records[i] = {(i * 11u + trial) % uint32_t(InputWords),
                              (i * 31u + trial * 5u) % uint32_t(InputWords),
                              slot * uint32_t(OutputStride), elementLimit, countLimit};
            }
            std::memset(scalarOutput.contents, 0x5a, OutputBytes);
            std::memset(batchOutput.contents, 0x5a, OutputBytes);
            double scalar, batched;
            if (trial % 2 == 0) {
                scalar = Run(queue, a, input, scalarOutput, table, flatTable, false);
                batched = Run(queue, b, input, batchOutput, table, flatTable, true);
            } else {
                batched = Run(queue, b, input, batchOutput, table, flatTable, true);
                scalar = Run(queue, a, input, scalarOutput, table, flatTable, false);
            }
            if (scalar < 0 || batched < 0 ||
                std::memcmp(scalarOutput.contents, batchOutput.contents, OutputBytes) != 0) {
                fprintf(stderr, "Batch mismatch at trial %u\n", trial);
                return 1;
            }
            if (trial >= 4) {
                scalarTimes.push_back(scalar);
                batchTimes.push_back(batched);
            }
        }
        std::sort(scalarTimes.begin(), scalarTimes.end());
        std::sort(batchTimes.begin(), batchTimes.end());
        printf("30x%lu records and surrounding bytes matched. GPU medians: %.2f us scalar, %.2f us batched.\n",
               RecordsPerBatch, scalarTimes[scalarTimes.size() / 2], batchTimes[batchTimes.size() / 2]);
    }
}
