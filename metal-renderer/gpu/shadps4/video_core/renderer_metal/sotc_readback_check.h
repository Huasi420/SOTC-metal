// Diagnostic only. Ends its own encoders and leaves submission to the caller.
#pragma once
#include <cstdint>
namespace Metal {
uint64_t SotcBufferLength(void* buffer);
void SotcReduceTexture(void* command_buffer, void* texture, uint32_t width, uint32_t height,
                       uint32_t level, uint32_t slice, const char* output);
}
