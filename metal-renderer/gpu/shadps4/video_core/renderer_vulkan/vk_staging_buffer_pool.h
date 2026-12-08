// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <functional>
#include <memory>
#include <vector>

#include "common/types.h"
#include "video_core/buffer_cache/buffer.h"

namespace Metal {
class Device;
}

namespace Vulkan {

class Scheduler;

struct StagingBufferRef {
    VideoCore::Buffer* buffer{};
    u64 offset{};
    u64 size{};
    u8* mapped{};
    VideoCore::MemoryType type{};
};

class StagingBufferPool {
public:
    explicit StagingBufferPool(Metal::Device& device, Scheduler& scheduler);
    ~StagingBufferPool();

    StagingBufferPool(const StagingBufferPool&) = delete;
    StagingBufferPool& operator=(const StagingBufferPool&) = delete;

    /// Requests size bytes of memory of the given type.
    [[nodiscard]] StagingBufferRef Request(u64 size, VideoCore::MemoryType type, u64 alignment = 0,
                                           bool deferred = false);

    /// Releases a deferred allocation. It becomes reusable once the current tick completes.
    void FreeDeferred(const StagingBufferRef& ref);

    /// Submits accumulated copies at a command boundary when staging grows too fast.
    void DrainAllocationBurst();

    /// Releases idle memory.
    void TickFrame();

    /// Owned device-local, host-uncached and host-cached backing bytes.
    [[nodiscard]] std::array<u64, 3> BackingBytes() const;

    /// bbport: called with every device-local buffer the pool creates (`alive`) and before it
    /// releases one (the Runtime orders them: Runtime::RegisterOrdered).
    void SetDeviceLocalHook(std::function<void(const VideoCore::Buffer*, u64, bool)> hook) {
        device_local_hook = std::move(hook);
    }

private:
    struct Block {
        std::unique_ptr<VideoCore::StreamBuffer> buffer;
        u64 last_used_frame;
    };

    struct Ring {
        std::vector<Block> blocks;
        size_t current = 0;
    };

    struct LargeBuffer {
        std::unique_ptr<VideoCore::Buffer> buffer;
        u64 tick;
        u64 last_used_frame;
        bool held;
    };

    static constexpr size_t NUM_TYPES = 3;

    StagingBufferRef RequestFromRing(Ring& ring, u64 size, u64 alignment,
                                     VideoCore::MemoryType type);
    StagingBufferRef RequestLarge(u64 size, VideoCore::MemoryType type, bool deferred);

    void TrimRing(Ring& ring, u64& excess, bool immediate = false);
    void TrimLarge(std::vector<LargeBuffer>& cache, u64& excess, bool immediate = false);
    [[nodiscard]] u64 ExcessBytes(size_t type_index) const;

    void PublishStats() const;
    void TrackAllocation(u64 size);

    Metal::Device& device;
    Scheduler& scheduler;
    std::function<void(const VideoCore::Buffer*, u64, bool)> device_local_hook;
    void Notify(const VideoCore::Buffer& buffer, bool alive) const {
        if (device_local_hook && buffer.mem_type == VideoCore::MemoryType::DeviceLocal) {
            device_local_hook(&buffer, buffer.SizeBytes(), alive);
        }
    }

    std::array<Ring, NUM_TYPES> rings;
    u64 keep_blocks = 0; ///< bbport: ring blocks never trimmed
    std::array<std::vector<LargeBuffer>, NUM_TYPES> large_caches;
    u64 staging_budget{}; // optional soft cap per memory type; held and in-flight ranges survive
    u64 burst_budget{};
    u64 burst_tick{};
    u64 burst_bytes{};
    u64 frame = 0;
};

} // namespace Vulkan
