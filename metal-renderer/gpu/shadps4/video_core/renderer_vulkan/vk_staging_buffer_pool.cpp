// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// SPDX-License-Identifier: GPL-2.0-or-later

#include "bbport_toggles.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/types.h"
#include "core/devtools/widget/gpu_memory.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"

namespace Vulkan {

using VideoCore::MemoryType;

namespace {

// bbport: staging memory is populated (allocated and cleared) by the kernel on first CPU access,
// ~2 ms per 16 MiB block. Streaming bursts a few seconds apart re-created the blocks trimmed
// in between and copies into them ran at 0.3 GB/s (stutter). Blocks now live 30 s idle, the
// upload ring keeps BB_STAGING_KEEP_MB (512) and is populated at startup.
constexpr u64 RING_IDLE_FRAMES = 3000;
constexpr u64 LARGE_IDLE_FRAMES = 3000;
constexpr u64 PREWARM_BLOCKS = 8;
constexpr u64 LARGE_MIN_GRANULARITY = 64_KB;
constexpr u64 BLOCK_SIZE = 16_MB;

u64 RoundAllocationSize(u64 size) {
    const u64 step = std::max(std::bit_floor(size) / 4, LARGE_MIN_GRANULARITY);
    return Common::AlignUp(size, step);
}

} // Anonymous namespace

StagingBufferPool::StagingBufferPool(Metal::Device& device_, Scheduler& scheduler_)
    : device{device_}, scheduler{scheduler_} {
    const char* env = std::getenv("BB_STAGING_KEEP_MB");
    keep_blocks = (env ? std::strtoull(env, nullptr, 10) : 512) * 1_MB / BLOCK_SIZE;
    if (const char* budget = std::getenv("SOTC_STAGING_CACHE_MB")) {
        staging_budget = std::min<u64>(std::strtoull(budget, nullptr, 10), 16384) * 1_MB;
    }
    if (const char* burst = std::getenv("SOTC_STAGING_BURST_MB")) {
        burst_budget = std::min<u64>(std::strtoull(burst, nullptr, 10), 16384) * 1_MB;
    }
    Ring& ring = rings[u32(MemoryType::HostUncached)];
    for (u64 i = 0; i < PREWARM_BLOCKS; ++i) {
        auto& block = ring.blocks.emplace_back(Block{
            .buffer = std::make_unique<VideoCore::StreamBuffer>(
                device, scheduler, MemoryType::HostUncached, BLOCK_SIZE),
            .last_used_frame = frame,
        });
        if (!block.buffer->mapped_data.empty()) {
            std::memset(block.buffer->mapped_data.data(), 0, block.buffer->mapped_data.size());
        }
    }
}

StagingBufferPool::~StagingBufferPool() = default;

StagingBufferRef StagingBufferPool::Request(u64 size, MemoryType type, u64 alignment,
                                            bool deferred) {
    Ring& ring = rings[u32(type)];
    if (deferred || size > BLOCK_SIZE) {
        return RequestLarge(size, type, deferred);
    }
    return RequestFromRing(ring, size, alignment, type);
}

StagingBufferRef StagingBufferPool::RequestFromRing(Ring& ring, u64 size, u64 alignment,
                                                    MemoryType type) {
    Block* best{};
    u64 best_offset{};
    for (size_t i = 0; i < ring.blocks.size(); ++i) {
        const size_t index = (ring.current + i) % ring.blocks.size();
        Block* block = &ring.blocks[index];
        if (const auto offset = block->buffer->Reserve(size, alignment, false)) {
            ring.current = index;
            best = block;
            best_offset = *offset;
            break;
        }
    }

    if (!best) {
        best = &ring.blocks.emplace_back(Block{
            .buffer =
                std::make_unique<VideoCore::StreamBuffer>(device, scheduler, type, BLOCK_SIZE),
            .last_used_frame = frame,
        });
        ring.current = ring.blocks.size() - 1;
        Notify(*best->buffer, true);
        TrackAllocation(best->buffer->SizeBytes());
        best_offset = *best->buffer->Reserve(size, alignment, false);
    }

    auto& buffer = *best->buffer;
    best->last_used_frame = frame;

    StagingBufferRef ref{
        .buffer = &buffer,
        .offset = best_offset,
        .size = size,
        .type = type,
    };
    if (!buffer.mapped_data.empty()) {
        ref.mapped = buffer.mapped_data.data() + best_offset;
    }
    return ref;
}

StagingBufferRef StagingBufferPool::RequestLarge(u64 size, MemoryType type, bool deferred) {
    auto& cache = large_caches[u32(type)];
    const u64 max_size = std::max(size + size / 4, RoundAllocationSize(size));

    LargeBuffer* best{};
    for (LargeBuffer& entry : cache) {
        const u64 entry_size = entry.buffer->SizeBytes();
        if (entry.held || entry_size < size || entry_size > max_size ||
            !scheduler.IsFree(entry.tick)) {
            continue;
        }
        if (!best || entry_size < best->buffer->SizeBytes()) {
            best = &entry;
        }
    }

    if (!best) {
        best = &cache.emplace_back(LargeBuffer{
            .buffer = std::make_unique<VideoCore::Buffer>(device, type, 0, RoundAllocationSize(size),
                                                          "StagingBufferPool:Dedicated"),
            .tick = 0,
            .last_used_frame = frame,
            .held = false,
        });
        Notify(*best->buffer, true);
        TrackAllocation(best->buffer->SizeBytes());
    }

    best->tick = scheduler.CurrentTick();
    best->last_used_frame = frame;
    best->held = deferred;

    VideoCore::Buffer& buffer = *best->buffer;
    StagingBufferRef ref{
        .buffer = &buffer,
        .offset = 0,
        .size = size,
        .type = type,
    };
    if (!buffer.mapped_data.empty()) {
        ref.mapped = buffer.mapped_data.data();
    }
    return ref;
}

void StagingBufferPool::TrackAllocation(u64 size) {
    if (!burst_budget) {
        return;
    }
    const u64 tick = scheduler.CurrentTick();
    // Reset only after the GPU has completed the last tracked allocation tick;
    // async SubmitExecution flushes advance CurrentTick without retiring buffers.
    if (burst_bytes != 0 && scheduler.IsFree(burst_tick)) {
        burst_bytes = 0;
    }
    burst_tick = tick;
    burst_bytes += size;
}

void StagingBufferPool::DrainAllocationBurst() {
    if (!burst_budget || burst_bytes < burst_budget) {
        return;
    }
    if (scheduler.IsFree(burst_tick)) {
        burst_bytes = 0;
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    static const bool memory_probe = std::getenv("SOTC_PROBE_MEMORY") != nullptr;
    if (memory_probe) {
        const auto staging = BackingBytes();
        std::printf("Scene capture: memory phase=staging-drain metal_allocated_mib=%llu "
                    "staging_mib=%llu,%llu,%llu\n",
                    static_cast<unsigned long long>(device.AllocatedSize() / 1_MB),
                    static_cast<unsigned long long>(staging[0] / 1_MB),
                    static_cast<unsigned long long>(staging[1] / 1_MB),
                    static_cast<unsigned long long>(staging[2] / 1_MB));
    }
    scheduler.Finish();
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count();
    std::printf("Scene capture: staging submitted after %llu MiB grew without GPU drain, wait=%lld us\n",
                static_cast<unsigned long long>(burst_bytes / 1_MB),
                static_cast<long long>(elapsed));
    burst_bytes = 0;
    for (size_t i = 0; i < NUM_TYPES; ++i) {
        if (u64 excess = ExcessBytes(i)) {
            TrimLarge(large_caches[i], excess, true);
            TrimRing(rings[i], excess, true);
        }
    }
}

void StagingBufferPool::FreeDeferred(const StagingBufferRef& ref) {
    auto& cache = large_caches[u32(ref.type)];
    const auto it = std::ranges::find_if(
        cache, [&](const LargeBuffer& entry) { return entry.buffer.get() == ref.buffer; });
    ASSERT_MSG(it != cache.end() && it->held, "FreeDeferred on an allocation that is not held");
    it->held = false;
    it->tick = scheduler.CurrentTick();
    it->last_used_frame = frame;
}

u64 StagingBufferPool::ExcessBytes(size_t type_index) const {
    if (!staging_budget) {
        return 0;
    }
    u64 bytes = rings[type_index].blocks.size() * BLOCK_SIZE;
    for (const auto& entry : large_caches[type_index]) {
        bytes += entry.buffer->SizeBytes();
    }
    return bytes > staging_budget ? bytes - staging_budget : 0;
}

void StagingBufferPool::TickFrame() {
    ++frame;
    for (size_t i = 0; i < NUM_TYPES; ++i) {
        u64 excess = ExcessBytes(i);
        TrimLarge(large_caches[i], excess);
        TrimRing(rings[i], excess);
    }
    PublishStats();
}

void StagingBufferPool::TrimRing(Ring& ring, u64& excess, bool immediate) {
    auto& blocks = ring.blocks;
    for (size_t i = blocks.size(); i-- > 0;) {
        if (immediate && excess == 0) {
            break;
        }
        const Block& block = blocks[i];
        const u64 min_age = immediate ? 0 : (excess ? 2 : RING_IDLE_FRAMES);
        if ((!excess && blocks.size() <= keep_blocks) || frame - block.last_used_frame < min_age ||
            !scheduler.IsFree(block.buffer->LastTick())) {
            continue;
        }
        excess -= std::min<u64>(excess, block.buffer->SizeBytes());
        Notify(*block.buffer, false);
        blocks.erase(blocks.begin() + i);
        if (i < ring.current) {
            --ring.current;
        } else if (i == ring.current) {
            ring.current = 0;
        }
    }
    if (ring.current >= blocks.size()) {
        ring.current = 0;
    }
}

void StagingBufferPool::TrimLarge(std::vector<LargeBuffer>& cache, u64& excess, bool immediate) {
    std::erase_if(cache, [this, &excess, immediate](const LargeBuffer& entry) {
        // A pressure drain trims to the budget. Keep any remaining warm allocations reusable.
        if (immediate && excess == 0) {
            return false;
        }
        const u64 min_age = immediate ? 0 : (excess ? 2 : LARGE_IDLE_FRAMES);
        const bool idle = !entry.held && frame - entry.last_used_frame >= min_age &&
                          scheduler.IsFree(entry.tick);
        if (idle) {
            excess -= std::min<u64>(excess, entry.buffer->SizeBytes());
            Notify(*entry.buffer, false);
        }
        return idle;
    });
}

std::array<u64, 3> StagingBufferPool::BackingBytes() const {
    std::array<u64, NUM_TYPES> totals{};
    for (size_t i = 0; i < NUM_TYPES; ++i) {
        for (const Block& block : rings[i].blocks) {
            totals[i] += block.buffer->SizeBytes();
        }
        for (const LargeBuffer& entry : large_caches[i]) {
            totals[i] += entry.buffer->SizeBytes();
        }
    }
    return totals;
}

void StagingBufferPool::PublishStats() const {
    using namespace Core::Devtools::Widget;
    // bbport: BB_FRAME_STATS: bytes per memory type, now and peak (the GPU memory detail line).
    if (BbStats::enabled) {
        const auto totals = BackingBytes();
        for (size_t i = 0; i < NUM_TYPES; ++i) {
            const u64 bytes = totals[i];
            BbStats::staging_bytes[i].store(bytes, std::memory_order_relaxed);
            if (bytes > BbStats::staging_peak[i].load(std::memory_order_relaxed)) {
                BbStats::staging_peak[i].store(bytes, std::memory_order_relaxed);
            }
        }
    }
    if (!GpuMemoryViewer::IsEnabled()) {
        return;
    }
    static constexpr std::array<const char*, NUM_TYPES> names = {"DeviceLocal", "HostUncached",
                                                                 "HostCached"};
    GpuMemoryGroup group{.name = "Staging"};
    for (size_t i = 0; i < NUM_TYPES; ++i) {
        u64 bytes = 0;
        for (const Block& block : rings[i].blocks) {
            bytes += block.buffer->SizeBytes();
        }
        for (const LargeBuffer& entry : large_caches[i]) {
            bytes += entry.buffer->SizeBytes();
        }
        if (bytes != 0) {
            group.rows.push_back({.name = names[i], .bytes = bytes});
        }
    }
    GpuMemoryViewer::Publish(std::move(group));
}

} // namespace Vulkan
