// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>

#include "bbport_arena_runs.h"
#include "bbport_copy.h"

#include <array>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <span>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/interval_set.h"
#include "common/types.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/buffer_copy.h"
#include "video_core/buffer_cache/chunk_table.h"
#include "video_core/buffer_cache/fault_manager.h"
#include "video_core/buffer_cache/range_set.h"

namespace AmdGpu {
struct Liverpool;
}

namespace Core {
class MemoryManager;
}

namespace Metal {
class Device;
}

namespace Vulkan {
class Runtime;
class Scheduler;
class StagingBufferPool;
} // namespace Vulkan

namespace VideoCore {

class RegionManager;
class TextureCache;
class MemoryTracker;
class PageManager;

class BufferCache {
    static constexpr u64 ADDRESS_SPACE_BITS = 40;
    static constexpr u64 ARENA_PAGE_BITS = 32;
    static constexpr u64 ARENA_PAGE_SIZE = u64{1} << ARENA_PAGE_BITS;
    static constexpr u64 NUM_ARENA_PAGES = u64{1} << (ADDRESS_SPACE_BITS - ARENA_PAGE_BITS);
    /// Granularity of the page table (what MoltenVK's sparse alignment gave: 16 KiB, shift 14).
    static constexpr u64 MIN_BLOCK_SIZE = 16_KB;
    static constexpr u64 MacArenaBase = 0x7000000000; ///< runtime_memory.c USER_MIN (macOS)
    u64 mac_arena_end = 0; ///< end of the arena (smaller where Metal buffers are limited)
    /// Highest arena offset requested so far, in 256 MiB steps (logged when it grows: how big
    /// the arena needs to be; it is committed in full, ~1 GB of memory per GiB).
    std::atomic<u64> arena_high_steps{0};

public:
    /// Read-only bindings up to this size are copied into a stream buffer (bbport: public for
    /// the draw pipeline's constant ring).
    static constexpr u64 STREAM_THRESHOLD = 16_KB;

    explicit BufferCache(Metal::Device& device, Vulkan::Scheduler& scheduler,
                         Vulkan::Runtime& runtime, AmdGpu::Liverpool* liverpool,
                         TextureCache& texture_cache, PageManager& tracker);
    ~BufferCache();

    /// Sets callback to drain the two-stage draw pipe before GPU-synchronized readbacks.
    void SetDrainDrawPipe(std::function<void()> fn) {
        drain_draw_pipe = std::move(fn);
    }

    /// Returns a pointer to GDS device local buffer.
    [[nodiscard]] const Buffer* GetGdsBuffer() const noexcept {
        return &gds_buffer;
    }

    /// Retrieves the device local DBA page table buffer.
    /// bbport: null unless BB_DIRECT_MEMORY_ACCESS=1 (no shader reads it otherwise).
    [[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept {
        return bda_pagetable_buffer.get();
    }

    /// bbport: the buffers holding guest memory (chunks), for the ordering of address-reached
    /// reads.
    [[nodiscard]] std::span<const ChunkTable::Chunk> GetChunks() const noexcept {
        return chunks.Chunks();
    }

    /// Retrieves the fault buffer.
    /// bbport: null unless BB_DIRECT_MEMORY_ACCESS=1, like the page table.
    [[nodiscard]] Buffer* GetFaultBuffer() noexcept {
        return fault_manager ? fault_manager->GetFaultBuffer() : nullptr;
    }

    /// Retrieves the stream buffer.
    StreamBuffer& GetStreamBuffer() noexcept {
        return stream_buffer;
    }

    [[nodiscard]] const Buffer* StreamBufferPtr() const noexcept {
        return &stream_buffer;
    }

    [[nodiscard]] const Buffer* WriteSinkPtr() const noexcept {
        return &write_sink;
    }

    [[nodiscard]] u64 ArenasGeneration() const noexcept {
        return arenas.size();
    }

    [[nodiscard]] const RegionManager* RegionManagerFor(VAddr addr, u64 size) const noexcept;
    [[nodiscard]] static u64 RegionCpuDirtyEpoch(const RegionManager* mgr) noexcept;
    [[nodiscard]] static u64 RegionCpuDirtySubEpoch(const RegionManager* mgr, VAddr addr,
                                                    u64 size) noexcept;
    [[nodiscard]] u64 RangeCpuDirtyEpoch(VAddr addr, u64 size) const noexcept;
    [[nodiscard]] bool TexelBufferPlainMiss(VAddr addr, u32 size) const noexcept;
    [[nodiscard]] bool CoversInArena(VAddr addr, u64 size, const Buffer* buf) const noexcept {
        return buf && buf != &stream_buffer && buf != &write_sink && size > 0 &&
               FindChunk(addr, size) == buf;
    }

    /// Returns the page table granularity (log2 of the block size).
    u32 GetSparsePageShift() const noexcept {
        return block_shift;
    }

    /// Invalidates any buffer in the logical page range.
    void InvalidateMemory(VAddr device_addr, u64 size, bool assume_locks = false);

    /// bbport: a guest write fault at `device_addr` was handled; unprotect its neighbourhood.
    void ExtendWriteFault(VAddr device_addr);

    /// Flushes any GPU modified buffer in the logical page range back to CPU memory.
    void ReadMemory(VAddr device_addr, u64 size, bool is_write = false, bool assume_locks = false);

    /// Finds a buffer for the specified region.
    /// bbport: `note_use` = false leaves marking the range used in this submission (upload
    /// hoisting) to the caller, which may first want to hoist a copy of it. `caller`: who asks,
    /// for the GPU runs telemetry (bbport_arena_runs.h).
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainBuffer(
        VAddr device_addr, u32 size, bool is_written, bool is_texel_buffer = false,
        bool note_use = true, BbArenaRuns::Caller caller = BbArenaRuns::Caller::Bind);

    /// Metal's indexed draw path truncates offsets above 4 GiB on M2 (observed).
    /// Rebase those ranges into fence-managed staging; preserve GPU-written indices.
    /// bbport: only for an arena without CPU contents; otherwise the encoder draws through a
    /// window of the arena (Metal::LowOffset) and the arena range is returned.
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainIndexBuffer(VAddr device_addr, u32 size);

    /// bbport: indirect draw and dispatch arguments for Metal's indirectBufferOffset, 32-bit like
    /// the index offset (the same copies as ObtainIndexBuffer past 4 GiB). Only for arguments
    /// Metal reads at that offset: records behind a GPU count are read by a kernel at any offset.
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainDrawArgumentBuffer(VAddr device_addr,
                                                                         u32 size);

    /// Attempts to obtain a buffer without modifying the cache contents.
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainBufferForImage(VAddr device_addr, u32 size);

    /// Return true when a region is modified from the CPU
    [[nodiscard]] bool IsRegionCpuModified(VAddr addr, size_t size);
    [[nodiscard]] bool IsRegionCpuModifiedSafe(VAddr addr, size_t size);

    /// Return true when a region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(VAddr addr, size_t size);
    /// Replaces an entire GPU-produced range from the command processor. Other dirty data
    /// on the same tracking pages would be lost, so such ranges stay on the normal GPU path.
    [[nodiscard]] bool TryReplaceFromCpu(VAddr address, const void* data, u64 size);
    /// Writes CPU-produced bytes cleanly into both guest backing and GPU storage without
    /// discarding GPU-modified neighbors on shared tracking pages.
    [[nodiscard]] bool TryFillThroughFromCpu(VAddr address, const void* data, u64 size,
                                             u32 fill_word, bool uniform_word);
    /// Records the active GPU shader/caller tag for readback writer attribution stats.
    static void SetCurrentWriteTag(u64 tag) noexcept;
    [[nodiscard]] static u64 GetLastWriteTag(VAddr device_addr, u64 size = 1) noexcept;
    [[nodiscard]] u64 GetGpuWriteTick(VAddr device_addr, u64 size) const noexcept;
    [[nodiscard]] bool IsGpuWriteFinished(VAddr device_addr, u64 size) const noexcept;
    /// Copies any completed GPU-modified sub-intervals of [address, address + size) from the
    /// Metal host view into `out`, returning false if any overlapping GPU write is still in flight.
    [[nodiscard]] bool TryCopyFinishedGpuSubranges(VAddr address, u8* out, u64 size) const;
    /// Records an impending tiny 1:1 GPU copy (dst <- src) where src was already written in an
    /// earlier submitted command buffer (src_tick < current_tick), so readback faults on dst can
    /// read finished src bytes directly instead of waiting for the end-of-frame copy tick.
    void RegisterDeferredAliasCopy(VAddr dst, VAddr src, u32 size, u64 src_tick);
    // Debug capture of existing GPU storage. No upload, download, or residency change.
    const Buffer* InspectGpuBacking(VAddr address, u32 size, bool& pending_write) const {
        pending_write = gpu_modified_ranges.Intersects(address, size);
        return FindChunk(address, size);
    }
    bool GpuWriteCovers(VAddr address, u32 size) const {
        return gpu_modified_ranges.Contains(address, size);
    }
    [[nodiscard]] bool HasPendingGpuWrite(VAddr address, u64 size) const {
        return gpu_modified_ranges.Intersects(address, size);
    }



    /// Processes the fault buffer.
    void ProcessFaultBuffer();

    /// Synchronizes all buffers needed for DMA.
    void SynchronizeDmaBuffers();

private:
    /// bbport: the buffer holding [device_addr, device_addr + size) (a chunk); stops the game when
    /// none does.
    const Buffer* GetChunk(VAddr device_addr, u64 size);

    /// bbport: the chunk holding [device_addr, device_addr + size), or null (GetChunk stops the
    /// game instead). For paths that can decline: read-backs, size-0 requests.
    const Buffer* FindChunk(VAddr device_addr, u64 size) const;

    /// bbport: creates a buffer holding guest memory [start, start + bytes) and `guard` bytes past
    /// it, sets it up for the GPU (resident, upload hoisting, ordering, declared on encoders) and
    /// publishes it as a chunk of [start, start + bytes).
    const Buffer* SetUpChunk(VAddr start, u64 bytes, const std::string& name, u64 guard = 0);

    /// bbport: span and runs layouts: creates the chunks the game's GPU runs (BbArenaRuns) still
    /// lack. On the GPU command thread (a queued command: the draw pipe is drained), or at start.
    void MaterializeRuns();
    void MaterializeRange(VAddr start, VAddr end);
    static void OnRunsChanged(void* self);

    /// bbport: span and runs layouts: a request no chunk holds (none seen in play; counted and
    /// logged). Read: a copy of the guest bytes. Written: a scratch range (the PS4's GPU cannot
    /// write memory it has not mapped for it either). Starting in a chunk and ending in its guard:
    /// the chunk (the guard takes the rest).
    std::pair<const Buffer*, u64> ObtainMiss(VAddr device_addr, u32 size, bool is_written,
                                             bool is_texel_buffer, bool note_use);

    /// bbport: guest bytes copied into staging (texture uploads, misses).
    std::pair<const Buffer*, u64> StagingCopy(VAddr device_addr, u32 size);

    /// bbport: span and runs layouts: every 10 s, Metal errors or bytes written into a guard make
    /// the next launch use the previous layout (the fallback file in the user folder).
    void MonitorLayout(std::stop_token stop);
    void WriteLayoutFallback(const std::string& reason);

    /// bbport: a range for Metal's 32-bit index and indirect offsets: the arena's when it ends
    /// within the limit, else a copy (`caller`: Index or Indirect, for the counters).
    std::pair<const Buffer*, u64> LowOffsetRange(VAddr device_addr, u32 size,
                                                 BbArenaRuns::Caller caller);

    struct WriteTickTable {
        static constexpr u64 SubBits = 5;     // 32-byte granularity for sub-4KiB writes
        static constexpr u64 PageBits = 12;   // 4 KiB page
        static constexpr u64 RegionBits = 22; // 4 MiB region
        static constexpr u64 SubsPerPage = u64{1} << (PageBits - SubBits);
        static constexpr u64 PagesPerRegion = u64{1} << (RegionBits - PageBits);
        static constexpr u64 NumRegions = u64{1} << (ADDRESS_SPACE_BITS - RegionBits);
        struct SubPage {
            std::atomic<u64> max_tick{0};
            std::array<std::atomic<u64>, SubsPerPage> sub_ticks{};
        };
        struct Region {
            std::atomic<u64> whole_tick{0};
            std::array<std::atomic<u64>, PagesPerRegion> page_ticks{};
            std::array<std::atomic<SubPage*>, PagesPerRegion> sub_pages{};
        };

        WriteTickTable() : regions{std::make_unique<std::atomic<Region*>[]>(NumRegions)} {}

        static void StoreMax(std::atomic<u64>& dst, u64 tick) noexcept {
            u64 cur = dst.load(std::memory_order_relaxed);
            while (cur < tick &&
                   !dst.compare_exchange_weak(cur, tick, std::memory_order_release,
                                              std::memory_order_relaxed)) {}
        }

        void Mark(VAddr addr, u64 size, u64 tick) {
            if (!size || !tick) {
                return;
            }
            const VAddr end_addr = addr + size;
            const VAddr start_page = addr >> PageBits;
            const VAddr end_page = (end_addr + (1ULL << PageBits) - 1) >> PageBits;
            for (VAddr p = start_page; p < end_page;) {
                const u64 region_idx = p >> (RegionBits - PageBits);
                if (region_idx >= NumRegions) {
                    break;
                }
                const VAddr region_end =
                    std::min<VAddr>(end_page, (region_idx + 1) << (RegionBits - PageBits));
                Region* r = regions[region_idx].load(std::memory_order_acquire);
                if (!r) {
                    std::scoped_lock lk{mutex};
                    r = regions[region_idx].load(std::memory_order_relaxed);
                    if (!r) {
                        pool.push_back(std::make_unique<Region>());
                        r = pool.back().get();
                        regions[region_idx].store(r, std::memory_order_release);
                    }
                }
                if (r->whole_tick.load(std::memory_order_relaxed) >= tick) {
                    p = region_end;
                    continue;
                }
                const u64 local_start = p & (PagesPerRegion - 1);
                const u64 local_end = local_start + (region_end - p);
                const bool covers_region =
                    local_start == 0 && local_end == PagesPerRegion &&
                    addr <= (p << PageBits) && end_addr >= (region_end << PageBits);
                if (covers_region) {
                    StoreMax(r->whole_tick, tick);
                } else {
                    for (u64 lp = local_start; lp < local_end; ++lp) {
                        const VAddr page_lo = (p + (lp - local_start)) << PageBits;
                        const VAddr page_hi = page_lo + (u64{1} << PageBits);
                        const VAddr lo = std::max(addr, page_lo);
                        const VAddr hi = std::min(end_addr, page_hi);
                        if ((lo == page_lo && hi == page_hi) || (hi - lo) > 256) {
                            StoreMax(r->page_ticks[lp], tick);
                        } else if (r->page_ticks[lp].load(std::memory_order_relaxed) < tick) {
                            SubPage* sp = r->sub_pages[lp].load(std::memory_order_acquire);
                            if (!sp) {
                                std::scoped_lock lk{mutex};
                                sp = r->sub_pages[lp].load(std::memory_order_relaxed);
                                if (!sp) {
                                    sub_pool.push_back(std::make_unique<SubPage>());
                                    sp = sub_pool.back().get();
                                    r->sub_pages[lp].store(sp, std::memory_order_release);
                                }
                            }
                            StoreMax(sp->max_tick, tick);
                            const u64 s0 = (lo - page_lo) >> SubBits;
                            const u64 s1 = (hi - page_lo + (1ULL << SubBits) - 1) >> SubBits;
                            for (u64 s = s0; s < s1; ++s) {
                                StoreMax(sp->sub_ticks[s], tick);
                            }
                        }
                    }
                }
                p = region_end;
            }
        }

        [[nodiscard]] u64 GetMax(VAddr addr, u64 size) const noexcept {
            if (!size) {
                return 0;
            }
            u64 max_tick = 0;
            const VAddr end_addr = addr + size;
            const VAddr start_page = addr >> PageBits;
            const VAddr end_page = (end_addr + (1ULL << PageBits) - 1) >> PageBits;
            for (VAddr p = start_page; p < end_page;) {
                const u64 region_idx = p >> (RegionBits - PageBits);
                if (region_idx >= NumRegions) {
                    return 0;
                }
                const VAddr region_end =
                    std::min<VAddr>(end_page, (region_idx + 1) << (RegionBits - PageBits));
                const Region* r = regions[region_idx].load(std::memory_order_acquire);
                if (r) {
                    max_tick = std::max(max_tick, r->whole_tick.load(std::memory_order_acquire));
                    const u64 local_start = p & (PagesPerRegion - 1);
                    const u64 local_end = local_start + (region_end - p);
                    for (u64 lp = local_start; lp < local_end; ++lp) {
                        max_tick =
                            std::max(max_tick, r->page_ticks[lp].load(std::memory_order_acquire));
                        const SubPage* sp = r->sub_pages[lp].load(std::memory_order_acquire);
                        if (sp) {
                            const u64 sp_max = sp->max_tick.load(std::memory_order_acquire);
                            if (sp_max > max_tick) {
                                const VAddr page_lo = (p + (lp - local_start)) << PageBits;
                                const VAddr page_hi = page_lo + (u64{1} << PageBits);
                                const VAddr lo = std::max(addr, page_lo);
                                const VAddr hi = std::min(end_addr, page_hi);
                                if (lo == page_lo && hi == page_hi) {
                                    max_tick = sp_max;
                                } else {
                                    const u64 s0 = (lo - page_lo) >> SubBits;
                                    const u64 s1 =
                                        (hi - page_lo + (1ULL << SubBits) - 1) >> SubBits;
                                    for (u64 s = s0; s < s1; ++s) {
                                        max_tick = std::max(
                                            max_tick,
                                            sp->sub_ticks[s].load(std::memory_order_acquire));
                                    }
                                }
                            }
                        }
                    }
                }
                p = region_end;
            }
            return max_tick;
        }

        std::unique_ptr<std::atomic<Region*>[]> regions;
        std::mutex mutex;
        std::deque<std::unique_ptr<Region>> pool;
        std::deque<std::unique_ptr<SubPage>> sub_pool;
    };

    void RecordGpuWrite(VAddr device_addr, u64 size);
    [[nodiscard]] u64 GetMaxGpuWriteTick(VAddr device_addr, u64 size) const noexcept;
    [[nodiscard]] static u64 ReadbackWindowBytes() noexcept;
    bool TryReadMemoryAsyncDirect(VAddr device_addr, u64 size, bool is_write);
    void CopyReadyHostPages(const Buffer* arena, const u8* direct_host, VAddr window_start,
                            VAddr window_end, VAddr fault_lo, VAddr fault_hi, u64 max_ready_tick,
                            u64 current_tick, u64& copied_bytes, u64& span_count,
                            const u64* speculative_generation = nullptr);
    struct RecentReadFault {
        VAddr page{};
        u64 frame{};
        u64 generation{};
    };
    std::array<RecentReadFault, 8> recent_read_faults{};
    void NoteRecentReadFault(VAddr page, u64 generation);
    void PrefetchRecentReadFaults(const Buffer* arena, const u8* direct_host, VAddr window_start,
                                  VAddr window_end, u64 wait_tick);
    void NoteFastReadbackStat(bool is_write, bool case_free, bool case_flush, u64 spans,
                              u64 bytes, double wait_ms, VAddr device_addr);

    void EnsureResident(const Buffer* arena, u64 first_block, u64 last_block);

    void DownloadMemory(const Buffer* arena, VAddr device_addr, u64 size, bool is_write,
                        bool inline_request);

    bool SynchronizeMemory(const Buffer* arena, VAddr device_addr, u32 size, bool is_written,
                           bool is_texel_buffer);

    /// bbport: batched small copies on the copy threads (BbCopy::QueueCopy).
    static void RunGuestCopy(const BbCopy::Item& item);
    void SmallGuestCopy(const BbCopy::Item& item);

    const Buffer* UploadCopies(const Buffer* arena, std::span<BufferCopy> copies,
                               size_t total_size_bytes);

    bool SynchronizeMemoryFromImage(const Buffer* arena, VAddr device_addr, u32 size);

    Metal::Device& device;
    Vulkan::Scheduler& scheduler;
    // bbport: texel buffer ranges known not to alias an image, per image registry generation.
    struct SyncMemoEntry {
        VAddr addr{};
        u32 size{};
        u8 is_written{};
        u8 valid{};
        const RegionManager* mgr{};
        u64 cpu_epoch{};
        u64 gpu_unmark_epoch{};
        u64 last_use{};
    };
    static constexpr size_t SyncMemoSize = 16384;
    std::array<SyncMemoEntry, SyncMemoSize> sync_memo{};
    u64 sync_memo_use{};

    struct GpuWriteMemoEntry {
        VAddr addr{};
        u64 size{};
        u64 tick{};
        u64 gen{};
    };
    static constexpr size_t GpuWriteMemoSize = 256;
    std::array<GpuWriteMemoEntry, GpuWriteMemoSize> gpu_write_memo{};
    u64 gpu_write_memo_gen{1};

    struct ImageMiss {
        VAddr address = 0;
        u32 size = 0;
        u64 generation = ~0ULL;
    };
    std::array<ImageMiss, 1024> image_miss_cache{};
    Vulkan::Runtime& runtime;
    Vulkan::StagingBufferPool& staging_pool;
    AmdGpu::Liverpool* liverpool;
    Core::MemoryManager* memory;
    TextureCache& texture_cache;
    std::unique_ptr<MemoryTracker> memory_tracker;

    StreamBuffer stream_buffer;
    Buffer gds_buffer;
    RangeSet gpu_modified_ranges;

    std::unique_ptr<FaultManager> fault_manager;
    std::unique_ptr<Buffer> bda_pagetable_buffer;
    /// bbport: bound for size-0 requests no chunk covers (they stopped the game in GetChunk);
    /// nothing reads it.
    Buffer write_sink;

    /// bbport: the chunks' buffers (a deque: their addresses stay put) and their lookup table.
    std::deque<Buffer> arenas;
    ChunkTable chunks;

    /// bbport: how guest memory is laid out in GPU buffers (BB_ARENA_LAYOUT).
    enum class Layout : u8 { Legacy, Span, Runs };
    Layout layout = Layout::Legacy;
    bool demand_backing{}; // Explicitly bound resources only, direct GPU addressing is disabled.
    u64 legacy_bytes = 0; ///< the legacy arena's length: the cap on all chunks
    u64 guard_bytes = 0;  ///< past each chunk (span, runs)
    std::atomic<u64> chunk_bytes{0};
    std::mutex materialize_mutex;
    bool reported_run_budget{}; // protected by materialize_mutex
    std::atomic<u64> misses{0};
    std::jthread layout_monitor;

    /// Blocks whose page table entries are filled (the arena itself is fully backed).
    IntervalList<Interval> resident_ranges;

    u32 block_size{};
    u32 block_shift{};
    u32 blocks_per_arena_page{};
    u32 blocks_per_arena_page_shift{};

    std::function<void()> drain_draw_pipe;
    WriteTickTable write_ticks;

    struct DeferredAliasCopy {
        VAddr dst{};
        VAddr src{};
        u32 size{};
        u64 src_tick{};
        u64 dst_tick{};
    };
    std::array<DeferredAliasCopy, 8> deferred_alias_copies{};
    u32 deferred_alias_count = 0;
    void ClearAliasCopiesOverlapping(VAddr addr, u64 size) noexcept;
};

} // namespace VideoCore
