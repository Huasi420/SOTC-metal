// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <array>
#include <map>
#include <unordered_map>
#include <algorithm>
#include <bit>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <magic_enum/magic_enum.hpp>
#ifdef __APPLE__
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include "../../../../host/guest_alias.h"
#endif
#include "bbport_arena_runs.h"
#include "bbport_copy.h"
#include "bbport_toggles.h"
#include "sotc_stage_profile.h"
#include "common/alignment.h"
#include "common/path_util.h"
#include "common/thread.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/buffer_cache/memory_tracker.h"
#include "video_core/renderer_metal/mtl_buffer.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_encoder.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/texture_cache/texture_cache.h"

namespace VideoCore {

// bbport: which build wrote a layout fallback: this library's size and modification time
// (a new app version or rebuild has another).
static std::string LayoutBuildStamp() {
    Dl_info info{};
    struct stat st{};
    if (!dladdr(reinterpret_cast<const void*>(&LayoutBuildStamp), &info) || !info.dli_fname ||
        stat(info.dli_fname, &st) != 0) {
        return "unknown";
    }
    return fmt::format("build {} {}", static_cast<long long>(st.st_size),
                       static_cast<long long>(st.st_mtime));
}

static constexpr size_t GDS_BUFFER_SIZE = 64_KB;
static constexpr size_t STREAM_BUFFER_SIZE = 128_MB;

BufferCache::BufferCache(Metal::Device& device_, Vulkan::Scheduler& scheduler_,
                         Vulkan::Runtime& runtime_, AmdGpu::Liverpool* liverpool_,
                         TextureCache& texture_cache_, PageManager& tracker)
    : device{device_}, scheduler{scheduler_}, runtime{runtime_},
      staging_pool{runtime_.GetStagingPool()}, liverpool{liverpool_},
      memory{Core::Memory::Instance()}, texture_cache{texture_cache_},
      memory_tracker{std::make_unique<MemoryTracker>(tracker)},
      stream_buffer{device, scheduler, MemoryType::Stream, STREAM_BUFFER_SIZE},
      gds_buffer{device, MemoryType::Stream, 0, GDS_BUFFER_SIZE, "GDS Buffer"},
      write_sink{device, MemoryType::DeviceLocal, 0, 64_KB, "Write Sink"} {
    // bbport: one fully backed arena, so the page table granularity is a free choice; 16 KiB is
    // what MoltenVK's sparse alignment gave (the recompiler and the fault shader read it).
    block_size = MIN_BLOCK_SIZE;
    block_shift = std::bit_width(block_size) - 1;
    blocks_per_arena_page = ARENA_PAGE_SIZE / block_size;
    blocks_per_arena_page_shift = ARENA_PAGE_BITS - block_shift;

    // bbport: the page table and the fault buffer serve direct memory access only
    // (BB_DIRECT_MEMORY_ACCESS=1: shaders reach guest memory by address). Without it no shader
    // reads them (CollectShaderInfoPass clears uses_dma, and LoadShaderMeta rejects a cache entry
    // compiled with it on), yet they held 520 MiB of resident memory on every Mac, the page
    // table private and committed in full. They exist only with the flag now; the texture
    // budget keeps counting them (TextureCache::GarbageCollectImages, BbStats::legacy_resident).
    const u64 bda_pagetable_size = (blocks_per_arena_page * NUM_ARENA_PAGES) * sizeof(u64);
    const u64 fault_buffer_size = FaultManager::BufferSize(blocks_per_arena_page * NUM_ARENA_PAGES);
    u64 dma_bytes = 0;
    if (EmulatorSettings.IsDirectMemoryAccessEnabled()) {
        fault_manager = std::make_unique<FaultManager>(device, scheduler, *this, block_shift,
                                                       blocks_per_arena_page * NUM_ARENA_PAGES);
        bda_pagetable_buffer = std::make_unique<Buffer>(device, MemoryType::DeviceLocal, 0,
                                                        bda_pagetable_size, "BDA Page Table Buffer");
        // Its updates and the shaders' reads (direct memory access) are ordered by the Runtime.
        runtime.RegisterOrdered(bda_pagetable_buffer.get(), bda_pagetable_size);
        runtime.FillBuffer(*bda_pagetable_buffer, 0u, bda_pagetable_size, 0u);
        // Shaders reach the page table by address.
        device.MakeResident(bda_pagetable_buffer->Handle());
        dma_bytes = bda_pagetable_size + fault_buffer_size;
    }

    // bbport: Metal has no sparse buffers. One ordinary arena covers the start of the guest
    // GPU range instead (runtime_memory.c places guest memory from USER_MIN = 0x7000000000 on
    // macOS); Metal commits its memory as it is touched.
    // Requests outside it stop in GetChunk (docs/MACOS_BACKLOG.md: per-page arenas).
    // The arena is sized to the guest memory the game can map, not to the Mac: Metal wires the
    // arena's memory for the GPU again and again, and the bigger it is the worse that gets. With
    // 16 GiB on a 36 GB Mac (M5 Max, macOS 27) the wiring never settled (Metal System Trace:
    // 254 GiB wired in 8 s, 224 GiB of it arena pages; 7 FPS); 12 GiB: 60 FPS with ~110 ms
    // stalls; 8 GiB: 60 FPS. Lazy commit (mtl_buffer.mm, BB_ARENA_LAZY) does not change that.
    // On 16 GB Macs 8 GiB was still too much: the GPU process sat at Metal's working-set limit
    // (11.53 of 11.55 GB on an M1 Pro, issue #19) at 4-9 FPS.
    // The game's direct and flexible memory sit together from MacArenaBase (runtime_memory.c):
    // with the retail 5056 MiB of direct memory, every log so far ends its highest mapping at
    // 4.80 GiB. The arena covers direct memory plus 1 GiB (flexible memory, 448 MiB, and room),
    // rounded up to 512 MiB: 6 GiB, or 10 GiB with BB_DMEM_MB=9152 (run.sh's startup patch).
    // Past it the game stops in GetChunk, and "the game reached N GiB" is logged as it grows.
    // BB_ARENA_GIB (at least 4) overrides: smaller arenas for tools that snapshot every buffer
    // (Metal frame capture fails on large ones), larger ones for testing.
    const char* reason = "the game's direct memory plus 1 GiB";
    const u64 wanted_bytes = [&] {
        if (const char* env = std::getenv("BB_ARENA_GIB")) {
            if (const u64 gib = std::strtoull(env, nullptr, 10); gib >= 4) {
                reason = "BB_ARENA_GIB";
                return std::min<u64>(gib, 24) << 30;
            }
        }
        // runtime_memory.c pool_size_bytes(): the same variable, the same bounds.
        u64 dmem_mb = 0;
        if (const char* env = std::getenv("BB_DMEM_MB")) {
            dmem_mb = std::strtoull(env, nullptr, 10);
        }
        if (dmem_mb < 5056 || dmem_mb > 16384) {
            dmem_mb = 5056;
        }
        return Common::AlignUp((dmem_mb << 20) + 1_GB, 512_MB);
    }();
    // One Metal buffer is limited to maxBufferLength, about 60% of the Mac's memory (28 GiB with
    // 48 GB; ~9 GiB with 16 GB). BB_MAX_BUFFER_GIB pretends a lower limit (testing).
    u64 max_buffer = device.GetLimits().max_buffer_length;
    if (const char* env = std::getenv("BB_MAX_BUFFER_GIB")) {
        max_buffer = std::min<u64>(max_buffer, std::strtoull(env, nullptr, 10) << 30);
    }
    const u64 arena_bytes = std::min<u64>(wanted_bytes, max_buffer & ~(256_MB - 1));
    if (arena_bytes < wanted_bytes) {
        reason = "the largest Metal buffer";
    }
    ASSERT_MSG(arena_bytes >= 5_GB,
               "This Mac's GPU allows buffers of {:.1f} GiB; the game needs 5 GiB (a Mac with "
               "at least 16 GB of memory)",
               double(max_buffer) / double(1_GB));
    u64 memsize = 0;
    size_t memsize_size = sizeof memsize;
    if (sysctlbyname("hw.memsize", &memsize, &memsize_size, nullptr, 0) != 0) {
        memsize = 0;
    }
    std::printf("GPU arena: %.1f GiB (%s; the Mac has %.0f GB of memory, its largest Metal buffer "
                "is %.1f GiB)\n",
                double(arena_bytes) / double(1_GB), reason, double(memsize) / 1e9,
                double(max_buffer) / double(1_GB));
    // bbport: the layout of guest memory in GPU buffers. legacy: one arena from MacArenaBase, as
    // above. span: one buffer from the first byte the game maps for the GPU to the last. runs:
    // one buffer per run of memory mapped for the GPU (~3.3 GiB of the arena's 6). The driver
    // wires each buffer by its length (tests/test_arena_accounting.mm), and offsets stay below
    // 4 GiB in a run (no index copies). span and runs follow the game's maps (BbArenaRuns).
    // BB_ARENA_GUARD_MB (64): bytes past each buffer, for shaders reading past a binding (Metal
    // does not bounds-check).
    // Default: runs on Macs with 24 GB or less, or whose Metal working set is 18 GiB or less
    // (iogpu.wired_limit_mb); legacy on the others. On an 18 GB M3 Pro (macOS 27, issue #69) the
    // legacy arena's pinned memory pushed the Mac into swap: 54 FPS falling to 10-20 within a
    // minute; runs held 60 (FINDINGS 2026-10-26). BB_ARENA_LAYOUT=legacy|span|runs chooses.
    legacy_bytes = arena_bytes;
    mac_arena_end = MacArenaBase + arena_bytes;
    const char* layout_name = std::getenv("BB_ARENA_LAYOUT");
    const bool small_mac = (memsize != 0 && memsize <= (24ULL << 30)) ||
                           device.GetLimits().recommended_working_set <= (18ULL << 30);
    const std::string_view wanted_layout = layout_name ? layout_name
                                           : small_mac ? "runs"
                                                       : "legacy";
    layout = wanted_layout == "runs"   ? Layout::Runs
             : wanted_layout == "span" ? Layout::Span
                                       : Layout::Legacy;
    const auto name_of = [](Layout l) {
        return l == Layout::Runs ? "runs" : l == Layout::Span ? "span" : "legacy";
    };
    if (layout != Layout::Legacy) {
        const char* forced = nullptr;
        if (EmulatorSettings.IsDirectMemoryAccessEnabled()) {
            forced = "BB_DIRECT_MEMORY_ACCESS reads any guest memory by address";
        } else if (std::getenv("BB_ARENA_GIB") || std::getenv("BB_ARENA_MIB")) {
            forced = "BB_ARENA_GIB sets the arena";
        }
        // The previous launch's fallback (MonitorLayout): one step back from the layout it names.
        // It holds for this build only: a file another build wrote is removed (an update tries
        // the layout again instead of keeping a small Mac on the legacy arena for good).
        const auto fallback = Common::FS::GetUserPath(Common::FS::PathType::UserDir) /
                              "gpu_memory_layout_fallback";
        std::string failed;
        if (!forced) {
            if (std::FILE* f = std::fopen(fallback.string().c_str(), "r")) {
                char line[512] = {}, stamp[128] = {};
                if (std::fgets(line, sizeof line, f)) {
                    failed = line;
                }
                const bool has_stamp = std::fgets(stamp, sizeof stamp, f) != nullptr;
                std::fclose(f);
                std::string_view written{stamp};
                if (written.ends_with('\n')) {
                    written.remove_suffix(1);
                }
                if (!has_stamp || written != LayoutBuildStamp()) {
                    std::printf("GPU arena: the layout fallback from another build (%s) no longer "
                                "applies\n",
                                failed.empty() ? "empty" : failed.substr(0, failed.find('\n')).c_str());
                    std::remove(fallback.string().c_str());
                    failed.clear();
                }
            }
        }
        if (forced) {
            std::printf("GPU arena: layout legacy, not %s (%s)\n", name_of(layout), forced);
            layout = Layout::Legacy;
        } else if (!failed.empty() && (failed.starts_with("span") ||
                                       (failed.starts_with("runs") && layout == Layout::Runs))) {
            const Layout back = failed.starts_with("span") ? Layout::Legacy : Layout::Span;
            if (!failed.empty() && failed.back() == '\n') {
                failed.pop_back();
            }
            std::printf("GPU arena: layout %s, not %s: the last session had %s (delete %s to try "
                        "it again)\n",
                        name_of(back), name_of(layout), failed.c_str(), fallback.string().c_str());
            layout = back;
        }
    }
    const char* demand = std::getenv("SOTC_METAL_DEMAND_BUFFERS");
    demand_backing = layout == Layout::Runs && demand && std::string_view(demand) == "1";
    if (layout != Layout::Legacy) {
        static const u64 guard_mb = [] {
            const char* env = std::getenv("BB_ARENA_GUARD_MB");
            return env ? std::strtoull(env, nullptr, 10) : 64;
        }();
        guard_bytes = guard_mb << 20;
    }
    // bbport: what this layout makes resident (the driver wires it by its length) and Metal's
    // working set, for the logs of 16 and 24 GB Macs.
    const u64 arena_now = layout == Layout::Legacy ? arena_bytes : 0;
    std::printf("GPU memory at start: %.0f MiB resident (arena %.0f MiB%s, direct memory access "
                "tables %.0f MiB%s); Metal working set %.0f MiB\n",
                double(arena_now + dma_bytes) / double(1_MB), double(arena_now) / double(1_MB),
                layout == Layout::Legacy ? "" : ": guest memory buffers follow the game's GPU maps",
                double(dma_bytes) / double(1_MB),
                dma_bytes ? "" : ", not created: BB_DIRECT_MEMORY_ACCESS is off",
                double(device.GetLimits().recommended_working_set) / double(1_MB));
    BbStats::layout_resident_bytes.store(arena_now + dma_bytes, std::memory_order_relaxed);
    BbStats::legacy_resident_bytes.store(arena_bytes + bda_pagetable_size + fault_buffer_size,
                                         std::memory_order_relaxed);
    BbArenaRuns::SetArena(MacArenaBase, mac_arena_end);
    if (layout == Layout::Legacy) {
        SetUpChunk(MacArenaBase, arena_bytes, "Guest Arena");
        return;
    }
    std::printf("GPU arena: layout %s (%s): buffers for the game's GPU memory as it "
                "is mapped, %llu MiB past each, at most %.1f GiB in all\n",
                name_of(layout), layout_name ? "BB_ARENA_LAYOUT" : "a Mac with 24 GB or less",
                static_cast<unsigned long long>(guard_bytes >> 20),
                double(legacy_bytes) / double(1_GB));
    if (demand_backing) {
        std::printf("GPU arena: demand backing enabled; maps alone allocate no Metal buffers\n");
        return;
    }
    BbArenaRuns::SetListener(&BufferCache::OnRunsChanged, this);
    MaterializeRuns(); // the runs mapped before the renderer started (none yet: the first record)
    layout_monitor = std::jthread{[this](std::stop_token stop) { MonitorLayout(stop); }};
}

const Buffer* BufferCache::SetUpChunk(VAddr start, u64 bytes, const std::string& name,
                                      u64 guard) {
    const auto* buffer = &arenas.emplace_back(device, MemoryType::DeviceLocal, start,
                                              bytes + guard, name, layout != Layout::Legacy);
    ASSERT_MSG(chunks.Add(start, start + bytes, buffer),
               "Guest memory buffer {:#x}+{:#x} overlaps another", start, bytes);
    runtime.RegisterHoistTarget(buffer, bytes + guard);
    // Shaders reach guest memory by address (page table): resident, and declared on every encoder
    // (the declaration survives Submit). BB_ARENA_DECLARE=0 leaves the declaration out (an A/B
    // of its CPU cost per encoder; residency alone may be enough without direct memory access).
    // Direct Metal bindings retain their resources through command completion. No shader
    // addresses these buffers indirectly in demand mode (the constructor excludes BDA).
    if (demand_backing) {
        return buffer;
    }
    device.MakeResident(buffer->Handle());
    static const bool declare = [] {
        const char* env = std::getenv("BB_ARENA_DECLARE");
        const bool on = !env || env[0] != '0';
        if (!on) {
            std::printf("GPU arena: not declared on encoders (BB_ARENA_DECLARE=0)\n");
        }
        return on;
    }();
    if (declare) {
        scheduler.Record(
            [handle = buffer->Handle()](Metal::Encoder& e) { e.DeclareIndirect(handle); });
    }
    return buffer;
}

void BufferCache::OnRunsChanged(void* self) {
    // The ring thread, before it dispatches the record after the maps: the GPU command thread
    // runs this before its next packet (Liverpool::ProcessCommands, the draw pipe drained), so
    // every packet issued after a map finds its chunk.
    auto* cache = static_cast<BufferCache*>(self);
    cache->liverpool->SendCommand<false>([cache] { cache->MaterializeRuns(); });
}

void BufferCache::MaterializeRuns() {
    const auto runs = BbArenaRuns::Runs();
    if (runs.empty()) {
        return;
    }
    std::vector<BbArenaRuns::Range> wanted;
    if (layout == Layout::Span) {
        wanted.push_back({runs.front().start, runs.back().end});
    } else {
        wanted = runs;
    }
    for (const auto& w : wanted) {
        MaterializeRange(w.start, w.end);
    }
}

void BufferCache::MaterializeRange(VAddr start, VAddr limit) {
    std::scoped_lock lock{materialize_mutex};
    bool synced = false;
    for (VAddr p = start; p < limit;) {
        if (const auto* c = chunks.FindContaining(p)) {
            p = c->end;
            continue;
        }
        const auto* next = chunks.NextAfter(p);
        const VAddr end = std::min<VAddr>(limit, next ? next->start : limit);
        const u64 bytes = end - p;
        if (chunk_bytes.load() + bytes + guard_bytes > legacy_bytes) {
            if (!reported_run_budget) {
                reported_run_budget = true;
                std::printf("GPU arena: no buffer for %#llx-%#llx: the %.1f GiB budget would "
                            "be exceeded (further budget misses are silent)\n",
                            static_cast<unsigned long long>(p),
                            static_cast<unsigned long long>(end),
                            double(legacy_bytes) / double(1_GB));
            }
            p = end;
            continue;
        }
        if (!synced) {
            // The recording thread may hold commands that use the registries (ordering,
            // hoisting) a chunk joins: let it finish them first.
            scheduler.SyncRecording();
            synced = true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        SetUpChunk(p, bytes, fmt::format("Guest Memory {:#x}", p), guard_bytes);
        const u64 total = chunk_bytes.fetch_add(bytes + guard_bytes) + bytes + guard_bytes;
        BbStats::layout_resident_bytes.fetch_add(bytes + guard_bytes,
                                                 std::memory_order_relaxed);
        std::printf("GPU arena: buffer %#llx-%#llx, %.3f MiB + %llu MiB guard, in %.1f ms; "
                    "guest memory buffers now %.1f MiB\n",
                    static_cast<unsigned long long>(p), static_cast<unsigned long long>(end),
                    double(bytes) / double(1_MB),
                    static_cast<unsigned long long>(guard_bytes >> 20),
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count(),
                    double(total) / double(1_MB));
        p = end;
    }
}

void BufferCache::WriteLayoutFallback(const std::string& reason) {
    const auto path =
        Common::FS::GetUserPath(Common::FS::PathType::UserDir) / "gpu_memory_layout_fallback";
    if (std::FILE* f = std::fopen(path.string().c_str(), "w")) {
        std::fprintf(f, "%s\n%s\n", reason.c_str(), LayoutBuildStamp().c_str());
        std::fclose(f);
    }
    std::printf("GPU arena: %s; the next launch uses the previous layout (%s)\n", reason.c_str(),
                path.string().c_str());
}

void BufferCache::MonitorLayout(std::stop_token stop) {
    Common::SetCurrentThreadName("bb:GuestLayout");
    const char* name = layout == Layout::Runs ? "runs" : "span";
    std::mutex m;
    std::condition_variable_any cv;
    // Only GPU page faults (an address no resident buffer maps) step back: the one error a
    // layout can cause. Other command buffer errors (out of memory, timeouts) are more likely
    // on the small Macs this layout is for, and stepping back on them kept those Macs slow.
    u64 last_faults = device.PageFaultCount();
    bool guard_logged = false;
    for (u32 round = 0;; ++round) {
        {
            std::unique_lock lock{m};
            cv.wait_for(lock, stop, std::chrono::seconds(10), [] { return false; });
        }
        if (stop.stop_requested()) {
            return;
        }
        const u64 faults = device.PageFaultCount();
        if (faults > last_faults) {
            WriteLayoutFallback(fmt::format("{}: {} GPU page faults", name, faults));
            return;
        }
        last_faults = faults;
        // The guards hold zeros unless something wrote past a run (every 30 s): logged once, as
        // a diagnostic. Writes there are expected (ObtainMiss binds writes ending in a guard,
        // image copies may fill to a buffer's end), so they do not step back. Only the
        // first MiB past each run, and only its pages the process has (mincore): reading the
        // rest gave the process 3 x 64 MiB of zero pages (~170 MiB more footprint).
        if (guard_logged || round % 3 != 2) {
            continue;
        }
        const u64 page = static_cast<u64>(getpagesize());
        for (const auto& c : chunks.Chunks()) {
            const u8* view = c.buffer->buffer.HostView();
            const u64 run = c.end - c.start;
            if (!view || c.buffer->SizeBytes() <= run) {
                continue;
            }
            const u64 scan = std::min<u64>(c.buffer->SizeBytes() - run, 1_MB);
            const u8* guard = view + run;
            std::array<char, 1_MB / 4096> resident{};
            if (mincore(const_cast<u8*>(guard), scan, resident.data()) != 0) {
                continue;
            }
            for (u64 p = 0; p < scan && !guard_logged; p += page) {
                if (!(resident[p / page] & MINCORE_INCORE)) {
                    continue;
                }
                const u64* words = reinterpret_cast<const u64*>(guard + p);
                for (u64 i = 0; i < std::min(page, scan - p) / sizeof(u64); ++i) {
                    if (words[i] != 0) {
                        std::printf("GPU arena: bytes written %llu past the buffer at %#llx (its "
                                    "guard; %s layout kept)\n",
                                    static_cast<unsigned long long>(p + i * sizeof(u64)),
                                    static_cast<unsigned long long>(c.start), name);
                        guard_logged = true;
                        break;
                    }
                }
            }
        }
    }
}

BufferCache::~BufferCache() {
    if (layout != Layout::Legacy) {
        BbArenaRuns::SetListener(nullptr, nullptr);
    }
}

void BufferCache::InvalidateMemory(VAddr device_addr, u64 size, bool assume_locks) {
    memory_tracker->InvalidateRegion(device_addr, size, [this, device_addr, size, assume_locks] {
        ReadMemory(device_addr, size, true, assume_locks);
    });
}

// bbport: the game fills its per-frame buffers (constants, skinning output) sequentially and
// every 4 KiB page cost a protection fault (~110k/s in Hunter's Nightmare, a fifth of each
// render worker's time in the kernel). A fault unprotects the aligned window around it instead;
// pages marked CPU-modified without being written only cost an upload when bound.
// Item: context = BufferCache, source = guest address, destination = host pointer, size,
// extra = the Buffer whose mapping holds the destination (shared storage: nothing to flush).
void BufferCache::RunGuestCopy(const BbCopy::Item& item) {
    auto* cache = static_cast<BufferCache*>(item.context);
    auto* dst = reinterpret_cast<u8*>(item.destination);
    cache->memory->CopySparseMemory(item.source, dst, item.size);
}

// Small guest copies run on the recording thread (it spins for work: no wakeup, and it is
// idle most of the time); PoolSmallCopies (toggle 524288) batches them for the copy threads.
void BufferCache::SmallGuestCopy(const BbCopy::Item& item) {
    if (scheduler.IsRecordingDeferred() && !BbToggle::Disabled(BbToggle::PoolSmallCopies)) {
        scheduler.RecordHostCopy([item] { item.run(item); });
        return;
    }
    BbCopy::QueueCopy(item);
}

void BufferCache::ExtendWriteFault(VAddr device_addr) {
    static const u64 window = [] {
        const char* env = std::getenv("BB_FAULT_WINDOW");
        const u64 kib = env ? std::strtoull(env, nullptr, 10) : 256;
        return std::bit_ceil(std::clamp<u64>(kib, 4, 1024)) * 1024;
    }();
    if (window <= TRACKER_BYTES_PER_PAGE || BbToggle::Disabled(BbToggle::FaultWindow)) {
        return;
    }
    memory_tracker->ExtendWriteFault(Common::AlignDown(device_addr, window), window);
}

namespace {
bool ReadbackStatsEnabled() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("BB_GUEST_READBACK_STATS");
        return v && std::string_view(v) == "1";
    }();
    return enabled;
}

bool WriteTagsEnabled() noexcept {
    static const bool enabled = [] {
        const char* t = std::getenv("SOTC_TRACE_WRITE_TAGS");
        const char* v = std::getenv("SOTC_VERIFY_SHARED_READBACK");
        return (t && std::string_view(t) == "1") || (v && v[0] != '\0');
    }();
    return enabled;
}

thread_local u64 g_current_write_tag = 0;

struct WriteTagMap {
    std::mutex mutex;
    std::unordered_map<u64, u64> by_page;
};

WriteTagMap& GlobalWriteTags() {
    static WriteTagMap map;
    return map;
}

bool TraceMaterialQueryReads() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("SOTC_TRACE_MATERIAL_QUERY");
        return value && std::string_view(value) == "1";
    }();
    return enabled;
}

struct MaterialQueryWrite {
    VAddr address{};
    u64 tick{};
    u64 frame{};
};

constexpr u64 MaterialQueryResultBytes = 16;
std::mutex material_query_trace_mutex;
std::array<MaterialQueryWrite, 256> material_query_writes{};
size_t material_query_write_index{};
} // namespace

void BufferCache::SetCurrentWriteTag(u64 tag) noexcept {
    g_current_write_tag = tag;
}

u64 BufferCache::GetLastWriteTag(VAddr device_addr, u64 size) noexcept {
    if (!size) {
        return 0;
    }
    auto& map = GlobalWriteTags();
    std::scoped_lock lk{map.mutex};
    const VAddr first_page = device_addr & ~0x3FFFULL;
    const VAddr end = device_addr + size;
    for (VAddr p = first_page; p < end; p += 0x4000ULL) {
        if (const auto it = map.by_page.find(p); it != map.by_page.end() && it->second != 0) {
            return it->second;
        }
    }
    return 0;
}

u64 BufferCache::GetGpuWriteTick(VAddr device_addr, u64 size) const noexcept {
    return GetMaxGpuWriteTick(device_addr, size);
}

bool BufferCache::IsGpuWriteFinished(VAddr device_addr, u64 size) const noexcept {
    const u64 tick = GetMaxGpuWriteTick(device_addr, size);
    return tick == 0 || (tick < scheduler.CurrentTick() && scheduler.IsFree(tick));
}

bool BufferCache::TryCopyFinishedGpuSubranges(VAddr address, u8* out, u64 size) const {
    if (!size) {
        return true;
    }
    if (!gpu_modified_ranges.Intersects(address, size)) {
        return true;
    }
    if (!IsGpuWriteFinished(address, size)) {
        return false;
    }
    const Buffer* chunk = FindChunk(address, size);
    if (!chunk || !chunk->IsInBounds(address, size)) {
        return false;
    }
    const u8* host =
        chunk->buffer.HostView() ? chunk->buffer.HostView() : chunk->buffer.Contents();
    if (!host) {
        return false;
    }
    gpu_modified_ranges.ForEachInRange(address, size, [&](VAddr span_addr, VAddr span_end) {
        const VAddr lo = std::max<VAddr>(span_addr, address);
        const VAddr hi = std::min<VAddr>(span_end, address + size);
        if (lo < hi) {
            std::memcpy(out + (lo - address), host + chunk->Offset(lo), hi - lo);
        }
    });
    return true;
}

void BufferCache::RegisterDeferredAliasCopy(VAddr dst, VAddr src, u32 size, u64 src_tick) {
    static const bool enabled = [] {
        const char* v = std::getenv("SOTC_ALIAS_READBACK");
        return !v || v[0] != '0';
    }();
    if (!enabled || !size || !src_tick) {
        return;
    }
    ClearAliasCopiesOverlapping(dst, size);
    DeferredAliasCopy* slot = nullptr;
    for (auto& e : deferred_alias_copies) {
        if (e.size == 0) {
            slot = &e;
            break;
        }
        if (!slot || e.src_tick < slot->src_tick) {
            slot = &e;
        }
    }
    if (slot->size == 0) {
        ++deferred_alias_count;
    }
    *slot = {dst, src, size, src_tick, 0};
    ++gpu_write_memo_gen;
}

void BufferCache::ClearAliasCopiesOverlapping(VAddr addr, u64 size) noexcept {
    if (!deferred_alias_count || !size) {
        return;
    }
    const VAddr end = addr + size;
    for (auto& e : deferred_alias_copies) {
        if (e.size == 0) {
            continue;
        }
        const bool hit_dst = addr < e.dst + e.size && end > e.dst;
        const bool hit_src = addr < e.src + e.size && end > e.src;
        if (hit_dst || hit_src) {
            e = {};
            --deferred_alias_count;
        }
    }
}

void BufferCache::RecordGpuWrite(VAddr device_addr, u64 size) {
    const u64 tick = scheduler.CurrentTick();
    const u64 eff_tick = tick ? tick : 1;
    if (deferred_alias_count && size) {
        const VAddr end = device_addr + size;
        for (auto& e : deferred_alias_copies) {
            if (e.size == 0) {
                continue;
            }
            if (e.dst_tick == 0 && e.dst == device_addr && e.size == size) {
                e.dst_tick = eff_tick;
                continue;
            }
            const bool hit_dst = device_addr < e.dst + e.size && end > e.dst;
            const bool hit_src = device_addr < e.src + e.size && end > e.src;
            if (hit_dst || hit_src) {
                e = {};
                --deferred_alias_count;
            }
        }
    }
    const bool trace_extra = TraceMaterialQueryReads() || WriteTagsEnabled();
    if (!trace_extra) {
        const size_t idx =
            ((device_addr >> 4) ^ (size * 0x9E3779B97F4A7C15ULL)) & (GpuWriteMemoSize - 1);
        auto& slot = gpu_write_memo[idx];
        if (slot.addr == device_addr && slot.size == size && slot.tick == eff_tick &&
            slot.gen == gpu_write_memo_gen) {
            return;
        }
        slot = {device_addr, size, eff_tick, gpu_write_memo_gen};
    }
    gpu_modified_ranges.Add(device_addr, size);
    write_ticks.Mark(device_addr, size, eff_tick);
    if (TraceMaterialQueryReads() && g_current_write_tag == 0xf94d23d4 &&
        size == MaterialQueryResultBytes) {
        const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
        std::scoped_lock lock{material_query_trace_mutex};
        material_query_writes[material_query_write_index++ % material_query_writes.size()] =
            {device_addr, tick, frame};
        fmt::print("SotC material query write frame={} tick={} address={:#x}\n",
                   frame, tick, device_addr);
    }
    if (WriteTagsEnabled() && size > 0) {
        const u64 tag = g_current_write_tag;
        auto& map = GlobalWriteTags();
        std::scoped_lock lk{map.mutex};
        const VAddr first_page = device_addr & ~0x3FFFULL;
        const VAddr end = device_addr + size;
        for (VAddr p = first_page; p < end; p += 0x4000ULL) {
            map.by_page[p] = tag;
        }
    }
}

u64 BufferCache::GetMaxGpuWriteTick(VAddr device_addr, u64 size) const noexcept {
    return write_ticks.GetMax(device_addr, size);
}

u64 BufferCache::ReadbackWindowBytes() noexcept {
    static const u64 window = [] {
        const char* v = std::getenv("SOTC_RB_NARROW");
        if (v && std::atoi(v) == 0) {
            return u64{512_KB};
        }
        const u64 kib = v ? std::max<u64>(4, std::strtoull(v, nullptr, 10)) : 64;
        return std::bit_floor(std::min<u64>(kib, 512)) * 1_KB;
    }();
    return window;
}

void BufferCache::NoteFastReadbackStat(bool is_write, bool case_free, bool case_flush, u64 spans,
                                       u64 bytes, double wait_ms, VAddr device_addr) {
    static const bool stats_on = [] {
        const char* v = std::getenv("BB_GUEST_READBACK_STATS");
        return v && std::string_view(v) == "1";
    }();
    if (!stats_on) {
        return;
    }
    struct PageHit {
        VAddr page;
        u64 count;
        u64 writes;
        u64 wait_count;
        double wait_ms;
        u64 bytes;
    };
    struct State {
        std::mutex mutex;
        std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
        u64 free_hits{};
        u64 wait_hits{};
        u64 flush_hits{};
        u64 write_hits{};
        u64 total_spans{};
        u64 total_bytes{};
        double total_wait_ms{};
        double max_wait_ms{};
        std::vector<PageHit> pages;
    };
    static State st;
    std::scoped_lock lk{st.mutex};
    if (case_free) {
        ++st.free_hits;
    } else if (case_flush) {
        ++st.flush_hits;
    } else {
        ++st.wait_hits;
    }
    if (is_write) {
        ++st.write_hits;
    }
    st.total_spans += spans;
    st.total_bytes += bytes;
    st.total_wait_ms += wait_ms;
    st.max_wait_ms = std::max(st.max_wait_ms, wait_ms);
    const VAddr page16k = device_addr & ~VAddr{16_KB - 1};
    auto it = std::ranges::find_if(st.pages, [page16k](const PageHit& h) { return h.page == page16k; });
    if (it == st.pages.end()) {
        if (st.pages.size() < 64) {
            st.pages.push_back({page16k, 1, u64(is_write), u64(!case_free), wait_ms, bytes});
        }
    } else {
        ++it->count;
        it->writes += u64(is_write);
        it->wait_count += u64(!case_free);
        it->wait_ms += wait_ms;
        it->bytes += bytes;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - st.last >= std::chrono::seconds(2)) {
        std::printf("BB fast readbacks: free=%llu committed_wait=%llu current_flush=%llu "
                    "(writes=%llu) spans=%llu bytes=%llu wait_ms=%.2f max_wait_ms=%.2f\n",
                    static_cast<unsigned long long>(st.free_hits),
                    static_cast<unsigned long long>(st.wait_hits),
                    static_cast<unsigned long long>(st.flush_hits),
                    static_cast<unsigned long long>(st.write_hits),
                    static_cast<unsigned long long>(st.total_spans),
                    static_cast<unsigned long long>(st.total_bytes), st.total_wait_ms,
                    st.max_wait_ms);
        std::ranges::sort(st.pages, [](const PageHit& a, const PageHit& b) {
            return a.wait_ms != b.wait_ms ? a.wait_ms > b.wait_ms : a.count > b.count;
        });
        for (size_t i = 0; i < std::min<size_t>(st.pages.size(), 6); ++i) {
            const auto& p = st.pages[i];
            if (p.wait_count > 0 || i < 3) {
                auto& tags = GlobalWriteTags();
                u64 last_write_tag{};
                {
                    std::scoped_lock lock{tags.mutex};
                    if (const auto writer = tags.by_page.find(p.page); writer != tags.by_page.end()) {
                        last_write_tag = writer->second;
                    }
                }
                std::printf("  fault page %#llx: n=%llu (w=%llu waits=%llu) %.2f ms %llu B "
                            "last_write_tag=%#llx\n",
                            static_cast<unsigned long long>(p.page),
                            static_cast<unsigned long long>(p.count),
                            static_cast<unsigned long long>(p.writes),
                            static_cast<unsigned long long>(p.wait_count), p.wait_ms,
                            static_cast<unsigned long long>(p.bytes),
                            static_cast<unsigned long long>(last_write_tag));
            }
        }
        st.last = now;
        st.free_hits = st.wait_hits = st.flush_hits = st.write_hits = 0;
        st.total_spans = st.total_bytes = 0;
        st.total_wait_ms = st.max_wait_ms = 0.0;
        st.pages.clear();
    }
}

#ifdef __APPLE__
static void VerifySharedReadback(Metal::Device& device, VAddr address, const u8* expected, u64 size,
                                 std::string_view mode) {
    static bool reported_other = false, reported_visibility = false;
    if ((reported_other && reported_visibility) || !size) {
        return;
    }
    constexpr u64 page_size = 16_KB;
    const u64 offset = address & (page_size - 1);
    if (size > page_size - offset) {
        return;
    }
    const u64 tag = BufferCache::GetLastWriteTag(address, size);
    const bool visibility = tag == 0x2e0f474b || tag == 0x4defcf7f;
    bool& reported = visibility ? reported_visibility : reported_other;
    if (reported || (!visibility && mode != "both")) {
        return;
    }
    const auto map_alias =
        reinterpret_cast<decltype(&host_view_alias)>(dlsym(RTLD_DEFAULT, "host_view_alias"));
    const auto release_alias = reinterpret_cast<decltype(&host_view_alias_release)>(
        dlsym(RTLD_DEFAULT, "host_view_alias_release"));
    const auto generation = reinterpret_cast<decltype(&host_view_generation)>(
        dlsym(RTLD_DEFAULT, "host_view_generation"));
    reported = true;
    if (!map_alias || !release_alias || !generation) {
        std::printf("SotC shared readback: GPU host has no alias API\n");
        return;
    }
    HostGuestAlias alias{};
    if (!map_alias(address - offset, page_size, &alias)) {
        std::printf("SotC shared readback: guest page could not be mapped\n");
        return;
    }
    const bool same_bytes =
        Metal::VerifySharedBufferRead(device, alias.data, alias.size, offset, expected, size);
    const char* result = generation() != alias.generation ? "mapping changed" :
                         same_bytes ? "matched" : "mismatch or Metal error";
    release_alias(&alias);
    std::printf("SotC shared readback: %s at %#llx, %llu bytes, writer %#llx\n", result,
                static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
                static_cast<unsigned long long>(tag));
}
#endif

void BufferCache::CopyReadyHostPages(const Buffer* arena, const u8* direct_host, VAddr window_start,
                                       VAddr window_end, VAddr fault_lo, VAddr fault_hi,
                                       u64 max_ready_tick, u64 current_tick, u64& copied_bytes,
                                       u64& span_count, const u64* speculative_generation) {
    const bool speculative = speculative_generation != nullptr;
    boost::container::small_vector<std::pair<VAddr, u64>, 16> ready_pages;
    memory_tracker->ForEachDownloadRange<false>(
        window_start, window_end - window_start, [&](u64 address, u64 range_size) {
            const u64 end_addr = address + range_size;
            for (VAddr p = address; p < end_addr; p += TRACKER_BYTES_PER_PAGE) {
                const u64 p_sz = std::min<u64>(TRACKER_BYTES_PER_PAGE, end_addr - p);
                const bool is_fault_page = p < fault_hi && (p + p_sz) > fault_lo;
                if (!is_fault_page && memory_tracker->IsRegionCpuModified(p, p_sz)) {
                    continue;
                }
                const u64 pt = GetMaxGpuWriteTick(p, p_sz);
                const u64 eff_pt = pt ? pt : current_tick;
                const bool ready = (eff_pt <= max_ready_tick && eff_pt < current_tick) ||
                                   (eff_pt < current_tick && scheduler.IsFree(eff_pt));
                if (ready) {
                    if (!speculative && !ready_pages.empty() &&
                        ready_pages.back().first + ready_pages.back().second == p) {
                        ready_pages.back().second += p_sz;
                    } else {
                        ready_pages.emplace_back(p, p_sz);
                    }
                }
            }
        });
    for (const auto& [p_addr, p_sz] : ready_pages) {
        if (speculative && memory_tracker->IsRegionCpuModified(p_addr, p_sz)) {
            continue;
        }
#ifdef __APPLE__
        static const auto guarded_batch =
            reinterpret_cast<decltype(&host_view_write_batch_at_generation)>(
                dlsym(RTLD_DEFAULT, "host_view_write_batch_at_generation"));
        static const auto optional_batch = []() -> decltype(&host_view_write_batch) {
            const char* value = std::getenv("SOTC_BATCH_SHARED_READBACK");
            if (!value || std::string_view(value) != "1" || std::getenv("BB_WRITE_LOG") ||
                std::getenv("SOTC_VERIFY_SHARED_READBACK")) {
                return nullptr;
            }
            return reinterpret_cast<decltype(&host_view_write_batch)>(
                dlsym(RTLD_DEFAULT, "host_view_write_batch"));
        }();
        if ((speculative && guarded_batch) || (!speculative && optional_batch)) {
            boost::container::small_vector<HostGuestWrite, 32> writes;
            gpu_modified_ranges.ForEachInRange(p_addr, p_sz, [&](VAddr start, VAddr end) {
                writes.push_back({start, direct_host + arena->Offset(start), end - start});
            });
            const bool written = speculative
                ? (!writes.empty() &&
                   guarded_batch(writes.data(), writes.size(), *speculative_generation))
                : (writes.size() > 1 && optional_batch(writes.data(), writes.size()));
            if (written) {
                static u64 batches = 0, batched_spans = 0;
                batched_spans += writes.size();
                if (++batches == 1 || batches % 1024 == 0) {
                    std::printf("SotC batched readback: %llu batches, %llu spans\n",
                                static_cast<unsigned long long>(batches),
                                static_cast<unsigned long long>(batched_spans));
                }
                for (const auto& write : writes) copied_bytes += write.size;
                span_count += writes.size();
                memory_tracker->UnmarkRegionAsGpuModified(p_addr, p_sz);
                gpu_modified_ranges.Subtract(p_addr, p_sz);
                ++gpu_write_memo_gen;
                continue;
            }
        }
#endif
        // Speculation may target an address the guest is remapping. Only the locked
        // host batch operation can both validate and publish without a view-table race.
        if (speculative) {
            continue;
        }
        gpu_modified_ranges.ForEachInRange(p_addr, p_sz, [&](VAddr span_addr, VAddr span_end) {
            const u64 s = span_end - span_addr;
            const auto* source = direct_host + arena->Offset(span_addr);
            [[maybe_unused]] const bool written =
                memory->TryWriteBacking(reinterpret_cast<void*>(span_addr), source, s);
#ifdef __APPLE__
            static const char* shared_probe = std::getenv("SOTC_VERIFY_SHARED_READBACK");
            if (shared_probe && written) {
                VerifySharedReadback(device, span_addr, source, s, shared_probe);
            }
#endif
            copied_bytes += s;
            ++span_count;
        });
        memory_tracker->UnmarkRegionAsGpuModified(p_addr, p_sz);
        gpu_modified_ranges.Subtract(p_addr, p_sz);
        ++gpu_write_memo_gen;
    }
}

void BufferCache::NoteRecentReadFault(VAddr page, u64 generation) {
    const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
    auto* oldest = &recent_read_faults.front();
    for (auto& entry : recent_read_faults) {
        if (entry.page == page) {
            entry = {page, frame, generation};
            return;
        }
        if (entry.page == 0 || entry.frame < oldest->frame) {
            oldest = &entry;
        }
    }
    *oldest = {page, frame, generation};
}

void BufferCache::PrefetchRecentReadFaults(const Buffer* arena, const u8* direct_host,
                                          VAddr window_start, VAddr window_end, u64 wait_tick) {
    constexpr u64 lifetime_frames = 12;
    const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
    const u64 current_tick = scheduler.CurrentTick();
    u64 bytes = 0, spans = 0;
    for (const auto& recent : recent_read_faults) {
        const VAddr page = recent.page;
        const VAddr end = page + TRACKER_BYTES_PER_PAGE;
        if (!page || frame - recent.frame > lifetime_frames ||
            (page < window_end && end > window_start) ||
            !gpu_modified_ranges.Intersects(page, TRACKER_BYTES_PER_PAGE) ||
            FindChunk(page, TRACKER_BYTES_PER_PAGE) != arena) {
            continue;
        }
        // Use only finished GPU bytes. Another page never extends the current fault's wait.
        CopyReadyHostPages(arena, direct_host, page, end, 0, 0, wait_tick, current_tick, bytes,
                           spans, &recent.generation);
    }
    if (spans) {
        static u64 calls = 0, total_bytes = 0, total_spans = 0;
        total_bytes += bytes;
        total_spans += spans;
        if (++calls == 1 || calls % 128 == 0) {
            fmt::print("SotC hot readbacks: {} passes, {} spans, {} bytes\n",
                       calls, total_spans, total_bytes);
        }
    }
}

bool BufferCache::TryReadMemoryAsyncDirect(VAddr device_addr, u64 size, bool is_write) {
    static const bool enabled = [] {
        const char* v = std::getenv("BB_GUEST_READBACK_DIRECT");
        const char* ver = std::getenv("BB_GUEST_READBACK_VERIFY");
        const char* sync = std::getenv("BB_GUEST_READBACK_SYNC");
        const bool direct_on = !v || std::string_view(v) != "0";
        const bool verify_on = ver && std::string_view(ver) == "1";
        const bool sync_on = sync && std::string_view(sync) == "1";
        return direct_on && !verify_on && !sync_on;
    }();
    if (!enabled || !demand_backing || bda_pagetable_buffer) {
        return false;
    }
    if (SotcStageProfile::Enabled()) {
        SotcStageProfile::tryread_calls.fetch_add(1, std::memory_order_relaxed);
    }
    using GenerationReader = u64 (*)();
    static const auto prefetch_generation = []() -> GenerationReader {
#ifdef __APPLE__
        const char* value = std::getenv("SOTC_PREFETCH_READ_FAULTS");
        if (value && std::string_view(value) == "1" &&
            dlsym(RTLD_DEFAULT, "host_view_write_batch_at_generation")) {
            return reinterpret_cast<GenerationReader>(dlsym(RTLD_DEFAULT, "host_view_generation"));
        }
#endif
        return nullptr;
    }();
    const u64 WindowSize = ReadbackWindowBytes();
    const VAddr fault_lo = Common::AlignDown(device_addr, TRACKER_BYTES_PER_PAGE);
    const VAddr fault_hi =
        Common::AlignUp(device_addr + std::max<u64>(size, 1), TRACKER_BYTES_PER_PAGE);

    for (int tries = 0; tries < 3; ++tries) {
        u64 wait_tick = 0;
        bool did_flush = false;
        bool need_wait = false;
        bool fallback = false;
        bool finished = false;

        liverpool->SendCommand<true>([&] {
            if (drain_draw_pipe) {
                const u64 ds = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
                drain_draw_pipe();
                if (SotcStageProfile::Enabled()) {
                    SotcStageProfile::tryread_drain_cycles.fetch_add(
                        bbport::CpuCycles() - ds, std::memory_order_relaxed);
                }
            }
            const auto* arena = FindChunk(device_addr, 1);
            const u8* direct_host = arena ? arena->buffer.HostView() : nullptr;
            if (!arena || !direct_host) {
                fallback = true;
                return;
            }
            if (prefetch_generation && tries == 0 && !is_write) {
                NoteRecentReadFault(fault_lo, prefetch_generation());
            }
            const auto* chunk = chunks.Find(device_addr, 1);
            const VAddr arena_end = chunk ? chunk->end : arena->cpu_addr + arena->size_bytes;
            const u64 check_size = std::min<u64>(size, arena_end - device_addr);
            const VAddr window_start =
                std::max<VAddr>(Common::AlignDown(device_addr, WindowSize), arena->cpu_addr);
            const VAddr window_end = std::min<VAddr>(
                std::max<VAddr>(window_start + WindowSize, device_addr + check_size), arena_end);

            boost::container::small_vector<std::pair<VAddr, u64>, 16> spans;
            memory_tracker->ForEachDownloadRange<false>(
                window_start, window_end - window_start, [&](u64 address, u64 range_size) {
                    gpu_modified_ranges.ForEachInRange(
                        address, range_size, [&](VAddr span_addr, VAddr span_end) {
                            spans.emplace_back(span_addr, span_end - span_addr);
                        });
                });

            if (spans.empty()) {
                if (SotcStageProfile::Enabled() && tries == 0) {
                    SotcStageProfile::tryread_empty.fetch_add(1, std::memory_order_relaxed);
                }
                memory_tracker->ForEachDownloadRange<true>(
                    window_start, window_end - window_start, [&](u64, u64) {});
                if (is_write) {
                    memory_tracker->MarkRegionAsCpuModified(device_addr, size);
                }
                finished = true;
                return;
            }
            if (SotcStageProfile::Enabled() && tries == 0) {
                SotcStageProfile::tryread_hit.fetch_add(1, std::memory_order_relaxed);
            }

            const u64 current_tick = scheduler.CurrentTick();
            if (TraceMaterialQueryReads() && tries == 0 && !is_write) {
                const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
                std::scoped_lock lock{material_query_trace_mutex};
                const size_t tracked =
                    std::min(material_query_write_index, material_query_writes.size());
                for (size_t i = 0; i < tracked; ++i) {
                    const auto& write = material_query_writes[
                        (material_query_write_index - i - 1) % material_query_writes.size()];
                    if (write.address < window_start || write.address >= window_end ||
                        !gpu_modified_ranges.Intersects(write.address, MaterialQueryResultBytes)) {
                        continue;
                    }
                    const u64 writer_tick =
                        GetMaxGpuWriteTick(write.address, MaterialQueryResultBytes);
                    if (writer_tick != write.tick) {
                        continue;
                    }
                    const bool inside = device_addr >= write.address &&
                        device_addr - write.address < MaterialQueryResultBytes;
                    const bool same_page = write.address >= fault_lo && write.address < fault_hi;
                    fmt::print("SotC material query fault frame={} tick={} address={:#x} "
                               "writer_frame={} writer_tick={} result={:#x} inside={} page={} "
                               "submitted={} ready={} rendering={}\n",
                               frame, current_tick, device_addr, write.frame, write.tick,
                               write.address, inside, same_page, writer_tick < current_tick,
                               writer_tick < current_tick && scheduler.IsFree(writer_tick),
                               scheduler.IsRendering());
                    if (inside) {
                        break;
                    }
                }
            }
            u64 fault_tick = 0;
            bool fault_has_bytes = false;
            u32 fault_span_count = 0;
            VAddr only_fault_span_addr = 0;
            u64 only_fault_span_sz = 0;
            for (const auto& [span_addr, span_sz] : spans) {
                const VAddr lo = std::max(span_addr, fault_lo);
                const VAddr hi = std::min<VAddr>(span_addr + span_sz, fault_hi);
                if (lo < hi) {
                    fault_has_bytes = true;
                    ++fault_span_count;
                    only_fault_span_addr = span_addr;
                    only_fault_span_sz = span_sz;
                    const u64 t = GetMaxGpuWriteTick(lo, hi - lo);
                    fault_tick = std::max(fault_tick, t ? t : current_tick);
                }
            }
            if (!fault_has_bytes) {
                const u64 t = GetMaxGpuWriteTick(fault_lo, fault_hi - fault_lo);
                fault_tick = t ? t : current_tick;
            }

            if (!is_write && deferred_alias_count && fault_span_count == 1) {
                for (auto& e : deferred_alias_copies) {
                    if (e.size == 0 || e.dst_tick == 0 || e.dst != only_fault_span_addr ||
                        e.size != only_fault_span_sz || e.src_tick >= current_tick) {
                        continue;
                    }
                    if (GetMaxGpuWriteTick(e.dst, e.size) != e.dst_tick ||
                        GetMaxGpuWriteTick(e.src, e.size) != e.src_tick ||
                        memory_tracker->IsRegionCpuModified(e.src, e.size)) {
                        e = {};
                        --deferred_alias_count;
                        continue;
                    }
                    const auto* src_arena = FindChunk(e.src, e.size);
                    const u8* src_host = src_arena ? src_arena->buffer.HostView() : nullptr;
                    if (!src_host) {
                        break;
                    }
                    if (scheduler.IsFree(e.src_tick)) {
                        if (memory->TryWriteBacking(reinterpret_cast<void*>(e.dst),
                                                    src_host + src_arena->Offset(e.src), e.size)) {
                            const u32 sz = e.size;
                            gpu_modified_ranges.Subtract(e.dst, sz);
                            ++gpu_write_memo_gen;
                            if (!gpu_modified_ranges.Intersects(fault_lo, fault_hi - fault_lo)) {
                                memory_tracker->UnmarkRegionAsGpuModified(fault_lo,
                                                                          fault_hi - fault_lo);
                            }
                            e = {};
                            --deferred_alias_count;
                            static u64 alias_free_hits = 0;
                            if (++alias_free_hits == 1 || (alias_free_hits & 127) == 0) {
                                std::printf("SotC alias readback: %llu hits (last dst=%#llx %u B)\n",
                                            static_cast<unsigned long long>(alias_free_hits),
                                            static_cast<unsigned long long>(only_fault_span_addr),
                                            sz);
                            }
                            NoteFastReadbackStat(false, /*case_free=*/true, /*case_flush=*/false,
                                                 1, sz, 0.0, device_addr);
                            finished = true;
                            return;
                        }
                    } else if (e.src_tick < fault_tick) {
                        wait_tick = e.src_tick;
                        need_wait = true;
                        return;
                    }
                    break;
                }
            }

            if (fault_tick < current_tick && scheduler.IsFree(fault_tick)) {
                u64 copied_bytes = 0;
                u64 span_count = 0;
                CopyReadyHostPages(arena, direct_host, window_start, window_end, fault_lo, fault_hi,
                                   fault_tick, current_tick, copied_bytes, span_count);
                if (!memory_tracker->IsRegionGpuModified(device_addr, check_size)) {
                    if (is_write) {
                        memory_tracker->MarkRegionAsCpuModified(device_addr, size);
                    }
                    NoteFastReadbackStat(is_write, /*case_free=*/true, /*case_flush=*/false,
                                         span_count, copied_bytes, 0.0, device_addr);
                    finished = true;
                    return;
                }
            }

            if (tries == 2) {
                DownloadMemory(arena, window_start, window_end - window_start, is_write, true);
                if (is_write) {
                    memory_tracker->MarkRegionAsCpuModified(device_addr, size);
                }
                finished = true;
                return;
            }

            wait_tick = fault_tick;
            if (wait_tick >= scheduler.CurrentTick()) {
                scheduler.Flush();
                did_flush = true;
                if (wait_tick >= scheduler.CurrentTick()) {
                    DownloadMemory(arena, window_start, window_end - window_start, is_write, true);
                    if (is_write) {
                        memory_tracker->MarkRegionAsCpuModified(device_addr, size);
                    }
                    finished = true;
                    return;
                }
            }
            need_wait = true;
        });

        if (fallback) {
            return false;
        }
        if (finished || !need_wait) {
            return true;
        }

        const auto wait_start = std::chrono::steady_clock::now();
        scheduler.GetTimeline().Wait(wait_tick);
        const double wait_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wait_start)
                .count();

        liverpool->SendCommand<true>([&] {
            if (drain_draw_pipe) {
                const u64 ds = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
                drain_draw_pipe();
                if (SotcStageProfile::Enabled()) {
                    SotcStageProfile::tryread_drain_cycles.fetch_add(
                        bbport::CpuCycles() - ds, std::memory_order_relaxed);
                }
            }
            const auto* arena = FindChunk(device_addr, 1);
            const u8* direct_host = arena ? arena->buffer.HostView() : nullptr;
            if (!arena || !direct_host) {
                fallback = true;
                return;
            }
            const auto* chunk = chunks.Find(device_addr, 1);
            const VAddr arena_end = chunk ? chunk->end : arena->cpu_addr + arena->size_bytes;
            const u64 check_size = std::min<u64>(size, arena_end - device_addr);
            const VAddr window_start =
                std::max<VAddr>(Common::AlignDown(device_addr, WindowSize), arena->cpu_addr);
            const VAddr window_end = std::min<VAddr>(
                std::max<VAddr>(window_start + WindowSize, device_addr + check_size), arena_end);

            u64 copied_bytes = 0;
            u64 span_count = 0;
            CopyReadyHostPages(arena, direct_host, window_start, window_end, fault_lo, fault_hi,
                               wait_tick, scheduler.CurrentTick(), copied_bytes, span_count);
            if (prefetch_generation && !is_write) {
                PrefetchRecentReadFaults(arena, direct_host, window_start, window_end, wait_tick);
            }
            if (!memory_tracker->IsRegionGpuModified(device_addr, check_size)) {
                if (is_write) {
                    memory_tracker->MarkRegionAsCpuModified(device_addr, size);
                }
                NoteFastReadbackStat(is_write, /*case_free=*/false, /*case_flush=*/did_flush,
                                     span_count, copied_bytes, wait_ms, device_addr);
                finished = true;
            }
        });

        if (fallback) {
            return false;
        }
        if (finished) {
            return true;
        }
    }
    return false;
}

void BufferCache::ReadMemory(VAddr device_addr, u64 size, bool is_write, bool assume_locks) {
    // bbport: guest memory the arena does not cover holds no GPU data of this cache (every
    // GPU-modified range was bound through the arena): nothing to read back. A fault there
    // stopped the game in GetChunk before (texture watchers protect pages anywhere).
    // The chunk is looked up by the faulting address alone: a request ending past a run's end
    // (a read fault in its last bytes) was declined and left the page protected, so the guest
    // faulted on it forever. The window below stops at the chunk's end.
    if (!FindChunk(device_addr, 1)) {
        if (is_write) {
            memory_tracker->MarkRegionAsCpuModified(device_addr, size);
        }
        BbStats::uncovered_readbacks.fetch_add(1, std::memory_order_relaxed);
        BbArenaRuns::Note(BbArenaRuns::Caller::ReadBack, device_addr, size);
        return;
    }
    if (!assume_locks && TryReadMemoryAsyncDirect(device_addr, size, is_write)) {
        return;
    }
    const u64 WindowSize = ReadbackWindowBytes();
    const auto flush_request = [this, device_addr, size, is_write, assume_locks, WindowSize] {
        if (!assume_locks && drain_draw_pipe) {
            drain_draw_pipe();
        }
        const auto* arena = GetChunk(device_addr, 1);
        BbArenaRuns::Note(BbArenaRuns::Caller::ReadBack, device_addr, size);

        // GPU-modified ranges come as many small scattered islands,
        // so the download is widened to a window around the request.
        // It ends with the chunk's guest memory, not its guard (another run may follow there).
        const auto* chunk = chunks.Find(device_addr, 1);
        const VAddr arena_end = chunk ? chunk->end : arena->cpu_addr + arena->size_bytes;
        const VAddr window_start =
            std::max<VAddr>(Common::AlignDown(device_addr, WindowSize), arena->cpu_addr);
        const VAddr window_end = std::min<VAddr>(
            std::max<VAddr>(window_start + WindowSize, device_addr + size), arena_end);
        DownloadMemory(arena, window_start, window_end - window_start, is_write, assume_locks);
        if (is_write) {
            memory_tracker->MarkRegionAsCpuModified(device_addr, size);
        }
    };
    if (assume_locks) {
        flush_request();
    } else {
        liverpool->SendCommand<true>(std::move(flush_request));
    }
}

namespace {
// Keep inline fault handlers and the command thread from contending on statistics.
struct GuestReadbackStats {
    using Clock = std::chrono::steady_clock;

    struct Counters {
        u64 requests = 0;
        u64 downloads = 0;
        u64 active_pass_downloads = 0;
        u64 guest_bytes = 0;
        u64 blit_bytes = 0;
        u64 finish_ns = 0;
        u64 max_finish_ns = 0;
    };

    struct PageStat {
        u64 page = 0;
        u64 finish_ns = 0;
        u64 bytes = 0;
        u64 last_writer = 0;
        u32 downloads = 0;
        u32 active_pass = 0;
        u32 last_size = 0;
        bool is_write = false;
    };

    std::array<std::array<Counters, 2>, 2> by_source{};
    std::unordered_map<u64, PageStat> by_page;
    Clock::time_point next_report = Clock::now() + std::chrono::seconds(2);

    void ReportIfDue(Clock::time_point now) {
        if (now < next_report) {
            return;
        }
        for (size_t write = 0; write < 2; ++write) {
            for (size_t inline_request = 0; inline_request < 2; ++inline_request) {
                const auto& count = by_source[write][inline_request];
                if (count.requests == 0) {
                    continue;
                }
                fmt::print("BB guest readbacks: {} {} requests={} downloads={} active_pass={} "
                           "guest_bytes={} blit_bytes={} finish_ms={:.2f} max_finish_ms={:.2f}\n",
                           write ? "invalidate" : "read", inline_request ? "inline" : "queued",
                           count.requests, count.downloads, count.active_pass_downloads,
                           count.guest_bytes, count.blit_bytes, count.finish_ns / 1.0e6,
                           count.max_finish_ns / 1.0e6);
            }
        }
        if (!by_page.empty()) {
            std::vector<PageStat> pages;
            pages.reserve(by_page.size());
            for (const auto& [_, ps] : by_page) {
                pages.push_back(ps);
            }
            const size_t top = std::min<size_t>(pages.size(), 8);
            std::partial_sort(pages.begin(), pages.begin() + top, pages.end(),
                              [](const PageStat& a, const PageStat& b) {
                                  return a.finish_ns > b.finish_ns;
                              });
            for (size_t i = 0; i < top; ++i) {
                const auto& ps = pages[i];
                fmt::print("  readback page {:#x}: n={} active_pass={} {} {:.2f} ms {} B (last {} B) writer={:#018x}\n",
                           ps.page, ps.downloads, ps.active_pass, ps.is_write ? "w" : "r",
                           ps.finish_ns / 1.0e6, ps.bytes, ps.last_size, ps.last_writer);
            }
        }
        by_source = {};
        by_page.clear();
        next_report = now + std::chrono::seconds(2);
    }
};
} // namespace

void BufferCache::DownloadMemory(const Buffer* arena, VAddr device_addr, u64 size, bool is_write,
                                 bool inline_request) {
    static const bool profile_readbacks = [] {
        const char* env = std::getenv("BB_GUEST_READBACK_STATS");
        return env && std::string_view(env) == "1";
    }();
    // Metal copies whole 32-bit words (offsets and sizes multiples of 4): each range is copied
    // widened to words, and only its own bytes go back to guest memory.
    struct Download {
        VAddr address;
        u64 size;
        u64 staging_offset; ///< of `address` in the download, relative to the request
    };
    boost::container::small_vector<BufferCopy, 1> copies;
    boost::container::small_vector<Download, 1> downloads;
    u64 total_size_bytes = 0;
    const VAddr arena_base = arena->cpu_addr;
    memory_tracker->ForEachDownloadRange<false>(device_addr, size, [&](u64 address, u64 size) {
        const auto add_download = [&](VAddr start, VAddr end) {
            const VAddr word_start = Common::AlignDown(start, 4);
            const VAddr word_end = Common::AlignUp(end, 4);
            copies.push_back(BufferCopy{
                .src_offset = word_start - arena_base,
                .dst_offset = total_size_bytes,
                .size = word_end - word_start,
            });
            downloads.push_back({start, end - start, total_size_bytes + (start - word_start)});
            // Align up to avoid cache conflicts
            constexpr u64 align = 64ULL;
            constexpr u64 mask = ~(align - 1ULL);
            total_size_bytes += (word_end - word_start + align - 1) & mask;
        };
        gpu_modified_ranges.ForEachInRange(address, size, add_download);
        gpu_modified_ranges.Subtract(address, size);
        ++gpu_write_memo_gen;
    });
    GuestReadbackStats* stats = nullptr;
    if (profile_readbacks) {
        thread_local GuestReadbackStats local_stats;
        stats = &local_stats;
        ++stats->by_source[is_write][inline_request].requests;
    }
    if (total_size_bytes == 0) {
        if (stats) {
            stats->ReportIfDue(GuestReadbackStats::Clock::now());
        }
        return;
    }

    static const bool verify_host_view = [] {
        const char* value = std::getenv("BB_GUEST_READBACK_VERIFY");
        return value && std::string_view(value) == "1";
    }();
    static const bool use_host_view = [] {
        const char* value = std::getenv("BB_GUEST_READBACK_DIRECT");
        return !value || std::string_view(value) != "0";
    }();
    const bool host_view_eligible = demand_backing && !bda_pagetable_buffer && !inline_request;
    const u8* direct_host = nullptr;
    if (use_host_view && !verify_host_view && host_view_eligible) {
        direct_host = arena->buffer.HostView();
        const u64 arena_size = arena->SizeBytes();
        for (const auto& d : downloads) {
            if (d.address < arena->cpu_addr) {
                direct_host = nullptr;
                break;
            }
            const u64 offset = d.address - arena->cpu_addr;
            if (offset > arena_size || d.size > arena_size - offset) {
                direct_host = nullptr;
                break;
            }
        }
    }

    Vulkan::StagingBufferRef download{};
    if (!direct_host) {
        download = staging_pool.Request(total_size_bytes, VideoCore::MemoryType::HostCached, 64);
        for (auto& copy : copies) {
            copy.dst_offset += download.offset;
        }
    }
    const bool active_pass = stats && scheduler.IsRendering();
    if (!direct_host) {
        runtime.CopyBuffer(*arena, *download.buffer, copies);
    }
    // Both shared buffers can be read only after their GPU writes have completed.
    const auto start =
        stats ? GuestReadbackStats::Clock::now() : GuestReadbackStats::Clock::time_point{};
    if (direct_host) {
        u64 max_tick = 0;
        const u64 current_tick = scheduler.CurrentTick();
        for (const auto& copy : copies) {
            const u64 t = GetMaxGpuWriteTick(arena->CpuAddr() + copy.src_offset, copy.size);
            max_tick = std::max(max_tick, t ? t : current_tick);
        }
        if (max_tick == 0 || (max_tick < current_tick && scheduler.IsFree(max_tick))) {
            // Already complete in HostView shared memory.
        } else if (max_tick < current_tick) {
            scheduler.GetTimeline().Wait(max_tick);
        } else {
            scheduler.Finish();
        }
    } else {
        scheduler.Finish();
    }
    const auto finished = stats ? GuestReadbackStats::Clock::now() : start;

    if (verify_host_view && host_view_eligible) {
        if (const auto* host = arena->buffer.HostView(); host && download.mapped) {
            static thread_local u64 requests = 0, compares = 0, bytes = 0, mismatches = 0;
            const u64 arena_size = arena->SizeBytes();
            for (const auto& d : downloads) {
                if (d.address < arena->cpu_addr) {
                    continue;
                }
                const u64 offset = d.address - arena->cpu_addr;
                if (offset > arena_size || d.size > arena_size - offset) {
                    continue;
                }
                ++compares;
                bytes += d.size;
                if (std::memcmp(download.mapped + d.staging_offset, host + offset, d.size) != 0 &&
                    ++mismatches == 1) {
                    fmt::print("BB_GUEST_READBACK_VERIFY mismatch: addr={:#x} size={} "
                               "staging_off={:#x} arena={:#x} compares={} bytes={}\n",
                               d.address, d.size, d.staging_offset, arena->cpu_addr, compares, bytes);
                }
            }
            if (++requests == 1 || (requests % 256) == 0) {
                fmt::print("BB_GUEST_READBACK_VERIFY: requests={} compares={} bytes={} "
                           "mismatches={}\n", requests, compares, bytes, mismatches);
            }
        }
    }

    for (const auto& d : downloads) {
        const u8* source = direct_host ? direct_host + (d.address - arena_base)
                                       : download.mapped + d.staging_offset;
        memory->TryWriteBacking(std::bit_cast<u8*>(d.address), source, d.size);
    }
    memory_tracker->UnmarkRegionAsGpuModified(device_addr, size);

    if (stats) {
        auto& count = stats->by_source[is_write][inline_request];
        const u64 finish_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  finished - start).count();
        ++count.downloads;
        count.active_pass_downloads += active_pass;
        count.finish_ns += finish_ns;
        count.max_finish_ns = std::max(count.max_finish_ns, finish_ns);
        u64 downloaded_guest_bytes = 0;
        for (const auto& d : downloads) {
            count.guest_bytes += d.size;
            downloaded_guest_bytes += d.size;
        }
        const u64 page =
            downloads.empty() ? (device_addr & ~0x3FFFULL) : (downloads.front().address & ~0x3FFFULL);
        auto& ps = stats->by_page[page];
        ps.page = page;
        ps.finish_ns += finish_ns;
        ps.bytes += downloaded_guest_bytes;
        ++ps.downloads;
        ps.active_pass += active_pass;
        ps.last_size = static_cast<u32>(size);
        ps.is_write = ps.is_write || is_write;
        if (ReadbackStatsEnabled()) {
            auto& map = GlobalWriteTags();
            std::scoped_lock lk{map.mutex};
            for (const auto& d : downloads) {
                if (const auto it = map.by_page.find(d.address & ~0x3FFFULL);
                    it != map.by_page.end() && it->second != 0) {
                    ps.last_writer = it->second;
                    break;
                }
            }
        }
        if (!direct_host) {
            for (const auto& copy : copies) {
                count.blit_bytes += copy.size;
            }
        }
        stats->ReportIfDue(finished);
    }
}

namespace {
// bbport: BB_BUFFER_STATS=1 — how buffer bindings reach the GPU, by guest region (256 MiB),
// printed every 5 s: small read-only copies into the stream buffer, arena bindings, and the
// bytes those re-upload after CPU writes. Input for engine-level short paths.
struct BufferStats {
    struct Region {
        u64 stream_count{}, stream_bytes{}, arena_count{}, arena_bytes{}, upload_bytes{};
    };
    std::map<u64, Region> regions;
    /// Hot window: frame of the last binding per 64 KiB block, and the distribution of the
    /// frames between uses (1, 2, 3, 4, 5-8, 9-16, 17+): the ring's reuse distance.
    std::unordered_map<u64, u64> last_use;
    std::array<u64, 7> reuse{};
    std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
    u64 calls = 0;
};
/// 256 MiB regions; 1 MiB inside the hot 0x104xxxxxxx window (the engine's frame data).
BufferStats& Stats();
void NoteHotUse(VAddr address, u32 size) {
    if ((address >> 28) != 0x104) {
        return;
    }
    auto& st = Stats();
    const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
    for (u64 block = address >> 16; block <= (address + size - 1) >> 16; ++block) {
        auto [it, inserted] = st.last_use.try_emplace(block, frame);
        if (!inserted && it->second != frame) {
            const u64 d = frame - it->second;
            ++st.reuse[d <= 4 ? d - 1 : d <= 8 ? 4 : d <= 16 ? 5 : 6];
            it->second = frame;
        }
    }
}
u64 RegionKey(VAddr address) {
    return (address >> 28) == 0x104 ? (address >> 20) | (1ull << 40) : address >> 28;
}
bool BufferStatsEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("BB_BUFFER_STATS");
        return value && value[0] == '1';
    }();
    return enabled;
}
BufferStats& Stats() {
    static BufferStats stats;
    return stats;
}
void PrintBufferStats() {
    auto& st = Stats();
    if ((++st.calls & 4095) != 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - st.window).count();
    if (seconds < 5.0) {
        return;
    }
    std::printf("Buffer stats (%.1f s, per second): region, stream copies/bytes, arena bindings, "
                "re-uploaded bytes\n", seconds);
    std::printf("  hot window reuse distance in frames (1,2,3,4,5-8,9-16,17+): %llu %llu %llu %llu "
                "%llu %llu %llu\n",
                (unsigned long long)st.reuse[0], (unsigned long long)st.reuse[1],
                (unsigned long long)st.reuse[2], (unsigned long long)st.reuse[3],
                (unsigned long long)st.reuse[4], (unsigned long long)st.reuse[5],
                (unsigned long long)st.reuse[6]);
    st.reuse = {};
    for (const auto& [region, r] : st.regions) {
        const u64 base = (region >> 40) ? (region & ((1ull << 40) - 1)) << 20 : region << 28;
        if ((region >> 40) && r.stream_bytes + r.upload_bytes < 1e6 * seconds) {
            continue; // quiet MiB of the hot window
        }
        std::printf("  %#012llx: %8.0f copies %8.2f MB, %8.0f arena %8.2f MB bound, %8.2f MB uploads\n",
                    static_cast<unsigned long long>(base), r.stream_count / seconds,
                    r.stream_bytes / seconds / 1e6, r.arena_count / seconds,
                    r.arena_bytes / seconds / 1e6,
                    r.upload_bytes / seconds / 1e6);
    }
    st.regions.clear();
    st.window = now;
}
} // namespace

std::pair<const Buffer*, u64> BufferCache::ObtainBuffer(VAddr device_addr, u32 size,
                                                        bool is_written, bool is_texel_buffer,
                                                        bool note_use, BbArenaRuns::Caller caller) {
    const bool stats = BufferStatsEnabled();
    if (stats) {
        PrintBufferStats();
        NoteHotUse(device_addr, size);
    }
    // For read-only buffers use device local stream buffer to reduce renderpass breaks.
    if (!is_written && size <= STREAM_THRESHOLD && !IsRegionGpuModified(device_addr, size)) {
        SotcStageProfile::Scope prof_stream(SotcStageProfile::stage_b.cycles_bb_stream);
        if (SotcStageProfile::Enabled()) {
            ++SotcStageProfile::stage_b.bb_stream_hits;
        }
        if (stats) {
            auto& region = Stats().regions[RegionKey(device_addr)];
            ++region.stream_count;
            region.stream_bytes += size;
        }
        // bbport: the guest data is copied on a copy thread, started now; submission and
        // guest-visible fences wait for it (Scheduler::WaitHostCopies).
        static const bool inline_draw_args = [] {
            const char* value = std::getenv("SOTC_INLINE_DRAW_ARGS");
            return value && std::string_view(value) == "1";
        }();
        const bool inline_copy = inline_draw_args && caller == BbArenaRuns::Caller::Indirect &&
            (size == sizeof(VkDrawIndirectCommand) || size == sizeof(VkDrawIndexedIndirectCommand));
        if (!inline_copy && !stream_buffer.mapped_data.empty() &&
            !BbToggle::Disabled(BbToggle::DeferredStreamCopies)) {
            if (const auto offset = stream_buffer.Reserve(size, device.GetLimits().uniform_alignment)) {
                SmallGuestCopy({
                    .run = &RunGuestCopy,
                    .context = this,
                    .source = device_addr,
                    .destination = reinterpret_cast<u64>(stream_buffer.mapped_data.data() + *offset),
                    .size = size,
                    .extra = reinterpret_cast<u64>(static_cast<Buffer*>(&stream_buffer)),
                });
                return {&stream_buffer, *offset};
            }
        }
        const auto [data, offset] = stream_buffer.Map(size, device.GetLimits().uniform_alignment);
        memory->CopySparseMemory(device_addr, data, size);
        stream_buffer.Commit();
        if (inline_copy) {
            static u64 inline_records{};
            if (++inline_records == 1 || inline_records % 262144 == 0) {
                fmt::print("SotC inline draw arguments: {} records\n", inline_records);
            }
        }
        return {&stream_buffer, offset};
    }
    const Buffer* arena = FindChunk(device_addr, size);
    static const bool frame_stats = EmulatorSettingsImpl::Flag("BB_FRAME_STATS", false);
    // A successful lookup needs no second arena classification unless collecting frame stats.
    if (!arena || frame_stats) {
        BbArenaRuns::Note(caller, device_addr, size);
    }
    if (!arena) {
        if (demand_backing && size) {
            BbArenaRuns::Range range{};
            if (BbArenaRuns::Containing(device_addr, range)) {
                MaterializeRange(range.start, range.end);
            }
        }
        arena = FindChunk(device_addr, size);
        if (!arena) {
            // bbport: a size-0 request outside the guest memory buffers stopped the game in GetChunk.
            // It reaches no memory: a sink.
            if (size == 0) {
                BbStats::size0_sinks.fetch_add(1, std::memory_order_relaxed);
                return {&write_sink, 0};
            }
            // The legacy arena stops the game here (GetChunk): its end is past all guest memory.
            if (layout != Layout::Legacy) {
                return ObtainMiss(device_addr, size, is_written, is_texel_buffer, note_use);
            }
        }
        arena = GetChunk(device_addr, size);
    }
    if (SotcStageProfile::Enabled()) {
        ++SotcStageProfile::stage_b.bb_arena_hits;
    }
    const u64 first_block = device_addr >> block_shift;
    const u64 last_block = (device_addr + std::max<u32>(size, 1) - 1) >> block_shift;
    EnsureResident(arena, first_block, last_block);
    const u64 uploaded_before =
        stats ? BbStats::buffer_upload_bytes.load(std::memory_order_relaxed) : 0;
    {
        SotcStageProfile::Scope prof_sync(SotcStageProfile::stage_b.cycles_bb_sync);
        SynchronizeMemory(arena, device_addr, size, is_written, is_texel_buffer);
    }
    if (stats) {
        auto& region = Stats().regions[RegionKey(device_addr)];
        ++region.arena_count;
        region.arena_bytes += size;
        region.upload_bytes +=
            BbStats::buffer_upload_bytes.load(std::memory_order_relaxed) - uploaded_before;
    }
    if (is_written) {
        SotcStageProfile::Scope prof_rec(SotcStageProfile::stage_b.cycles_bb_rec_gpu);
        RecordGpuWrite(device_addr, size);
    }
    // bbport: index and vertex reads are not tracked as accesses; every use is (upload hoisting).
    if (note_use) {
        runtime.NoteSubmissionUse(arena, arena->Offset(device_addr), size);
    }
    return {arena, arena->Offset(device_addr)};
}

const RegionManager* BufferCache::RegionManagerFor(VAddr addr, u64 size) const noexcept {
    return memory_tracker->SingleRegion(addr, size);
}

u64 BufferCache::RegionCpuDirtyEpoch(const RegionManager* mgr) noexcept {
    return mgr ? mgr->local_cpu_dirty_epoch.load(std::memory_order_acquire)
               : RegionManager::global_cpu_dirty_epoch.load(std::memory_order_acquire);
}

u64 BufferCache::RegionCpuDirtySubEpoch(const RegionManager* mgr, VAddr addr, u64 size) noexcept {
    return mgr ? mgr->SubEpoch<true>(addr, size)
               : RegionManager::global_cpu_dirty_epoch.load(std::memory_order_acquire);
}

u64 BufferCache::RangeCpuDirtyEpoch(VAddr addr, u64 size) const noexcept {
    return memory_tracker->RangeCpuDirtyEpoch(addr, size);
}

bool BufferCache::TexelBufferPlainMiss(VAddr addr, u32 size) const noexcept {
    if (texture_cache.IsMeta(addr)) {
        return false;
    }
    const auto& miss =
        image_miss_cache[((addr >> 6) ^ size * 0x9E3779B1u) % image_miss_cache.size()];
    return miss.address == addr && miss.size == size &&
           miss.generation == texture_cache.RegistryGeneration();
}

std::pair<const Buffer*, u64> BufferCache::ObtainIndexBuffer(VAddr device_addr, u32 size) {
    return LowOffsetRange(device_addr, size, BbArenaRuns::Caller::Index);
}

std::pair<const Buffer*, u64> BufferCache::ObtainDrawArgumentBuffer(VAddr device_addr, u32 size) {
    return LowOffsetRange(device_addr, size, BbArenaRuns::Caller::Indirect);
}

std::pair<const Buffer*, u64> BufferCache::LowOffsetRange(VAddr device_addr, u32 size,
                                                          BbArenaRuns::Caller caller) {
    const auto [buffer, offset] = ObtainBuffer(device_addr, size, false, false, true, caller);
    // BB_DRAW_OFFSET_LIMIT_MB (tests): a lower limit, so that the copies below run for the
    // retail game's index and argument ranges (all of them below 4.8 GiB).
    static const u64 limit = [] {
        const char* env = std::getenv("BB_DRAW_OFFSET_LIMIT_MB");
        const u64 mb = env ? std::strtoull(env, nullptr, 10) : 0;
        return mb ? std::min<u64>(mb << 20, u64{1} << 32) : u64{1} << 32;
    }();
    if ((offset < limit && size <= limit - offset) || FindChunk(device_addr, size) != buffer) {
        return {buffer, offset};
    }
    // bbport: with BB_ARENA_WINDOWS=1 the encoder draws through a window of the arena at a low
    // offset (Metal::LowOffset) instead; off by default (Metal::CanLowerOffsets, #42).
    if (Metal::CanLowerOffsets(buffer->Ref().buffer)) {
        return {buffer, offset};
    }
    const bool index = caller == BbArenaRuns::Caller::Index;
    // The bytes in the arena are correct, but drawIndexedPrimitives fetches from the
    // wrapped offset (reproduced on M2). Small indices already use the stream buffer;
    // this is why a prop's details can draw while its larger body disappears.
    // bbport: indirectBufferOffset wraps the same way (32 bits).
    if (!IsRegionGpuModified(device_addr, size)) {
        (index ? BbStats::index_copies_cpu : BbStats::indirect_copies_cpu)
            .fetch_add(1, std::memory_order_relaxed);
        return ObtainBufferForImage(device_addr, size);
    }
    // A CPU copy would discard GPU-produced indices. Copy in command order instead,
    // using the staging pool's retirement ticks to keep the range alive through the draw.
    (index ? BbStats::index_copies_gpu : BbStats::indirect_copies_gpu)
        .fetch_add(1, std::memory_order_relaxed);
    const auto staging = staging_pool.Request(size, MemoryType::DeviceLocal, 16);
    const BufferCopy copy{offset, staging.offset, size};
    runtime.CopyBuffer(*buffer, *staging.buffer, std::span{&copy, 1});
    return {staging.buffer, staging.offset};
}

std::pair<const Buffer*, u64> BufferCache::ObtainBufferForImage(VAddr device_addr, u32 size) {
    if (IsRegionGpuModified(device_addr, size)) {
        return ObtainBuffer(device_addr, size, false, false, true, BbArenaRuns::Caller::Image);
    }
    return StagingCopy(device_addr, size);
}

std::pair<const Buffer*, u64> BufferCache::ObtainMiss(VAddr device_addr, u32 size, bool is_written,
                                                      bool is_texel_buffer, bool note_use) {
    const u64 n = misses.fetch_add(1, std::memory_order_relaxed);
    const VAddr end = device_addr + size;
    const auto* chunk = chunks.FindContaining(device_addr);
    const auto* next = chunks.NextAfter(device_addr);
    if (chunk && end <= chunk->start + chunk->buffer->SizeBytes() && (!next || end <= next->start)) {
        // Past the run, the guard: zeros, as memory the PS4's GPU has not mapped (only the run's
        // part is synchronized and marked GPU-written).
        if (n < 16) {
            std::printf("GPU arena: request %#llx + %u bytes ends %llu bytes past its buffer's run "
                        "(%s): bound with the guard\n",
                        static_cast<unsigned long long>(device_addr), size,
                        static_cast<unsigned long long>(end - chunk->end),
                        is_written ? "written" : "read");
        }
        const auto* arena = chunk->buffer;
        const u32 in_run = static_cast<u32>(chunk->end - device_addr);
        EnsureResident(arena, device_addr >> block_shift,
                       (device_addr + in_run - 1) >> block_shift);
        SynchronizeMemory(arena, device_addr, in_run, is_written, is_texel_buffer);
        if (is_written) {
            RecordGpuWrite(device_addr, in_run);
        }
        if (note_use) {
            runtime.NoteSubmissionUse(arena, arena->Offset(device_addr), size);
        }
        return {arena, arena->Offset(device_addr)};
    }
    if (demand_backing && (is_written || IsRegionGpuModified(device_addr, size))) {
        BbArenaRuns::Range run{};
        ASSERT_MSG(!BbArenaRuns::Containing(device_addr, run) || end > run.end,
                   "Mapped GPU data at {:#x}..{:#x} requires persistent backing", device_addr, end);
    }
    if (n < 16) {
        std::printf("GPU arena: request %#llx + %u bytes (%s) outside the guest memory buffers: "
                    "%s\n",
                    static_cast<unsigned long long>(device_addr), size,
                    is_written ? "written" : "read",
                    is_written ? "a scratch range" : "a copy of the guest bytes");
    }
    if (is_written) {
        const auto scratch = staging_pool.Request(size, MemoryType::DeviceLocal,
                                                  device.GetLimits().storage_alignment);
        return {scratch.buffer, scratch.offset};
    }
    return StagingCopy(device_addr, size);
}

std::pair<const Buffer*, u64> BufferCache::StagingCopy(VAddr device_addr, u32 size) {
    const auto staging = staging_pool.Request(size, VideoCore::MemoryType::HostUncached,
                                              device.GetLimits().storage_alignment);
    if (!BbToggle::Disabled(BbToggle::DeferredUploads)) {
        // bbport: texture data is copied on the copy threads (streaming: 100+ MB per frame);
        // the upload reads the staging only after submission, which waits for the copies.
        constexpr u64 Chunk = 1_MB;
        for (u64 offset = 0; offset < staging.size; offset += Chunk) {
            const BbCopy::Item item{
                .run = &RunGuestCopy,
                .context = this,
                .source = device_addr + offset,
                .destination = reinterpret_cast<u64>(staging.mapped + offset),
                .size = std::min(Chunk, staging.size - offset),
                .extra = reinterpret_cast<u64>(staging.buffer),
            };
            if (staging.size < Chunk) {
                SmallGuestCopy(item);
            } else {
                BbCopy::Async([item] { item.run(item); });
            }
        }
        return {staging.buffer, staging.offset};
    }
    memory->CopySparseMemory(device_addr, staging.mapped, staging.size);
    return {staging.buffer, staging.offset};
}

bool BufferCache::IsRegionCpuModified(VAddr addr, size_t size) {
    return memory_tracker->IsRegionCpuModified(addr, size);
}

bool BufferCache::IsRegionCpuModifiedSafe(VAddr addr, size_t size) {
    return memory_tracker->IsRegionCpuModifiedSafe(addr, size);
}

bool BufferCache::IsRegionGpuModified(VAddr addr, size_t size) {
    return memory_tracker->IsRegionGpuModified(addr, size);
}

bool BufferCache::TryReplaceFromCpu(VAddr address, const void* data, u64 size) {
    if (!size) return true;
    const VAddr end = address + size;
    const VAddr first_page = Common::AlignDown(address, VAddr{TRACKER_BYTES_PER_PAGE});
    const VAddr past_last_page = Common::AlignUp(end, VAddr{TRACKER_BYTES_PER_PAGE});
    bool pending_neighbour = false;
    gpu_modified_ranges.ForEachInRange(first_page, past_last_page - first_page,
                                       [&](VAddr start, VAddr stop) {
        pending_neighbour |= start < address || stop > end;
    });
    if (pending_neighbour || !memory->TryWriteBacking(reinterpret_cast<void*>(address), data, size)) {
        return false;
    }
    ClearAliasCopiesOverlapping(address, size);
    gpu_modified_ranges.Subtract(address, size);
    ++gpu_write_memo_gen;
    memory_tracker->UnmarkRegionAsGpuModified(address, size);
    memory_tracker->MarkRegionAsCpuModified(address, size);
    return true;
}

bool BufferCache::TryFillThroughFromCpu(VAddr address, const void* data, u64 size, u32 fill_word,
                                        bool uniform_word) {
    if (TryReplaceFromCpu(address, data, size)) {
        return true;
    }
    if (!size || !memory->TryWriteBacking(reinterpret_cast<void*>(address), data, size)) {
        return false;
    }
    const auto [dst_buf, dst_offset] =
        ObtainBuffer(address, static_cast<u32>(size), false, false, false, BbArenaRuns::Caller::Hle);
    if (uniform_word && size >= 4_KB && !runtime.GetScheduler().IsRendering()) {
        runtime.FillBuffer(*dst_buf, dst_offset, size, fill_word);
    } else {
        const auto staging = staging_pool.Request(size, MemoryType::HostUncached,
                                                  device.GetLimits().storage_alignment);
        std::memcpy(staging.mapped, data, size);
        const std::array<BufferCopy, 1> copies{BufferCopy{
            .src_offset = staging.offset,
            .dst_offset = dst_offset,
            .size = size,
        }};
        if (!runtime.HoistCopy(staging.buffer, dst_buf, copies)) {
            runtime.CopyBuffer(*staging.buffer, *dst_buf, copies);
        }
    }
    runtime.NoteSubmissionUse(dst_buf, dst_offset, size);
    ClearAliasCopiesOverlapping(address, size);
    gpu_modified_ranges.Subtract(address, size);
    ++gpu_write_memo_gen;
    const VAddr first_page = Common::AlignDown(address, VAddr{TRACKER_BYTES_PER_PAGE});
    const VAddr past_last_page = Common::AlignUp(address + size, VAddr{TRACKER_BYTES_PER_PAGE});
    for (VAddr page = first_page; page < past_last_page; page += TRACKER_BYTES_PER_PAGE) {
        if (!gpu_modified_ranges.Intersects(page, TRACKER_BYTES_PER_PAGE)) {
            memory_tracker->UnmarkRegionAsGpuModified(page, TRACKER_BYTES_PER_PAGE);
        }
    }
    return true;
}

void BufferCache::ProcessFaultBuffer() {
    if (fault_manager) {
        fault_manager->ProcessFaultBuffer();
    }
}

void BufferCache::SynchronizeDmaBuffers() {
    if (!bda_pagetable_buffer) {
        return; // BB_DIRECT_MEMORY_ACCESS is off: no shader reaches memory by address
    }
    for (const auto& range : resident_ranges) {
        const VAddr device_addr = range.start << block_shift;
        const u64 size = (range.end - range.start) << block_shift;
        SynchronizeMemory(GetChunk(device_addr, size), device_addr, size, false, false);
    }
}

const Buffer* BufferCache::GetChunk(VAddr device_addr, u64 size) {
    const auto* chunk = chunks.Find(device_addr, size);
    ASSERT_MSG(chunk,
               "GPU buffer {:#x}..{:#x} outside the macOS guest arena (ends at {:#x}; limited by "
               "this Mac's largest Metal buffer)",
               device_addr, device_addr + std::max<u64>(size, 1) - 1, mac_arena_end);
    // bbport: how much of the arena the game reaches (the arena's sizing).
    const u64 end = Common::AlignUp(device_addr + std::max<u64>(size, 1), u64{block_size}) -
                    MacArenaBase;
    const u64 steps = (end + (256_MB - 1)) / 256_MB;
    u64 seen = arena_high_steps.load(std::memory_order_relaxed);
    while (steps > seen &&
           !arena_high_steps.compare_exchange_weak(seen, steps, std::memory_order_relaxed)) {
    }
    if (steps > seen) {
        std::printf("GPU arena: the game reached %.2f GiB of the %.1f GiB arena\n",
                    double(steps * 256_MB) / double(1_GB),
                    double(mac_arena_end - MacArenaBase) / double(1_GB));
    }
    return chunk->buffer;
}

const Buffer* BufferCache::FindChunk(VAddr device_addr, u64 size) const {
    const auto* chunk = chunks.Find(device_addr, size);
    return chunk ? chunk->buffer : nullptr;
}

void BufferCache::EnsureResident(const Buffer* arena, u64 first_block, u64 last_block) {
    if (!bda_pagetable_buffer) {
        return; // the arena is fully backed; only the page table (direct memory access) is filled
    }
    u32 resident_blocks{};
    IntervalList bind_ranges;
    resident_ranges.ForEachGap(first_block, last_block + 1, [&](u64 start, u64 end) {
        resident_blocks += end - start;
        bind_ranges.Add({start, end});
    });

    if (bind_ranges.Empty()) {
        return;
    }
    BbStats::Timer timer{BbStats::t_resident};
    // The arena is fully backed: residency only fills the BDA page table.
    boost::container::small_vector<BufferCopy, 8> copies;
    const auto staging = staging_pool.Request(resident_blocks * sizeof(u64),
                                              MemoryType::HostUncached, sizeof(u64));
    auto* bda_addrs = reinterpret_cast<u64*>(staging.mapped);
    u64 offset = staging.offset;
    for (const auto& range : bind_ranges) {
        resident_ranges.Add({range.start, range.end});
        const u64 resource_offset = (range.start << block_shift) - arena->cpu_addr;
        for (u64 block = range.start; block < range.end; ++block) {
            *(bda_addrs++) =
                arena->GpuAddress() + resource_offset + ((block - range.start) << block_shift);
        }
        const u64 copy_size = (range.end - range.start) * sizeof(u64);
        copies.emplace_back(offset, range.start * sizeof(u64), copy_size);
        offset += copy_size;
    }
    runtime.CopyBuffer(*staging.buffer, *bda_pagetable_buffer, copies);
    BbStats::dma_first_touches.fetch_add(1, std::memory_order_relaxed);
}

bool BufferCache::SynchronizeMemory(const Buffer* arena, VAddr device_addr, u32 size,
                                    bool is_written, bool is_texel_buffer) {
    RegionManager* mgr = memory_tracker->SingleRegion(device_addr, size);
    // A clean CPU range still needs readback protection when the GPU is about to write it.
    if (!is_written && mgr && !mgr->has_cpu_dirty.load(std::memory_order_acquire)) {
        if (is_texel_buffer) {
            return SynchronizeMemoryFromImage(arena, device_addr, size);
        }
        return false;
    }
    const u64 cur_cpu_epoch =
        mgr ? mgr->SubEpoch<true>(device_addr, size)
            : memory_tracker->RangeCpuDirtyEpoch(device_addr, size);
    const u64 cur_gpu_unmark =
        !is_written ? 0
                    : (mgr ? mgr->SubEpoch<false>(device_addr, size)
                           : memory_tracker->RangeGpuUnmarkEpoch(device_addr, size));
    SyncMemoEntry* memo = nullptr;
    if (!RegionManager::HotPagesEnabled()) {
        const size_t bucket =
            (((device_addr >> 4) ^ (u64(size) * 0x9E3779B97F4A7C15ULL) ^ u64(is_written)) &
             ((SyncMemoSize / 2) - 1)) * 2;
        auto* pair = &sync_memo[bucket];
        for (size_t w = 0; w < 2; ++w) {
            auto& entry = pair[w];
            if (entry.valid && entry.addr == device_addr && entry.size == size &&
                entry.is_written == (is_written ? 1 : 0) && entry.mgr == mgr &&
                entry.cpu_epoch == cur_cpu_epoch &&
                (!is_written || entry.gpu_unmark_epoch == cur_gpu_unmark)) {
                entry.last_use = ++sync_memo_use;
                if (SotcStageProfile::Enabled()) {
                    SotcStageProfile::sync_memo_hit.fetch_add(1, std::memory_order_relaxed);
                }
                if (is_texel_buffer && !is_written) {
                    return SynchronizeMemoryFromImage(arena, device_addr, size);
                }
                return false;
            }
        }
        if (SotcStageProfile::Enabled()) {
            SotcStageProfile::sync_memo_miss.fetch_add(1, std::memory_order_relaxed);
            if (is_written) {
                SotcStageProfile::sync_miss_wr.fetch_add(1, std::memory_order_relaxed);
            }
            if (!mgr) {
                SotcStageProfile::sync_miss_nullmgr.fetch_add(1, std::memory_order_relaxed);
            }
        }
        memo = pair[0].last_use <= pair[1].last_use ? &pair[0] : &pair[1];
    }
    boost::container::small_vector<BufferCopy, 4> copies;
    size_t total_size_bytes{};
    const Buffer* src_buffer{};
    memory_tracker->ForEachUploadRange(
        device_addr, size, is_written,
        [&](u64 addr, u64 size) {
            copies.emplace_back(total_size_bytes, addr, size);
            total_size_bytes += size;
        },
        [&] {
            if (SotcStageProfile::Enabled() && !copies.empty()) {
                SotcStageProfile::sync_upload_calls.fetch_add(1, std::memory_order_relaxed);
            }
            src_buffer = UploadCopies(arena, copies, total_size_bytes);
        });
    if (src_buffer && !runtime.HoistCopy(src_buffer, arena, copies)) {
        runtime.CopyBuffer(*src_buffer, *arena, copies);
    }
    if (memo) {
        // A write fault can arrive after the upload scan. Keep the epochs from before the
        // scan so a later binding rechecks any CPU write or GPU unmark that raced with it.
        *memo = {device_addr,
                 size,
                 u8(is_written ? 1 : 0),
                 1,
                 mgr,
                 cur_cpu_epoch,
                 cur_gpu_unmark,
                 ++sync_memo_use};
    }
    if (is_texel_buffer && !is_written) {
        return SynchronizeMemoryFromImage(arena, device_addr, size);
    }
    return false;
}

const Buffer* BufferCache::UploadCopies(const Buffer* arena, std::span<BufferCopy> copies,
                                        size_t total_size_bytes) {
    if (copies.empty()) {
        return nullptr;
    }
    BbStats::buffer_upload_bytes.fetch_add(total_size_bytes, std::memory_order_relaxed);
    const auto staging = staging_pool.Request(total_size_bytes, MemoryType::HostUncached,
                                              device.GetLimits().storage_alignment);
    // bbport: the guest memory is copied into staging on the copy threads, started now in
    // groups of about 1 MiB; submission and guest-visible fences wait for them
    // (Scheduler::WaitHostCopies).
    if (!BbToggle::Disabled(BbToggle::DeferredUploads) && total_size_bytes < 1_MB) {
        // Small uploads join the calling thread's batch.
        for (auto& copy : copies) {
            SmallGuestCopy({
                .run = &RunGuestCopy,
                .context = this,
                .source = copy.dst_offset,
                .destination = reinterpret_cast<u64>(staging.mapped + copy.src_offset),
                .size = copy.size,
                .extra = reinterpret_cast<u64>(staging.buffer),
            });
            copy.src_offset += staging.offset;
            copy.dst_offset -= arena->cpu_addr;
        }
        return staging.buffer;
    }
    if (!BbToggle::Disabled(BbToggle::DeferredUploads)) {
        struct HostCopy {
            VAddr source;
            u8* destination;
            u64 size;
        };
        using Group = boost::container::small_vector<HostCopy, 8>;
        auto group = std::make_shared<Group>();
        u64 group_bytes = 0;
        const auto launch = [&] {
            BbCopy::Async([group, memory = memory] {
                for (const auto& copy : *group) {
                    memory->CopySparseMemory(copy.source, copy.destination, copy.size);
                }
            });
        };
        for (auto& copy : copies) {
            group->push_back({copy.dst_offset, staging.mapped + copy.src_offset, copy.size});
            group_bytes += copy.size;
            copy.src_offset += staging.offset;
            copy.dst_offset -= arena->cpu_addr;
            if (group_bytes >= 1_MB) {
                launch();
                group = std::make_shared<Group>();
                group_bytes = 0;
            }
        }
        if (!group->empty()) {
            launch();
        }
        return staging.buffer;
    }
    const auto copy = [&](std::size_t i) {
        memory->CopySparseMemory(copies[i].dst_offset, staging.mapped + copies[i].src_offset,
                                 copies[i].size);
    };
    if (total_size_bytes >= 2_MB && copies.size() > 1) {
        BbCopy::ParallelFor(copies.size(), copy);
    } else {
        for (std::size_t i = 0; i < copies.size(); ++i) {
            copy(i);
        }
    }
    for (auto& copy : copies) {
        copy.src_offset += staging.offset;
        copy.dst_offset -= arena->cpu_addr;
    }
    return staging.buffer;
}

bool BufferCache::SynchronizeMemoryFromImage(const Buffer* arena, VAddr device_addr, u32 size) {
    if (auto type = texture_cache.IsMeta(device_addr)) {
        if (*type == TextureCache::MetaType::HTile) {
            static constexpr u32 ZmaskUncompressed = 0xf;
            runtime.FillBuffer(*arena, arena->Offset(device_addr), size, ZmaskUncompressed);
            return true;
        } else {
            LOG_WARNING(Render_Vulkan, "Unhandled metadata type {}", magic_enum::enum_name(*type));
        }
    }
    // bbport: most texel buffers alias no image; remember misses until images change.
    const u64 generation = texture_cache.RegistryGeneration();
    auto& miss = image_miss_cache[((device_addr >> 6) ^ size * 0x9E3779B1u) % image_miss_cache.size()];
    if (miss.address == device_addr && miss.size == size && miss.generation == generation &&
        !BbToggle::Disabled(BbToggle::TextureBindingMemo)) {
        return false;
    }
    const ImageId image_id = texture_cache.FindImageFromRange(device_addr, size);
    if (!image_id) {
        miss = {device_addr, size, generation};
        return false;
    }
    // bbport: the lookups above only read what the texture binding helper leaves alone; the
    // copy below changes image state, so the helper finishes first.
    runtime.BeforeImageAccess();
    Image& image = texture_cache.GetImage(image_id);
    ASSERT_MSG(device_addr == image.info.guest_address,
               "Texel buffer aliases image subresources {:x} : {:x}", device_addr,
               image.info.guest_address);
    const u64 arena_offset = arena->Offset(device_addr);
    boost::container::small_vector<vk::BufferImageCopy, 8> buffer_copies;
    for (u32 mip = 0; mip < image.info.resources.levels; mip++) {
        const auto& mip_info = image.info.mips_layout[mip];
        const u32 width = std::max(image.info.size.width >> mip, 1u);
        const u32 height = std::max(image.info.size.height >> mip, 1u);
        const u32 depth = std::max(image.info.size.depth >> mip, 1u);
        if (arena_offset + mip_info.offset + mip_info.size > arena->size_bytes) {
            break;
        }
        buffer_copies.push_back(vk::BufferImageCopy{
            .bufferOffset = mip_info.offset,
            .bufferRowLength = mip_info.pitch,
            .bufferImageHeight = mip_info.height,
            .imageSubresource{
                .aspectMask = image.info.props.is_depth ? vk::ImageAspectFlagBits::eDepth
                                                        : vk::ImageAspectFlagBits::eColor,
                .mipLevel = mip,
                .baseArrayLayer = 0,
                .layerCount = image.info.resources.layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {width, height, depth},
        });
    }
    if (buffer_copies.empty()) {
        return false;
    }
    auto& tile_manager = texture_cache.GetTileManager();
    tile_manager.TileImage(image, buffer_copies, arena, arena_offset);
    return true;
}

} // namespace VideoCore
