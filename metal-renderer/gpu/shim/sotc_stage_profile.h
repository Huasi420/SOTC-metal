// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// bbport: opt-in microsecond profiler for Stage A / Stage B / PageManager hotspots (SOTC_STAGE_PROFILE=1).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "bbport_cpu.h"

namespace SotcStageProfile {

inline const bool enabled = [] {
    const char* env = std::getenv("SOTC_STAGE_PROFILE");
    return env && env[0] == '1';
}();

inline bool Enabled() noexcept {
    return enabled;
}

enum ProtectTag : unsigned {
    ProtectOther = 0,
    ProtectPageManagerTrackWrite = 1,
    ProtectPageManagerUntrackWrite = 2,
    ProtectPageManagerTrackRead = 3,
    ProtectPageManagerUntrackRead = 4,
    ProtectTexCache = 5,
    ProtectCount = 6,
};

inline thread_local unsigned tls_protect_tag = ProtectOther;

struct ProtectTagScope {
    unsigned prev;
    explicit ProtectTagScope(unsigned tag) noexcept : prev(tls_protect_tag) {
        if (enabled) {
            tls_protect_tag = tag;
        }
    }
    ~ProtectTagScope() {
        if (enabled) {
            tls_protect_tag = prev;
        }
    }
};

struct WaitBucket {
    std::uint64_t addr{};
    std::uint32_t next_op{};
    std::uint8_t is_compute{};
    std::uint8_t is_mem{};
    std::uint8_t overlap{};
    std::uint8_t pad{};
    std::uint64_t count{};
    std::uint64_t yields{};
    std::uint64_t drains{};
    std::uint64_t drain_fixed{};
    std::uint64_t cycles{};
};

inline constexpr std::size_t NumWaitBuckets = 64;

struct StageAData {
    std::uint64_t gfx_wait_calls{};
    std::uint64_t gfx_wait_mem{};
    std::uint64_t gfx_wait_reg{};
    std::uint64_t gfx_wait_overlap{};
    std::uint64_t gfx_wait_no_overlap{};
    std::uint64_t gfx_wait_fence_would_match{};
    std::uint64_t gfx_wait_no_overlap_drain_fixed{};
    std::uint64_t gfx_wait_yields{};
    std::uint64_t gfx_wait_drain_cycles{};
    std::uint64_t gfx_wait_yield_cycles{};

    std::uint64_t asc_wait_calls{};
    std::uint64_t asc_wait_mem{};
    std::uint64_t asc_wait_overlap{};
    std::uint64_t asc_wait_no_overlap{};
    std::uint64_t asc_wait_no_overlap_drain_fixed{};
    std::uint64_t asc_wait_still_unmet_after_drain{};
    std::uint64_t asc_wait_yields{};
    std::uint64_t asc_wait_drain_cycles{};
    std::uint64_t asc_wait_yield_cycles{};

    std::uint64_t cmd_drains{};
    std::uint64_t cmd_drain_cycles{};

    std::array<WaitBucket, NumWaitBuckets> buckets{};
};

inline StageAData stage_a{};

inline std::atomic<std::uint64_t> tryread_calls{0};
inline std::atomic<std::uint64_t> tryread_empty{0};
inline std::atomic<std::uint64_t> tryread_hit{0};
inline std::atomic<std::uint64_t> tryread_drain_cycles{0};
inline std::atomic<std::uint64_t> ring_alloc_fail{0};
inline std::atomic<std::uint64_t> ring_gpu_mod{0};
inline std::atomic<std::uint64_t> ring_pending_wr{0};
inline std::atomic<std::uint64_t> ring_copied{0};
inline std::atomic<std::uint64_t> sync_memo_hit{0};
inline std::atomic<std::uint64_t> sync_memo_miss{0};
inline std::atomic<std::uint64_t> sync_miss_wr{0};
inline std::atomic<std::uint64_t> sync_miss_nullmgr{0};
inline std::atomic<std::uint64_t> sync_upload_calls{0};

inline void RecordWaitBucket(bool is_compute, bool is_mem, bool overlap, std::uint64_t addr,
                             std::uint32_t next_op, std::uint64_t yields, std::uint64_t drains,
                             bool drain_fixed, std::uint64_t cycles) noexcept {
    if (!enabled) {
        return;
    }
    const std::uint64_t key_addr = is_mem ? (addr & ~0x3full) : addr;
    for (auto& b : stage_a.buckets) {
        if (b.count == 0 || (b.addr == key_addr && b.next_op == next_op &&
                             b.is_compute == is_compute && b.is_mem == is_mem &&
                             b.overlap == overlap)) {
            if (b.count == 0) {
                b.addr = key_addr;
                b.next_op = next_op;
                b.is_compute = is_compute ? 1 : 0;
                b.is_mem = is_mem ? 1 : 0;
                b.overlap = overlap ? 1 : 0;
            }
            ++b.count;
            b.yields += yields;
            b.drains += drains;
            b.drain_fixed += drain_fixed ? 1 : 0;
            b.cycles += cycles;
            return;
        }
    }
}

struct StageBData {
    std::uint64_t frames{};
    std::uint64_t packets{};
    std::uint64_t draws_direct{};
    std::uint64_t draws_indirect{};
    std::uint64_t dispatches{};
    std::uint64_t dispatches_indirect{};
    std::uint64_t dispatches_hle{};
    std::uint64_t dispatches_narrow{};
    std::uint64_t tasks{};

    std::uint64_t cycles_run_packet{};
    std::uint64_t cycles_decode{};
    std::uint64_t cycles_task{};
    std::uint64_t cycles_filter_special{};
    std::uint64_t cycles_draw_direct{};
    std::uint64_t cycles_draw_indirect{};
    std::uint64_t cycles_dispatch{};
    std::uint64_t cycles_dispatch_indirect{};
    std::uint64_t cycles_hle{};
    std::uint64_t cycles_narrow{};

    std::uint64_t cycles_prep_state{};
    std::uint64_t cycles_bind_res{};
    std::uint64_t cycles_bind_bufs{};
    std::uint64_t cycles_bind_texs{};
    std::uint64_t cycles_helper_join{};
    std::uint64_t cycles_sync_dma{};
    std::uint64_t cycles_begin_rend{};
    std::uint64_t cycles_sched_begin_rend{};
    std::uint64_t cycles_resolve_vi{};
    std::uint64_t cycles_indirect_obtain{};
    std::uint64_t cycles_dyn_state{};
    std::uint64_t cycles_order_rec{};
    std::uint64_t cycles_ring_stamp{};

    std::uint64_t cycles_bb_sharp{};
    std::uint64_t cycles_bb_clamp{};
    std::uint64_t cycles_bb_obtain{};
    std::uint64_t cycles_bb_stream{};
    std::uint64_t cycles_bb_sync{};
    std::uint64_t cycles_bb_rec_gpu{};
    std::uint64_t cycles_bb_inval{};
    std::uint64_t bb_calls{};
    std::uint64_t bb_stream_hits{};
    std::uint64_t bb_arena_hits{};
    std::uint64_t bb_compute_calls{};
    std::uint64_t bb_single_hits{};
    std::uint64_t bb_single_misses{};
    std::uint64_t bb_written_slots{};
    std::uint64_t bb_formatted_slots{};
    std::uint64_t ind_cpu_zero{};
    std::uint64_t ind_gpu_mod{};
    std::uint64_t ind_cpu_nonzero{};

    std::uint64_t cycles_bt_set{};
    std::uint64_t cycles_bt_lookup{};
    std::uint64_t cycles_bt_samplers{};
};

inline StageBData stage_b{};

struct ProtectData {
    std::array<std::atomic<std::uint64_t>, ProtectCount> calls{};
    std::array<std::atomic<std::uint64_t>, ProtectCount> revoke_calls{};
    std::array<std::atomic<std::uint64_t>, ProtectCount> pages{};
    std::array<std::atomic<std::uint64_t>, ProtectCount> cycles{};
    std::atomic<std::uint64_t> batch_waits{};
    std::atomic<std::uint64_t> batch_wait_cycles{};
    std::atomic<std::uint64_t> flush_waits{};
    std::atomic<std::uint64_t> flush_wait_cycles{};
    std::atomic<std::uint64_t> deferred_waits{};
    std::atomic<std::uint64_t> deferred_wait_cycles{};
};

inline ProtectData protect{};

inline void RecordProtectWait(std::uint64_t elapsed_cycles, bool is_flush) noexcept {
    if (!enabled) {
        return;
    }
    if (is_flush) {
        protect.flush_waits.fetch_add(1, std::memory_order_relaxed);
        protect.flush_wait_cycles.fetch_add(elapsed_cycles, std::memory_order_relaxed);
    } else {
        protect.batch_waits.fetch_add(1, std::memory_order_relaxed);
        protect.batch_wait_cycles.fetch_add(elapsed_cycles, std::memory_order_relaxed);
    }
}

/// SotC: upload protections waited for by the copy (recording or copy thread), not Stage B.
inline void RecordDeferredProtectWait(std::uint64_t elapsed_cycles) noexcept {
    if (!enabled) {
        return;
    }
    protect.deferred_waits.fetch_add(1, std::memory_order_relaxed);
    protect.deferred_wait_cycles.fetch_add(elapsed_cycles, std::memory_order_relaxed);
}

inline void RecordProtect(std::uint64_t pages, bool revoke, std::uint64_t elapsed_cycles) noexcept {
    if (!enabled) {
        return;
    }
    const unsigned tag = tls_protect_tag < ProtectCount ? tls_protect_tag : ProtectOther;
    protect.calls[tag].fetch_add(1, std::memory_order_relaxed);
    if (revoke) {
        protect.revoke_calls[tag].fetch_add(1, std::memory_order_relaxed);
    }
    protect.pages[tag].fetch_add(pages, std::memory_order_relaxed);
    protect.cycles[tag].fetch_add(elapsed_cycles, std::memory_order_relaxed);
}

struct Scope {
    std::uint64_t& target;
    std::uint64_t start;
    explicit Scope(std::uint64_t& out) noexcept
        : target(out), start(enabled ? bbport::CpuCycles() : 0) {}
    ~Scope() {
        if (enabled) {
            target += bbport::CpuCycles() - start;
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

inline double CycToMs(std::uint64_t cycles) noexcept {
    return bbport::CyclesToNs(cycles) / 1e6;
}

inline void PrintAndReset(double window_s) {
    if (!enabled) {
        return;
    }
    const std::uint64_t f = std::max<std::uint64_t>(1, stage_b.frames);
    const double per_f = 1.0 / double(f);
    std::printf(
        "StageProfile (%.2fs, %llu frames, %llu pkts): StageB total %.2f ms/f "
        "[decode %.2f task %.2f special %.2f draw %.2f(%llu) ind %.2f(%llu) "
        "disp %.2f(%llu) indDisp %.2f(%llu) stamp %.2f]\n",
        window_s, static_cast<unsigned long long>(stage_b.frames),
        static_cast<unsigned long long>(stage_b.packets),
        CycToMs(stage_b.cycles_run_packet) * per_f, CycToMs(stage_b.cycles_decode) * per_f,
        CycToMs(stage_b.cycles_task) * per_f, CycToMs(stage_b.cycles_filter_special) * per_f,
        CycToMs(stage_b.cycles_draw_direct) * per_f,
        static_cast<unsigned long long>(stage_b.draws_direct),
        CycToMs(stage_b.cycles_draw_indirect) * per_f,
        static_cast<unsigned long long>(stage_b.draws_indirect),
        CycToMs(stage_b.cycles_dispatch) * per_f,
        static_cast<unsigned long long>(stage_b.dispatches),
        CycToMs(stage_b.cycles_dispatch_indirect) * per_f,
        static_cast<unsigned long long>(stage_b.dispatches_indirect),
        CycToMs(stage_b.cycles_ring_stamp) * per_f);

    std::printf(
        "  StageB steps (ms/f): prep %.2f bind %.2f [buf %.2f tex %.2f join %.2f dma %.2f] "
        "begRend %.2f schedBeg %.2f vi %.2f indObt %.2f dyn %.2f ordRec %.2f "
        "hle %.2f(%llu) narrow %.2f(%llu)\n",
        CycToMs(stage_b.cycles_prep_state) * per_f, CycToMs(stage_b.cycles_bind_res) * per_f,
        CycToMs(stage_b.cycles_bind_bufs) * per_f, CycToMs(stage_b.cycles_bind_texs) * per_f,
        CycToMs(stage_b.cycles_helper_join) * per_f, CycToMs(stage_b.cycles_sync_dma) * per_f,
        CycToMs(stage_b.cycles_begin_rend) * per_f, CycToMs(stage_b.cycles_sched_begin_rend) * per_f,
        CycToMs(stage_b.cycles_resolve_vi) * per_f, CycToMs(stage_b.cycles_indirect_obtain) * per_f,
        CycToMs(stage_b.cycles_dyn_state) * per_f, CycToMs(stage_b.cycles_order_rec) * per_f,
        CycToMs(stage_b.cycles_hle) * per_f,
        static_cast<unsigned long long>(stage_b.dispatches_hle),
        CycToMs(stage_b.cycles_narrow) * per_f,
        static_cast<unsigned long long>(stage_b.dispatches_narrow));
    std::printf(
        "  BindDetail (ms/f): bb(calls=%llu stream=%llu arena=%llu) [sharp %.2f clamp %.2f "
        "obt %.2f (stream %.2f sync %.2f recGpu %.2f) inval %.2f]; bt [set %.2f lookup %.2f smp %.2f]\n",
        static_cast<unsigned long long>(stage_b.bb_calls / f),
        static_cast<unsigned long long>(stage_b.bb_stream_hits / f),
        static_cast<unsigned long long>(stage_b.bb_arena_hits / f),
        CycToMs(stage_b.cycles_bb_sharp) * per_f, CycToMs(stage_b.cycles_bb_clamp) * per_f,
        CycToMs(stage_b.cycles_bb_obtain) * per_f, CycToMs(stage_b.cycles_bb_stream) * per_f,
        CycToMs(stage_b.cycles_bb_sync) * per_f, CycToMs(stage_b.cycles_bb_rec_gpu) * per_f,
        CycToMs(stage_b.cycles_bb_inval) * per_f, CycToMs(stage_b.cycles_bt_set) * per_f,
        CycToMs(stage_b.cycles_bt_lookup) * per_f, CycToMs(stage_b.cycles_bt_samplers) * per_f);
    std::printf(
        "  OptDiag (window): bb_compute=%llu/f bb_wr=%llu/f bb_fmt=%llu/f single=%llu/%llu ind[zero=%llu nz=%llu gpu=%llu] "
        "ring[ok=%llu allocFail=%llu gpuMod=%llu pendWr=%llu] sync[hit=%llu miss=%llu wr=%llu nullMgr=%llu up=%llu]\n",
        static_cast<unsigned long long>(stage_b.bb_compute_calls / f),
        static_cast<unsigned long long>(stage_b.bb_written_slots / f),
        static_cast<unsigned long long>(stage_b.bb_formatted_slots / f),
        static_cast<unsigned long long>(stage_b.bb_single_hits / f),
        static_cast<unsigned long long>(stage_b.bb_single_misses / f),
        static_cast<unsigned long long>(stage_b.ind_cpu_zero / f),
        static_cast<unsigned long long>(stage_b.ind_cpu_nonzero / f),
        static_cast<unsigned long long>(stage_b.ind_gpu_mod / f),
        static_cast<unsigned long long>(ring_copied.exchange(0, std::memory_order_relaxed) / f),
        static_cast<unsigned long long>(ring_alloc_fail.exchange(0, std::memory_order_relaxed) / f),
        static_cast<unsigned long long>(ring_gpu_mod.exchange(0, std::memory_order_relaxed) / f),
        static_cast<unsigned long long>(ring_pending_wr.exchange(0, std::memory_order_relaxed) / f),
        static_cast<unsigned long long>(sync_memo_hit.exchange(0, std::memory_order_relaxed) / f),
        static_cast<unsigned long long>(sync_memo_miss.exchange(0, std::memory_order_relaxed) / f),
        static_cast<unsigned long long>(sync_miss_wr.exchange(0, std::memory_order_relaxed) / f),
        static_cast<unsigned long long>(sync_miss_nullmgr.exchange(0, std::memory_order_relaxed) / f),
        static_cast<unsigned long long>(sync_upload_calls.exchange(0, std::memory_order_relaxed) / f));

    // Note: stage_a is written sequentially by Stage A and snapshots without locks for diagnostics.
    const auto a = stage_a;
    stage_a.gfx_wait_calls = 0;
    stage_a.gfx_wait_mem = 0;
    stage_a.gfx_wait_reg = 0;
    stage_a.gfx_wait_overlap = 0;
    stage_a.gfx_wait_no_overlap = 0;
    stage_a.gfx_wait_fence_would_match = 0;
    stage_a.gfx_wait_no_overlap_drain_fixed = 0;
    stage_a.gfx_wait_yields = 0;
    stage_a.gfx_wait_drain_cycles = 0;
    stage_a.gfx_wait_yield_cycles = 0;
    stage_a.asc_wait_calls = 0;
    stage_a.asc_wait_mem = 0;
    stage_a.asc_wait_overlap = 0;
    stage_a.asc_wait_no_overlap = 0;
    stage_a.asc_wait_no_overlap_drain_fixed = 0;
    stage_a.asc_wait_still_unmet_after_drain = 0;
    stage_a.asc_wait_yields = 0;
    stage_a.asc_wait_drain_cycles = 0;
    stage_a.asc_wait_yield_cycles = 0;
    stage_a.cmd_drains = 0;
    stage_a.cmd_drain_cycles = 0;
    for (auto& b : stage_a.buckets) {
        b.count = 0;
    }

    const auto tr_calls = tryread_calls.exchange(0, std::memory_order_relaxed);
    const auto tr_empty = tryread_empty.exchange(0, std::memory_order_relaxed);
    const auto tr_hit = tryread_hit.exchange(0, std::memory_order_relaxed);
    const auto tr_drain = tryread_drain_cycles.exchange(0, std::memory_order_relaxed);

    std::printf(
        "  StageA waits (window): gfxWait %llu (mem %llu reg %llu ovl %llu noOvl %llu "
        "fenceMatch %llu noOvlFixed %llu yld %llu drain %.1fms yld %.1fms); "
        "ascWait %llu (mem %llu ovl %llu noOvl %llu noOvlFixed %llu stillUnmet %llu yld %llu "
        "drain %.1fms yld %.1fms); cmdDrains %llu (%.1fms) tryRead %llu [empty %llu hit %llu drain %.1fms]\n",
        static_cast<unsigned long long>(a.gfx_wait_calls),
        static_cast<unsigned long long>(a.gfx_wait_mem),
        static_cast<unsigned long long>(a.gfx_wait_reg),
        static_cast<unsigned long long>(a.gfx_wait_overlap),
        static_cast<unsigned long long>(a.gfx_wait_no_overlap),
        static_cast<unsigned long long>(a.gfx_wait_fence_would_match),
        static_cast<unsigned long long>(a.gfx_wait_no_overlap_drain_fixed),
        static_cast<unsigned long long>(a.gfx_wait_yields), CycToMs(a.gfx_wait_drain_cycles),
        CycToMs(a.gfx_wait_yield_cycles), static_cast<unsigned long long>(a.asc_wait_calls),
        static_cast<unsigned long long>(a.asc_wait_mem),
        static_cast<unsigned long long>(a.asc_wait_overlap),
        static_cast<unsigned long long>(a.asc_wait_no_overlap),
        static_cast<unsigned long long>(a.asc_wait_no_overlap_drain_fixed),
        static_cast<unsigned long long>(a.asc_wait_still_unmet_after_drain),
        static_cast<unsigned long long>(a.asc_wait_yields), CycToMs(a.asc_wait_drain_cycles),
        CycToMs(a.asc_wait_yield_cycles), static_cast<unsigned long long>(a.cmd_drains),
        CycToMs(a.cmd_drain_cycles), static_cast<unsigned long long>(tr_calls),
        static_cast<unsigned long long>(tr_empty), static_cast<unsigned long long>(tr_hit),
        CycToMs(tr_drain));

    std::array<WaitBucket, NumWaitBuckets> sorted = a.buckets;
    std::sort(sorted.begin(), sorted.end(), [](const WaitBucket& x, const WaitBucket& y) {
        return x.cycles > y.cycles;
    });
    std::printf("  StageA top wait buckets:");
    for (int i = 0; i < 6 && sorted[i].count > 0; ++i) {
        const auto& b = sorted[i];
        std::printf(" [%s %s ovl=%u addr=%#llx next=%#x n=%llu y=%llu d=%llu dfix=%llu %.1fms]",
                    b.is_compute ? "asc" : "gfx", b.is_mem ? "mem" : "reg", b.overlap,
                    static_cast<unsigned long long>(b.addr), b.next_op,
                    static_cast<unsigned long long>(b.count),
                    static_cast<unsigned long long>(b.yields),
                    static_cast<unsigned long long>(b.drains),
                    static_cast<unsigned long long>(b.drain_fixed), CycToMs(b.cycles));
    }
    std::printf("\n  Protect callers:");
    static constexpr const char* tag_names[ProtectCount] = {
        "other", "pmTrackW", "pmUntrackW", "pmTrackR", "pmUntrackR", "texCache"};
    for (unsigned t = 0; t < ProtectCount; ++t) {
        const auto c = protect.calls[t].exchange(0, std::memory_order_relaxed);
        const auto rc = protect.revoke_calls[t].exchange(0, std::memory_order_relaxed);
        const auto p = protect.pages[t].exchange(0, std::memory_order_relaxed);
        const auto cyc = protect.cycles[t].exchange(0, std::memory_order_relaxed);
        if (c > 0) {
            std::printf(" %s=%llu(rev=%llu,pg=%llu,%.1fms)", tag_names[t],
                        static_cast<unsigned long long>(c), static_cast<unsigned long long>(rc),
                        static_cast<unsigned long long>(p), CycToMs(cyc));
        }
    }
    const auto bw = protect.batch_waits.exchange(0, std::memory_order_relaxed);
    const auto bwc = protect.batch_wait_cycles.exchange(0, std::memory_order_relaxed);
    const auto fw = protect.flush_waits.exchange(0, std::memory_order_relaxed);
    const auto fwc = protect.flush_wait_cycles.exchange(0, std::memory_order_relaxed);
    const auto dw = protect.deferred_waits.exchange(0, std::memory_order_relaxed);
    const auto dwc = protect.deferred_wait_cycles.exchange(0, std::memory_order_relaxed);
    if (bw > 0 || fw > 0 || dw > 0) {
        std::printf(" batchWait=%llu(%.1fms) flushWait=%llu(%.1fms) deferWait=%llu(%.1fms)",
                    static_cast<unsigned long long>(bw), CycToMs(bwc),
                    static_cast<unsigned long long>(fw), CycToMs(fwc),
                    static_cast<unsigned long long>(dw), CycToMs(dwc));
    }
    std::printf("\n");
    std::fflush(stdout);
    stage_b = {};
}

} // namespace SotcStageProfile
