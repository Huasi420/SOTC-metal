// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <unistd.h>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <vector>
#include "shader_recompiler/info.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_shader_hle.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_encoder.h"
#include "video_core/renderer_metal/mtl_host_kernel.h"
#include "video_core/renderer_metal/mtl_shader.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/host_shaders/buffer_multi_copy_comp.h"
#include "bbport_toggles.h"
#include "video_core/renderer_vulkan/vk_frame_capture.h"
#include "video_core/renderer_vulkan/vk_gpu_profiler.h"

extern std::unique_ptr<AmdGpu::Liverpool> liverpool;
extern "C" int runtime_memory_read_backing(uintptr_t, void*, uint64_t);
extern "C" uint64_t runtime_memory_clamp(uintptr_t, uint64_t);

namespace Vulkan {

static constexpr u64 COPY_SHADER_HASH = 0xfefebf9f;

// bbport: the copy shader runs ~57 times per frame with ~1024 small ranges each. As one
// vkCmdCopyBuffer with that many regions it cost ~37 ns of GPU time per range (~2.1 ms per
// frame) plus the recording; buffer_multi_copy.comp copies all ranges in one dispatch.
// Prepared (checks, region table in the stream buffer) where the copy is issued, recorded then
// or, deferred to the end of the render pass, later in the same submission.
struct MultiCopyPlan {
    u64 src_min = 0, dst_min = 0, src_size = 0, dst_size = 0;
    Metal::BufferRef table{};
    u32 count = 0;
};

static const Metal::HostKernel& MultiCopyKernel(Metal::Device& device) {
    // The kernel indexes its runtime arrays without .length(): no buffer-size table is needed.
    static const Metal::HostKernel kernel =
        Metal::BuildHostKernel(device, BUFFER_MULTI_COPY_COMP, {}, "buffer_multi_copy");
    return kernel;
}

static bool PrepareMultiCopy(Rasterizer& rasterizer, std::span<const VideoCore::BufferCopy> copies,
                             MultiCopyPlan& plan) {
    if (copies.size() < 8 || BbToggle::Disabled(BbToggle::MultiCopyShader)) {
        return false;
    }
    u64 src_min = ~0ull, src_max = 0, dst_min = ~0ull, dst_max = 0;
    for (const auto& copy : copies) {
        if ((copy.src_offset | copy.dst_offset | copy.size) & 3) {
            return false; // dword copies only
        }
        src_min = std::min(src_min, copy.src_offset);
        src_max = std::max(src_max, copy.src_offset + copy.size);
        dst_min = std::min(dst_min, copy.dst_offset);
        dst_max = std::max(dst_max, copy.dst_offset + copy.size);
    }
    auto& device = rasterizer.GetRuntime().GetDevice();
    const u64 align = device.GetLimits().storage_alignment;
    src_min = Common::AlignDown(src_min, align);
    dst_min = Common::AlignDown(dst_min, align);
    if (!MultiCopyKernel(device).pipeline) {
        return false; // no kernel: CopyBuffer instead of a dispatch without a pipeline
    }

    // The region table goes into the stream buffer (host writes, visible at submission).
    thread_local std::vector<u32> regions;
    regions.resize(copies.size() * 4);
    for (size_t i = 0; i < copies.size(); ++i) {
        regions[i * 4 + 0] = static_cast<u32>((copies[i].src_offset - src_min) / 4);
        regions[i * 4 + 1] = static_cast<u32>((copies[i].dst_offset - dst_min) / 4);
        regions[i * 4 + 2] = static_cast<u32>(copies[i].size / 4);
        regions[i * 4 + 3] = 0;
    }
    auto& stream = rasterizer.GetBufferCache().GetStreamBuffer();
    const u64 table_size = regions.size() * sizeof(u32);
    const u64 table_offset = stream.Copy(regions.data(), table_size, align);
    plan = {src_min, dst_min, src_max - src_min, dst_max - dst_min, stream.Ref(table_offset),
            static_cast<u32>(copies.size())};
    return true;
}

static void RecordMultiCopy(Rasterizer& rasterizer, const VideoCore::Buffer* src,
                            const VideoCore::Buffer* dst,
                            std::span<const VideoCore::BufferCopy> copies,
                            const MultiCopyPlan& plan) {
    auto& runtime = rasterizer.GetRuntime();
    auto& scheduler = runtime.GetScheduler();
    const auto& kernel = MultiCopyKernel(runtime.GetDevice());
    if (auto* profiler = GpuProfiler::Get()) {
        profiler->Mark(0xC0B1ull, [] { return std::string{"copy shader HLE: dispatch"}; });
    }
    scheduler.EndRendering();
    // The arena's ordering (Runtime::IsBufferAccessed): waits for the commands that used the
    // ranges. (Exact ranges: the batch spans up to 64 KiB of scattered table entries.)
    Metal::OrderRequest need;
    for (const auto& copy : copies) {
        need |= runtime.IsBufferAccessed(src, copy.src_offset, copy.size) |
                runtime.IsBufferAccessed(dst, copy.dst_offset, copy.size, true);
    }
    runtime.FlushBarriers(need);
    scheduler.Record([pipeline = kernel.pipeline.Get(), src_slot = kernel.buffer_slot[0],
                      dst_slot = kernel.buffer_slot[1], table_slot = kernel.buffer_slot[2],
                      group_size = kernel.local_size, src = src->Ref(plan.src_min),
                      dst = dst->Ref(plan.dst_min), table = plan.table,
                      count = plan.count](Metal::Encoder& e) {
        // Guest memory only (the arena, ordered by the Runtime) and the stream buffer.
        e.SetComputePipeline(pipeline, Metal::Access::Read, Metal::Lane::Copy);
        e.SetBuffer(Metal::Stage::Compute, src_slot, src);
        e.SetBuffer(Metal::Stage::Compute, dst_slot, dst);
        e.SetBuffer(Metal::Stage::Compute, table_slot, table);
        e.SetBytes(Metal::Stage::Compute, Metal::kPushConstantBuffer, &count, sizeof(count));
        e.Dispatch({count, 1, 1}, {group_size[0], group_size[1], group_size[2]});
    });
    runtime.NoteSubmissionUse(src, plan.src_min, plan.src_size);
    runtime.NoteSubmissionUse(dst, plan.dst_min, plan.dst_size);
    for (const auto& copy : copies) {
        runtime.MarkAccess(src, copy.src_offset, copy.size, false);
        runtime.MarkAccess(dst, copy.dst_offset, copy.size, true);
    }
}

static bool MultiCopy(Rasterizer& rasterizer, const VideoCore::Buffer* src,
                      const VideoCore::Buffer* dst, std::span<const VideoCore::BufferCopy> copies) {
    MultiCopyPlan plan;
    if (!PrepareMultiCopy(rasterizer, copies, plan)) {
        return false;
    }
    RecordMultiCopy(rasterizer, src, dst, copies, plan);
    return true;
}

// bbport: copy-shader copies issued inside a render pass wait for the end of the pass instead
// of ending it (~30 passes per frame were split by them, reopened on the same attachments: on
// a tile-based GPU each split stores and reloads every attachment). In Bloodborne they rewrite
// the same entries of one constants table between draws, and nothing in the pass reads those
// entries afterwards (frame traces, docs/FINDINGS.md), so the copies can run after the pass.
// They run in order, right after the pass ends (Scheduler pass-end hook: before the command
// that ended it, and before the submission), or earlier when a command of the pass touches
// their ranges: a read or write of a destination, a write of a source (OrderAccesses). Their
// ranges are marked used in the submission where they were issued, so no later copy or upload
// is hoisted ahead of them. BB_DEFER_COPIES=0: the copies end the pass as before.
namespace {
struct DeferredCopy {
    const VideoCore::Buffer* src;
    const VideoCore::Buffer* dst;
    std::vector<VideoCore::BufferCopy> copies; ///< arena offsets
    bool multi;
    MultiCopyPlan plan;
};
struct Interval {
    const VideoCore::Buffer* buffer;
    u64 begin, end;
};
std::mutex deferred_mutex;
std::vector<DeferredCopy> deferred;
std::vector<Interval> deferred_dst, deferred_src; ///< the pending copies' ranges, merged
std::atomic<bool> any_deferred{false};

bool DeferCopies() {
    static const bool enabled = [] {
        const char* env = std::getenv("BB_DEFER_COPIES");
        return !(env && env[0] == '0');
    }();
    return enabled;
}

void AddIntervals(std::vector<Interval>& set, const VideoCore::Buffer* buffer,
                  std::span<const VideoCore::BufferCopy> copies, bool source) {
    if (copies.empty()) {
        return;
    }
    for (const auto& copy : copies) {
        const u64 begin = source ? copy.src_offset : copy.dst_offset;
        set.push_back({buffer, begin, begin + copy.size});
    }
    std::ranges::sort(set, [](const Interval& a, const Interval& b) {
        return a.buffer != b.buffer ? a.buffer < b.buffer : a.begin < b.begin;
    });
    size_t out = 0;
    for (size_t i = 1; i < set.size(); ++i) {
        if (set[i].buffer == set[out].buffer && set[i].begin <= set[out].end) {
            set[out].end = std::max(set[out].end, set[i].end);
        } else {
            set[++out] = set[i];
        }
    }
    set.resize(out + 1);
}

bool Overlaps(const std::vector<Interval>& set, const VideoCore::Buffer* buffer, u64 begin,
              u64 end) {
    for (const auto& interval : set) {
        if (interval.buffer == buffer && begin < interval.end && interval.begin < end) {
            return true;
        }
    }
    return false;
}
} // namespace

void FlushDeferredCopies(Rasterizer& rasterizer) {
    if (!any_deferred.load(std::memory_order_acquire)) {
        return;
    }
    std::vector<DeferredCopy> list;
    {
        std::scoped_lock lk{deferred_mutex};
        list.swap(deferred);
        deferred_dst.clear();
        deferred_src.clear();
        any_deferred.store(false, std::memory_order_release);
    }
    auto& runtime = rasterizer.GetRuntime();
    for (const auto& d : list) {
        if (d.multi) {
            RecordMultiCopy(rasterizer, d.src, d.dst, d.copies, d.plan);
        } else {
            runtime.CopyBuffer(*d.src, *d.dst, d.copies);
        }
    }
    BbStats::deferred_shader_copies.fetch_add(list.size(), std::memory_order_relaxed);
}

bool DeferredCopiesConflict(const VideoCore::Buffer* buffer, u64 offset, u64 size, bool write) {
    if (!any_deferred.load(std::memory_order_acquire) || size == 0) {
        return false;
    }
    std::scoped_lock lk{deferred_mutex};
    return Overlaps(deferred_dst, buffer, offset, offset + size) ||
           (write && Overlaps(deferred_src, buffer, offset, offset + size));
}

static void Defer(Rasterizer& rasterizer, const VideoCore::Buffer* src,
                  const VideoCore::Buffer* dst, std::span<const VideoCore::BufferCopy> copies) {
    DeferredCopy d{src, dst, {copies.begin(), copies.end()}, false, {}};
    d.multi = PrepareMultiCopy(rasterizer, copies, d.plan);
    auto& runtime = rasterizer.GetRuntime();
    if (!runtime.GetScheduler().IsRendering()) {
        // The stream buffer's wait for space submitted and ended the pass: run it now.
        if (d.multi) {
            RecordMultiCopy(rasterizer, src, dst, copies, d.plan);
        } else {
            runtime.CopyBuffer(*src, *dst, copies);
        }
        return;
    }
    std::scoped_lock lk{deferred_mutex};
    AddIntervals(deferred_dst, dst, copies, false);
    AddIntervals(deferred_src, src, copies, true);
    deferred.push_back(std::move(d));
    any_deferred.store(true, std::memory_order_release);
}

static bool ExecuteCopyShaderHLE(const Shader::Info& info, const AmdGpu::ComputeProgram& cs_program,
                                 Rasterizer& rasterizer) {
    auto& runtime = rasterizer.GetRuntime();
    auto& buffer_cache = rasterizer.GetBufferCache();

    // Copy shader defines three formatted buffers as inputs: control, source, and destination.
    const auto ctl_buf_sharp = info.buffers[0].GetSharp(info);
    const auto src_buf_sharp = info.buffers[1].GetSharp(info);
    const auto dst_buf_sharp = info.buffers[2].GetSharp(info);
    const auto buf_stride = src_buf_sharp.GetStride();

    struct CopyShaderControl {
        u32 dst_idx;
        u32 src_idx;
        u32 end;
    };
    static_assert(sizeof(CopyShaderControl) == 12);
    // bbport: only a corrupted command buffer (load-time overlap, MACOS_BACKLOG) has these:
    // skip the copy rather than end the GPU host.
    if (buf_stride != dst_buf_sharp.GetStride() ||
        ctl_buf_sharp.GetStride() != sizeof(CopyShaderControl)) {
        static std::atomic<u32> reports{0};
        if (reports.fetch_add(1, std::memory_order_relaxed) < 4) {
            std::fprintf(stderr, "GPU: copy shader with inconsistent strides (source %u, "
                                 "destination %u, control %u) skipped (corrupted state?)\n",
                         u32(buf_stride), u32(dst_buf_sharp.GetStride()),
                         u32(ctl_buf_sharp.GetStride()));
        }
        return true;
    }
    const auto ctl_buf = reinterpret_cast<const CopyShaderControl*>(ctl_buf_sharp.base_address);

    static std::vector<VideoCore::BufferCopy> copies;
    copies.clear();
    copies.reserve(cs_program.dim_x);

    for (u32 i = 0; i < cs_program.dim_x; i++) {
        const auto& [dst_idx, src_idx, end] = ctl_buf[i];
        const u32 local_dst_offset = dst_idx * buf_stride;
        const u32 local_src_offset = src_idx * buf_stride;
        const u32 local_size = (end + 1) * buf_stride;
        copies.emplace_back(local_src_offset, local_dst_offset, local_size);
    }

    // bbport: 64 KiB instead of 64 MiB. The copies are a few KiB spread over up to 57 MiB, and
    // each batch synchronizes (uploads, marks GPU-modified) its whole range: GPU time of the copy
    // shader 1.5 -> 0.6 ms/frame, GPU busy 85% -> 77%, frame rate no lower.
    // BB_COPY_MERGE_KB overrides it.
    static const u64 MaxDistanceForMerge = [] {
        const char* env = std::getenv("BB_COPY_MERGE_KB");
        return env ? u64(std::strtoull(env, nullptr, 10)) * 1024 : u64(64_KB);
    }();
    if (FrameCapture::Tracing()) {
        FrameCapture::Trace(fmt::format("S {} stride {} src {:#x} dst {:#x} ctl {:#x}",
                                        cs_program.dim_x, buf_stride, src_buf_sharp.base_address,
                                        dst_buf_sharp.base_address, ctl_buf_sharp.base_address));
    }
    u32 batch_start = 0;
    u32 batch_end = 0;

    while (batch_end < copies.size()) {
        // Place first copy into the current batch
        const auto& copy = copies[batch_start];
        auto src_offset_min = copy.src_offset;
        auto src_offset_max = copy.src_offset + copy.size;
        auto dst_offset_min = copy.dst_offset;
        auto dst_offset_max = copy.dst_offset + copy.size;

        for (++batch_end; batch_end < copies.size(); batch_end++) {
            // Compute new src and dst bounds if we were to batch this copy
            const auto& [src_offset, dst_offset, size] = copies[batch_end];
            auto new_src_offset_min = std::min(src_offset_min, src_offset);
            auto new_src_offset_max = std::max(src_offset_max, src_offset + size);
            if (new_src_offset_max - new_src_offset_min > MaxDistanceForMerge) {
                break;
            }

            auto new_dst_offset_min = std::min(dst_offset_min, dst_offset);
            auto new_dst_offset_max = std::max(dst_offset_max, dst_offset + size);
            if (new_dst_offset_max - new_dst_offset_min > MaxDistanceForMerge) {
                break;
            }

            // We can batch this copy
            src_offset_min = new_src_offset_min;
            src_offset_max = new_src_offset_max;
            dst_offset_min = new_dst_offset_min;
            dst_offset_max = new_dst_offset_max;
        }

        // Obtain buffers for the total source and destination ranges.
        // Mark only the actual copied destination pieces GPU-written, leaving gaps CPU-clean.
        VideoCore::BufferCache::SetCurrentWriteTag(COPY_SHADER_HASH);
        const auto [src_buf, src_buf_offset] = buffer_cache.ObtainBuffer(
            src_buf_sharp.base_address + src_offset_min, src_offset_max - src_offset_min, false,
            false, false, BbArenaRuns::Caller::Hle);
        const auto [dst_buf, dst_buf_offset] = buffer_cache.ObtainBuffer(
            dst_buf_sharp.base_address + dst_offset_min, dst_offset_max - dst_offset_min, false,
            false, false, BbArenaRuns::Caller::Hle);

        // Apply found buffer base.
        const auto vk_copies = std::span{copies}.subspan(batch_start, batch_end - batch_start);
        for (auto& copy : vk_copies) {
            if (copy.size > 0) {
                (void)buffer_cache.ObtainBuffer(dst_buf_sharp.base_address + copy.dst_offset,
                                                copy.size, true, false, false,
                                                BbArenaRuns::Caller::Hle);
            }
            copy.src_offset = copy.src_offset - src_offset_min + src_buf_offset;
            copy.dst_offset = copy.dst_offset - dst_offset_min + dst_buf_offset;
        }
        VideoCore::BufferCache::SetCurrentWriteTag(0);

        // Execute buffer copies.
        LOG_TRACE(Render_Vulkan, "HLE buffer copy: src_size = {}, dst_size = {}",
                  src_offset_max - src_offset_min, dst_offset_max - dst_offset_min);
        // bbport: a copy inside a render pass ended it (~30 per frame at 1080p, reopening the
        // same attachments). Unless its ranges were used earlier in the submission, a small one
        // runs ahead of the submission (hoisted); the others wait for the end of the pass
        // (Defer above). BB_HOIST_UNSAFE=1 hoists them anyway: wrong image, a bound only.
        const bool tracing = FrameCapture::Tracing();
        const bool was_rendering = runtime.GetScheduler().IsRendering();
        const bool src_gpu = tracing && buffer_cache.IsRegionGpuModified(
                                            src_buf_sharp.base_address + src_offset_min,
                                            src_offset_max - src_offset_min);
        const char* path = "inline";
        static const bool unsafe_hoist = std::getenv("BB_HOIST_UNSAFE") != nullptr;
        if (was_rendering && unsafe_hoist) {
            runtime.GetScheduler().RecordHoistedCopy(src_buf->Ref(), dst_buf->Ref(),
                                                     vk_copies, true);
            BbStats::hoisted_shader_copies.fetch_add(1, std::memory_order_relaxed);
            path = "unsafe";
        } else if (was_rendering && vk_copies.size() < 8 &&
                   runtime.HoistCopy(src_buf, dst_buf, vk_copies, true)) {
            BbStats::hoisted_shader_copies.fetch_add(1, std::memory_order_relaxed);
            path = "hoist";
        } else if (was_rendering && DeferCopies() &&
                   !BbToggle::Disabled(BbToggle::DeferredShaderCopies)) {
            Defer(rasterizer, src_buf, dst_buf, vk_copies);
            path = "defer";
        } else if (MultiCopy(rasterizer, src_buf, dst_buf, vk_copies)) {
            path = "multi";
        } else {
            BbStats::inline_shader_copies.fetch_add(1, std::memory_order_relaxed);
            runtime.CopyBuffer(*src_buf, *dst_buf, vk_copies);
        }
        if (tracing) {
            // Absolute guest ranges: the batch's, then each destination range (offset+size from
            // the batch's destination start).
            std::string line = fmt::format(
                "C {} rend {} srcgpu {} src {:#x} {} dst {:#x} {} n {} :",
                path, was_rendering ? 1 : 0, src_gpu ? 1 : 0,
                src_buf_sharp.base_address + src_offset_min, src_offset_max - src_offset_min,
                dst_buf_sharp.base_address + dst_offset_min, dst_offset_max - dst_offset_min,
                vk_copies.size());
            for (const auto& copy : vk_copies) {
                line += fmt::format(" {}+{}", copy.dst_offset - dst_buf_offset, copy.size);
            }
            FrameCapture::Trace(std::move(line));
        }
        runtime.NoteSubmissionUse(src_buf, src_buf_offset, src_offset_max - src_offset_min);
        runtime.NoteSubmissionUse(dst_buf, dst_buf_offset, dst_offset_max - dst_offset_min);
        batch_start = batch_end;
    }

    return true;
}

enum class ReplicateReject : u8 {
    None = 0,
    Pipe,
    Arm,
    CtrlFmt,
    CtrlGpu,
    CtrlRead,
    ShrineFilter,
    SrcGpu,
    BoundsOrMap,
    SrcRead,
    FillFail,
    Count
};

// SotC's table producer repeats a pattern of DWORDs. Match the Vulkan runtime's
// command-ordered CPU path when all three guest ranges are CPU-authoritative.
static bool ExecuteReplicateShaderHLE(const Shader::Info& info,
                                      const AmdGpu::ComputeProgram& program,
                                      Rasterizer& rasterizer, ReplicateReject& rej_reason) {
    rej_reason = ReplicateReject::None;
    static const bool enabled = [] {
        const char* replicate = std::getenv("SOTC_REPLICATE_CPU");
        const char* draw_pipe = std::getenv("BB_DRAW_PIPE");
        const char* pipelined_replicate = std::getenv("SOTC_PIPELINED_REPLICATE");
        const bool replicate_on = replicate && std::strcmp(replicate, "1") == 0;
        const bool draw_pipe_off = draw_pipe && std::strcmp(draw_pipe, "0") == 0;
        const bool pipelined_opt_in =
            pipelined_replicate && std::strcmp(pipelined_replicate, "1") == 0 &&
            draw_pipe && std::strcmp(draw_pipe, "1") == 0;
        return replicate_on && (draw_pipe_off || pipelined_opt_in);
    }();
    if (!enabled || info.buffers.size() < 3 || program.dim_y != 1 || program.dim_z != 1) {
        rej_reason = ReplicateReject::Pipe;
        return false;
    }
    // Diagnostic launchers can preserve the original startup path, then arm one live run.
    static const char* arm_file = std::getenv("SOTC_REPLICATE_CPU_ARM");
    static bool armed = arm_file == nullptr;
    static u32 arm_checks = 0;
    if (!armed) {
        if ((arm_checks++ & 255) != 0 || access(arm_file, F_OK) != 0) {
            rej_reason = ReplicateReject::Arm;
            return false;
        }
        armed = true;
    }
    auto& cache = rasterizer.GetBufferCache();
    const auto control = info.buffers[0].GetSharp(info);
    const auto source = info.buffers[1].GetSharp(info);
    const auto target = info.buffers[2].GetSharp(info);
    const auto dword_buffer = [](const auto& sharp) {
        const u32 stride = sharp.GetStride();
        return (!stride || stride == sizeof(u32)) && sharp.base_address % alignof(u32) == 0;
    };
    if (control.GetSize() < 2 * sizeof(u32) || !dword_buffer(source) || !dword_buffer(target)) {
        rej_reason = ReplicateReject::CtrlFmt;
        return false;
    }
    std::array<u32, 2> params{};
    const bool ctrl_from_ring =
        rasterizer.ReadRingBinding(info, 0, params.data(), sizeof(params));
    if (!ctrl_from_ring) {
        if (!runtime_memory_read_backing(control.base_address, params.data(), sizeof(params))) {
            rej_reason = ReplicateReject::CtrlRead;
            return false;
        }
        if (cache.HasPendingGpuWrite(control.base_address, 2 * sizeof(u32)) &&
            !cache.TryCopyFinishedGpuSubranges(control.base_address,
                                               reinterpret_cast<u8*>(params.data()),
                                               sizeof(params))) {
            rej_reason = ReplicateReject::CtrlGpu;
            return false;
        }
    }
    const u64 count = std::min<u64>({params[0], program.user_data[6], u64(program.dim_x) * 64});
    if (!count) {
        return true;
    }
    const u64 source_count = params[1] ? std::min<u64>(params[1], count) : count;
    const u64 source_bytes = source_count * sizeof(u32);
    const u64 target_bytes = count * sizeof(u32);
    // Diagnostic A/B: keep sub-page table fills on the CPU while leaving larger fills
    // on the original compute path. This does not change the default producer policy.
    static const bool small_tables_only = std::getenv("SOTC_REPLICATE_CPU_SMALL_TABLES") != nullptr;
    if (small_tables_only && target_bytes > 4_KB) {
        rej_reason = ReplicateReject::ShrineFilter;
        return false;
    }
    const VAddr source_address = source.base_address;
    const VAddr target_address = target.base_address;
    // Keep early asset construction on the original GPU path. Mirror only the
    // observed scene descriptor bank and its companion uniform table after arming.
    static const bool shrine_tables = std::getenv("SOTC_SHRINE_TABLE_PRODUCER") != nullptr;
    if (shrine_tables &&
        !(target_address == 0x7042300000 && target_bytes == 4_MB) &&
        !(target_address == 0x7042710110 && target_bytes == 2816)) {
        rej_reason = ReplicateReject::ShrineFilter;
        return false;
    }

    const auto overlaps_target = [&](VAddr address, u64 size) {
        return address < target_address + target_bytes && target_address < address + size;
    };
    if (target_bytes > 8_MB || source_bytes > source.GetSize() || target_bytes > target.GetSize() ||
        overlaps_target(source_address, source_bytes) ||
        overlaps_target(control.base_address, sizeof(params)) ||
        !rasterizer.IsMapped(target_address, target_bytes) ||
        runtime_memory_clamp(target_address, target_bytes) != target_bytes) {
        rej_reason = ReplicateReject::BoundsOrMap;
        return false;
    }
    static thread_local std::vector<u32> table;
    bool src_from_ring = false;
    if (source_bytes <= VideoCore::BufferCache::STREAM_THRESHOLD) {
        if (table.size() < source_count) {
            table.resize(source_count);
        }
        src_from_ring = rasterizer.ReadRingBinding(info, 1, table.data(), source_bytes);
    }
    if (!src_from_ring) {
        const bool pending_source = cache.HasPendingGpuWrite(source_address, source_bytes);
        if (pending_source) {
            static const u64 free_src_max_bytes = []() -> u64 {
                const char* v = std::getenv("SOTC_REPLICATE_FREE_SRC");
                if (v && v[0] == '0') {
                    return 0;
                }
                if (const char* lim = std::getenv("SOTC_REPLICATE_FREE_MAX_BYTES")) {
                    return std::strtoull(lim, nullptr, 10);
                }
                return 400;
            }();
            if (free_src_max_bytes == 0 || source_bytes > free_src_max_bytes ||
                target_bytes > free_src_max_bytes) {
                rej_reason = ReplicateReject::SrcGpu;
                // The GPU owns this input and will execute the dispatch. Copying its guest backing
                // here would only read stale bytes and grow the CPU scratch table.
                return false;
            }
        }
        if (table.size() < source_count) {
            table.resize(source_count);
        }
        if (!runtime_memory_read_backing(source_address, table.data(), source_bytes)) {
            rej_reason = ReplicateReject::SrcRead;
            return false;
        }
        if (pending_source &&
            !cache.TryCopyFinishedGpuSubranges(source_address, reinterpret_cast<u8*>(table.data()),
                                               source_bytes)) {
            if (count == source_count && target_bytes <= 64) {
                const u64 src_tick = cache.GetGpuWriteTick(source_address, source_bytes);
                const u64 cur_tick = rasterizer.GetRuntime().GetScheduler().CurrentTick();
                if (src_tick > 0 && src_tick < cur_tick) {
                    cache.RegisterDeferredAliasCopy(target_address, source_address,
                                                    static_cast<u32>(target_bytes), src_tick);
                }
            }
            rej_reason = ReplicateReject::SrcGpu;
            return false;
        }
    }
    if (table.size() < count) {
        table.resize(count);
    }
    for (u64 filled = source_count; filled < count;) {
        const u64 words = std::min(filled, count - filled);
        std::memcpy(table.data() + filled, table.data(), words * sizeof(u32));
        filled += words;
    }
    const auto* existing = reinterpret_cast<const void*>(target_address);
    if (cache.IsRegionGpuModified(target_address, target_bytes) ||
        std::memcmp(existing, table.data(), target_bytes) != 0) {
        if (!cache.TryFillThroughFromCpu(target_address, table.data(), target_bytes, table[0],
                                         source_count == 1)) {
            rej_reason = ReplicateReject::FillFail;
            return false;
        }
        rasterizer.GetTextureCache().InvalidateMemory(target_address, target_bytes);
    }
    static u64 calls = 0;
    if (++calls == 1 || calls % 256 == 0) {
        std::printf("SotC replicate HLE: %llu accepted dispatches, last dst=%#llx bytes=%llu\n",
                    static_cast<unsigned long long>(calls),
                    static_cast<unsigned long long>(target_address),
                    static_cast<unsigned long long>(target_bytes));
    }
    return true;
}

static bool ExecuteSurfaceQueryShaderHLE(const Shader::Info& info,
                                         const AmdGpu::ComputeProgram& cs_program,
                                         Rasterizer& rasterizer) {
    static const bool enabled = [] {
        const char* v = std::getenv("SOTC_SURFACE_QUERY_HLE");
        return !v || v[0] != '0';
    }();
    if (!enabled || cs_program.dim_x == 0 || cs_program.dim_y == 0 || cs_program.dim_z == 0 ||
        info.buffers.size() != 2 || info.images.size() != 2 || info.samplers.size() != 1 ||
        !info.buffers[0].is_written || info.buffers[0].IsSpecial() ||
        info.buffers[1].buffer_type != Shader::BufferType::Flatbuf) {
        return false;
    }
    const auto flat = info.FlatUserData();
    if (flat.size() < 55) {
        return false;
    }
    const auto dst = info.buffers[0].GetSharp(info);
    constexpr u64 out_bytes = 6 * sizeof(u32);
    if (!dst.base_address || (dst.base_address & 3u) != 0 || dst.GetSize() < out_bytes ||
        !rasterizer.IsMapped(dst.base_address, out_bytes) ||
        runtime_memory_clamp(dst.base_address, out_bytes) != out_bytes) {
        return false;
    }

    auto flat_f = [&](size_t idx) noexcept -> float {
        float v;
        std::memcpy(&v, &flat[idx], sizeof(v));
        return v;
    };
    const float x = flat_f(52);
    const float y = flat_f(53);
    const float z = flat_f(54);
    const float u0 = (flat_f(20) * x) + ((y * flat_f(21)) + ((z * flat_f(22)) + flat_f(23)));
    const float m0 = (flat_f(24) * x) + ((y * flat_f(25)) + ((z * flat_f(26)) + flat_f(27)));
    const float v0 = (flat_f(28) * x) + ((y * flat_f(29)) + ((z * flat_f(30)) + flat_f(31)));
    const bool in_box0 = (0.0f <= u0) && (1.0f >= u0) && (0.0f <= v0) &&
                         (1.0f >= std::max(std::abs(m0), v0));

    static thread_local u64 stat_outbox = 0, stat_bc4_dry = 0, stat_fb_water = 0, stat_fb_init = 0;
    const auto report_stats = [&] {
        const u64 total = stat_outbox + stat_bc4_dry + stat_fb_water + stat_fb_init;
        if (BbStats::enabled && (total == 1 || total == 16 || (total & 255) == 0)) {
            std::printf("SotC surface query HLE: outbox=%llu bc4_dry=%llu fb_water=%llu "
                        "fb_init=%llu (u0=%.3f m0=%.3f v0=%.3f)\n",
                        static_cast<unsigned long long>(stat_outbox),
                        static_cast<unsigned long long>(stat_bc4_dry),
                        static_cast<unsigned long long>(stat_fb_water),
                        static_cast<unsigned long long>(stat_fb_init),
                        double(u0), double(m0), double(v0));
        }
    };

    if (in_box0) {
        const auto sharp0 = info.images[0].GetSharp(info);
        const auto samp0 = info.samplers[0].GetSharp(info);
        const u32 w = sharp0.width + 1;
        const u32 h = sharp0.height + 1;
        const auto clamp_ok = [](AmdGpu::ClampMode m) noexcept {
            return m == AmdGpu::ClampMode::ClampLastTexel || m == AmdGpu::ClampMode::Wrap;
        };
        if (sharp0.GetType() != AmdGpu::ImageType::Color2D ||
            sharp0.GetDataFmt() != AmdGpu::DataFormat::FormatBc4 ||
            sharp0.GetNumberFmt() != AmdGpu::NumberFormat::Unorm ||
            sharp0.base_level != 0 || AmdGpu::CompSwizzle(sharp0.dst_sel_x) != AmdGpu::CompSwizzle::Red ||
            (w & 3u) != 0 || (h & 3u) != 0 || w == 0 || h == 0 || u64(w) * h > 1024u * 1024u ||
            !sharp0.Address() || samp0.force_unnormalized ||
            !clamp_ok(samp0.clamp_x) || !clamp_ok(samp0.clamp_y)) {
            ++stat_fb_init;
            report_stats();
            return false;
        }
        auto& tex_cache = rasterizer.GetTextureCache();
        VideoCore::TextureCache::ImageDesc desc{sharp0, info.images[0]};
        const auto image_id = tex_cache.FindImage(desc);
        if (!image_id) {
            ++stat_fb_init;
            report_stats();
            return false;
        }
        auto& image = tex_cache.GetImage(image_id);
        if (True(image.flags & VideoCore::ImageFlagBits::GpuModified) ||
            image.info.pixel_format != vk::Format::eBc4UnormBlock ||
            image.info.size.width != w || image.info.size.height != h ||
            rasterizer.GetBufferCache().HasPendingGpuWrite(image.info.guest_address,
                                                           image.info.guest_size)) {
            ++stat_fb_init;
            report_stats();
            return false;
        }
        struct MaskCache {
            u64 image_uid{};
            VAddr guest_addr{};
            u32 w{};
            u32 h{};
            u32 row_bytes{};
            u64 ready_tick{};
            bool ready{};
            std::shared_ptr<VideoCore::Buffer> host_buf;
        };
        static thread_local MaskCache mask_cache;
        auto& runtime = rasterizer.GetRuntime();
        auto& scheduler = runtime.GetScheduler();
        const bool dirty_or_changed =
            !mask_cache.host_buf || mask_cache.image_uid != image.image_uid ||
            mask_cache.guest_addr != image.info.guest_address || mask_cache.w != w ||
            mask_cache.h != h || True(image.flags & VideoCore::ImageFlagBits::Dirty);
        if (dirty_or_changed) {
            auto& image_view = tex_cache.FindTexture(image_id, desc);
            void* mtl_tex = image_view.Texture();
            if (!mtl_tex) {
                ++stat_fb_init;
                report_stats();
                return false;
            }
            const u32 row_bytes = (w / 4u) * 8u;
            const u32 total_bytes = row_bytes * (h / 4u);
            auto host_buf = std::make_shared<VideoCore::Buffer>(
                runtime.GetDevice(), VideoCore::MemoryType::HostCached, 0, total_bytes,
                "SotC surface mask CPU cache");
            auto retained_tex = std::make_shared<Metal::Object>(Metal::Object::Retain(mtl_tex));
            scheduler.EndRendering();
            runtime.AccessImage(&image, false);
            scheduler.Record([src = retained_tex->Get(), dst_ref = host_buf->Ref(), w, h,
                              row_bytes, total_bytes](Metal::Encoder& e) {
                e.CopyTextureToBuffer(src, 0, 0, {0, 0, 0}, {w, h, 1}, dst_ref, row_bytes,
                                      total_bytes, Metal::BlitAspect::All);
            });
            scheduler.DeferOperation([retained_tex, host_buf] {});
            mask_cache = {image.image_uid, image.info.guest_address, w, h, row_bytes,
                          scheduler.CurrentTick(), false, host_buf};
            ++stat_fb_init;
            report_stats();
            return false;
        }
        if (!mask_cache.ready) {
            if (mask_cache.ready_tick < scheduler.CurrentTick() &&
                scheduler.IsFree(mask_cache.ready_tick)) {
                mask_cache.ready = true;
            } else {
                ++stat_fb_init;
                report_stats();
                return false;
            }
        }
        const u8* blocks = reinterpret_cast<const u8*>(mask_cache.host_buf->mapped_data.data());
        const u32 row_bytes = mask_cache.row_bytes;
        const auto decode_bc4_unorm = [&](u32 tx, u32 ty) noexcept -> u8 {
            const u32 bx = tx >> 2;
            const u32 by = ty >> 2;
            const u8* blk = blocks + static_cast<size_t>(by) * row_bytes +
                            static_cast<size_t>(bx) * 8u;
            const u32 r0 = blk[0];
            const u32 r1 = blk[1];
            const u32 pixel_idx = ((ty & 3u) << 2) | (tx & 3u);
            u64 bits = 0;
            std::memcpy(&bits, blk + 2, 6);
            const u32 code = static_cast<u32>((bits >> (pixel_idx * 3u)) & 7u);
            if (code == 0) return static_cast<u8>(r0);
            if (code == 1) return static_cast<u8>(r1);
            if (r0 > r1) {
                return static_cast<u8>(((8u - code) * r0 + (code - 1u) * r1 + 3u) / 7u);
            }
            if (code == 6) return 0u;
            if (code == 7) return 255u;
            return static_cast<u8>(((6u - code) * r0 + (code - 1u) * r1 + 2u) / 5u);
        };
        const auto map_coord = [](int c, u32 dim, AmdGpu::ClampMode mode) noexcept -> u32 {
            if (mode == AmdGpu::ClampMode::Wrap) {
                int r = c % static_cast<int>(dim);
                if (r < 0) r += static_cast<int>(dim);
                return static_cast<u32>(r);
            }
            return static_cast<u32>(std::clamp(c, 0, static_cast<int>(dim) - 1));
        };
        const float fx = u0 * static_cast<float>(w) - 0.5f;
        const float fy = v0 * static_cast<float>(h) - 0.5f;
        const int ix = static_cast<int>(std::floor(fx));
        const int iy = static_cast<int>(std::floor(fy));
        const u32 x0 = map_coord(ix, w, samp0.clamp_x);
        const u32 x1 = map_coord(ix + 1, w, samp0.clamp_x);
        const u32 y0 = map_coord(iy, h, samp0.clamp_y);
        const u32 y1 = map_coord(iy + 1, h, samp0.clamp_y);
        // Conservative exact check: if all 4 bilinear neighbors are 255 (1.0f), both point and
        // bilinear sample.x == 1.0f, so (1.0f > sample.x) is guaranteed false.
        if (decode_bc4_unorm(x0, y0) < 255u || decode_bc4_unorm(x1, y0) < 255u ||
            decode_bc4_unorm(x0, y1) < 255u || decode_bc4_unorm(x1, y1) < 255u) {
            ++stat_fb_water;
            report_stats();
            return false;
        }
    }

    // Not over water -> shader sets (_253, _246, _213) = (10000.0f, 10000.0f, 10000.0f).
    constexpr float kFar = 10000.0f;
    const float u1 = (flat_f(32) * kFar) + ((flat_f(33) * kFar) + ((flat_f(34) * kFar) + flat_f(35)));
    const float v1 = (flat_f(36) * kFar) + ((flat_f(37) * kFar) + ((flat_f(38) * kFar) + flat_f(39)));
    if ((0.0f <= u1) && (1.0f >= u1) && (0.0f <= v1) && (1.0f >= v1)) {
        ++stat_fb_water;
        report_stats();
        return false;
    }

    static constexpr std::array<u32, 6> kDryResult = {
        0x461c4000u, // 10000.0f
        3323740160u, // -10000.0f (0xc61c4000u)
        0x461c4000u, // 10000.0f
        0u,          // 0.0f
        1065353216u, // 1.0f (0x3f800000u)
        0u,          // 0.0f
    };
    auto& cache = rasterizer.GetBufferCache();
    std::array<u32, 6> existing{};
    const bool same_backing =
        runtime_memory_read_backing(dst.base_address, existing.data(), sizeof(existing)) &&
        existing == kDryResult;
    if (cache.IsRegionGpuModified(dst.base_address, sizeof(kDryResult)) || !same_backing) {
        if (!cache.TryFillThroughFromCpu(dst.base_address, kDryResult.data(), sizeof(kDryResult),
                                         0, false)) {
            return false;
        }
        rasterizer.GetTextureCache().InvalidateMemory(dst.base_address, sizeof(kDryResult));
    }
    if (in_box0) {
        ++stat_bc4_dry;
    } else {
        ++stat_outbox;
    }
    report_stats();
    return true;
}

static bool ExecuteFrustumCullShaderHLE(const Shader::Info& info,
                                        const AmdGpu::ComputeProgram& cs_program,
                                        Rasterizer& rasterizer) {
    static const bool enabled = [] {
        const char* v = std::getenv("SOTC_FRUSTUM_CULL_HLE");
        const bool on = v && std::string_view(v) == "1";
        if (on) {
            std::printf("SotC frustum cull HLE: enabled (SOTC_FRUSTUM_CULL_HLE=1)\n");
        }
        return on;
    }();
    if (!enabled || cs_program.dim_x == 0 || cs_program.dim_x > 256 || cs_program.dim_y != 1 ||
        cs_program.dim_z != 1 || info.buffers.size() != 7 || !info.images.empty() ||
        info.buffers[6].buffer_type != Shader::BufferType::Flatbuf ||
        info.buffers[0].is_written || info.buffers[1].is_written || info.buffers[2].is_written ||
        info.buffers[3].is_written || !info.buffers[4].is_written || !info.buffers[5].is_written) {
        return false;
    }
    const auto flat = info.FlatUserData();
    if (flat.size() <= 22) {
        return false;
    }
    const u32 dim_x = cs_program.dim_x;
    const u32 n5 = std::min<u32>(dim_x, flat[18]);
    const u32 n6 = std::min<u32>(dim_x, flat[22]);
    if (n5 == 0 && n6 == 0) {
        return true;
    }
    const auto b_cam = info.buffers[0].GetSharp(info);
    const auto b_obj = info.buffers[1].GetSharp(info);
    const auto b_gen = info.buffers[2].GetSharp(info);
    const auto b_alp = info.buffers[3].GetSharp(info);
    const auto b_out5 = info.buffers[4].GetSharp(info);
    const auto b_out6 = info.buffers[5].GetSharp(info);

    static thread_local u64 fc_accept = 0, fc_fb_bounds = 0, fc_fb_fill = 0;
    static thread_local std::array<u64, 4> fc_fb_gpu{};
    const auto report = [&]() {
        const u64 total = fc_accept + fc_fb_bounds + fc_fb_fill + fc_fb_gpu[0] + fc_fb_gpu[1] +
                          fc_fb_gpu[2] + fc_fb_gpu[3];
        if (BbStats::enabled && (total == 1 || (total & 1023) == 0)) {
            std::printf("SotC frustum cull HLE: accepts=%llu fb(gpu=%llu,%llu,%llu,%llu "
                        "bounds=%llu fill=%llu)\n",
                        static_cast<unsigned long long>(fc_accept),
                        static_cast<unsigned long long>(fc_fb_gpu[0]),
                        static_cast<unsigned long long>(fc_fb_gpu[1]),
                        static_cast<unsigned long long>(fc_fb_gpu[2]),
                        static_cast<unsigned long long>(fc_fb_gpu[3]),
                        static_cast<unsigned long long>(fc_fb_bounds),
                        static_cast<unsigned long long>(fc_fb_fill));
        }
    };

    const u64 out5_bytes = u64(n5) * sizeof(u32);
    const u64 out6_bytes = u64(n6) * sizeof(u32);
    if (!b_cam.base_address || (b_cam.base_address & 3u) != 0 || b_cam.GetSize() < 71u * 4u ||
        !b_obj.base_address || (b_obj.base_address & 3u) != 0 || !b_gen.base_address ||
        (b_gen.base_address & 3u) != 0 || !b_alp.base_address || (b_alp.base_address & 3u) != 0 ||
        (n5 && (!b_out5.base_address || (b_out5.base_address & 3u) != 0 ||
                b_out5.GetSize() < out5_bytes ||
                !rasterizer.IsMapped(b_out5.base_address, out5_bytes))) ||
        (n6 && (!b_out6.base_address || (b_out6.base_address & 3u) != 0 ||
                b_out6.GetSize() < out6_bytes ||
                !rasterizer.IsMapped(b_out6.base_address, out6_bytes)))) {
        ++fc_fb_bounds;
        report();
        return false;
    }

    auto& cache = rasterizer.GetBufferCache();
    std::array<u32, 132> cam{};
    const u64 cam_read_bytes = std::min<u64>(b_cam.GetSize(), cam.size() * sizeof(u32));
    bool cam_ok = rasterizer.ReadRingBinding(info, 0, cam.data(), cam_read_bytes);
    if (!cam_ok) {
        if (!runtime_memory_read_backing(b_cam.base_address, cam.data(), cam_read_bytes)) {
            ++fc_fb_bounds;
            report();
            return false;
        }
        if (cache.HasPendingGpuWrite(b_cam.base_address, cam_read_bytes) &&
            !cache.TryCopyFinishedGpuSubranges(b_cam.base_address,
                                               reinterpret_cast<u8*>(cam.data()),
                                               cam_read_bytes)) {
            ++fc_fb_gpu[0];
            report();
            return false;
        }
    }
    const u32 obj_count = cam[0];
    const u32 mask_a = cam[1];
    const u32 num_planes = cam[2];
    const u32 alpha_slot = cam[3];
    const u32 mask_b = cam[70];
    if (num_planes > 16 || (4u + num_planes * 4u) * 4u > cam_read_bytes) {
        ++fc_fb_bounds;
        report();
        return false;
    }

    const u32 active_objs = std::min<u32>(dim_x * 32u, obj_count);
    const u64 obj_bytes = u64(active_objs) * 64u;
    if (obj_bytes > b_obj.GetSize()) {
        ++fc_fb_bounds;
        report();
        return false;
    }
    static thread_local std::vector<u32> obj_buf;
    if (active_objs > 0) {
        obj_buf.resize(static_cast<size_t>(active_objs) * 16u);
        if (!runtime_memory_read_backing(b_obj.base_address, obj_buf.data(), obj_bytes)) {
            ++fc_fb_bounds;
            report();
            return false;
        }
        if (cache.HasPendingGpuWrite(b_obj.base_address, obj_bytes) &&
            !cache.TryCopyFinishedGpuSubranges(b_obj.base_address,
                                               reinterpret_cast<u8*>(obj_buf.data()), obj_bytes)) {
            ++fc_fb_gpu[1];
            report();
            return false;
        }
    }

    const u64 gen_size = b_gen.GetSize();
    const u64 alp_size = b_alp.GetSize();
    const bool gen_has_gpu = cache.HasPendingGpuWrite(b_gen.base_address, gen_size);
    const bool alp_has_gpu = cache.HasPendingGpuWrite(b_alp.base_address, alp_size);

    std::array<u32, 256> out5{};
    std::array<u32, 256> out6{};
    const auto as_f32 = [](u32 u) noexcept -> float {
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };

    for (u32 g = 0; g < dim_x; ++g) {
        u32 bits5 = 0;
        u32 bits6 = 0;
        const u32 base_i = g * 32u;
        const u32 lane_end = base_i < active_objs ? std::min<u32>(32u, active_objs - base_i) : 0u;
        for (u32 lane = 0; lane < lane_end; ++lane) {
            const u32 i = base_i + lane;
            const u32* rec = obj_buf.data() + static_cast<size_t>(i) * 16u;
            if ((mask_a & rec[14]) == 0u || (mask_b & rec[15]) == 0u) {
                continue;
            }
            const u32 id = rec[12];
            const u32 expected_gen = rec[13];
            const u64 gen_off = (u64(id) * 16u + 1u) * sizeof(u32);
            if (gen_off + sizeof(u32) > gen_size) {
                ++fc_fb_bounds;
                report();
                return false;
            }
            u32 actual_gen = 0;
            if (!runtime_memory_read_backing(b_gen.base_address + gen_off, &actual_gen, 4)) {
                ++fc_fb_bounds;
                report();
                return false;
            }
            if (gen_has_gpu &&
                cache.HasPendingGpuWrite(b_gen.base_address + gen_off, 4) &&
                !cache.TryCopyFinishedGpuSubranges(b_gen.base_address + gen_off,
                                                   reinterpret_cast<u8*>(&actual_gen), 4)) {
                ++fc_fb_gpu[2];
                report();
                return false;
            }
            if (expected_gen != actual_gen) {
                continue;
            }
            const float x0 = as_f32(rec[0]);
            const float ex1 = as_f32(rec[1]);
            const float ex2 = as_f32(rec[2]);
            const float x1 = as_f32(rec[3]);
            const float y0 = as_f32(rec[4]);
            const float ey1 = as_f32(rec[5]);
            const float ey2 = as_f32(rec[6]);
            const float y1 = as_f32(rec[7]);
            const float z0 = as_f32(rec[8]);
            const float ez1 = as_f32(rec[9]);
            const float ez2 = as_f32(rec[10]);
            const float z1 = as_f32(rec[11]);

            float ax = x1 - x0;
            float ay = y1 - y0;
            float az = z1 - z0;
            float aw = 1.0f;
            float bx = x0 + x1;
            float by = y0 + y1;
            float bz = z0 + z1;
            float bw = 1.0f;
            u32 inside = 1u;

            for (u32 p = 0; p < num_planes; ++p) {
                const u32 po = 4u + p * 4u;
                const float nx = as_f32(cam[po]);
                const float ny = as_f32(cam[po + 1u]);
                const float nz = as_f32(cam[po + 2u]);
                const float nw = as_f32(cam[po + 3u]);
                const float rad = std::fabs(nz * ez1 + ny * ey1 + nx * ex1) +
                                  std::fabs(nz * ez2 + ny * ey2 + nx * ex2);
                const float d1 = nw * bw + nz * bz + ny * by + nx * bx + rad;
                const float d0 = nw * aw + nz * az + ny * ay + nx * ax + rad;
                const bool p1 = 0.0f <= d1;
                const bool p0 = 0.0f <= d0;
                inside &= (p1 || p0) ? 1u : 0u;
                if (!inside) {
                    break;
                }
                const bool cross = (p1 != p0);
                float t = 0.0f;
                if (cross) {
                    const float denom =
                        nw * (bw - aw) + nz * (bz - az) + ny * (by - ay) + nx * (bx - ax);
                    const float t_raw = (1.0f / denom) * d1;
                    t = std::isnan(t_raw) ? 0.0f : std::clamp(t_raw, 0.0f, 1.0f);
                }
                const float new_ax = (ax - bx) * t + bx;
                const float new_ay = (ay - by) * t + by;
                const float new_az = (az - bz) * t + bz;
                const float new_aw = (aw - bw) * t + bw;
                const bool keep_b = cross && (d1 >= d0);
                const float new_bx = keep_b ? bx : ax;
                const float new_by = keep_b ? by : ay;
                const float new_bz = keep_b ? bz : az;
                const float new_bw = keep_b ? bw : aw;
                ax = new_ax;
                ay = new_ay;
                az = new_az;
                aw = new_aw;
                bx = new_bx;
                by = new_by;
                bz = new_bz;
                bw = new_bw;
            }
            if (!inside) {
                continue;
            }
            const u64 alp_off = (u64(id) * 8u + u64(alpha_slot)) * sizeof(u32);
            if (alp_off + sizeof(u32) > alp_size) {
                ++fc_fb_bounds;
                report();
                return false;
            }
            u32 alpha_bits = 0;
            if (!runtime_memory_read_backing(b_alp.base_address + alp_off, &alpha_bits, 4)) {
                ++fc_fb_bounds;
                report();
                return false;
            }
            if (alp_has_gpu &&
                cache.HasPendingGpuWrite(b_alp.base_address + alp_off, 4) &&
                !cache.TryCopyFinishedGpuSubranges(b_alp.base_address + alp_off,
                                                   reinterpret_cast<u8*>(&alpha_bits), 4)) {
                ++fc_fb_gpu[3];
                report();
                return false;
            }
            const float alpha = as_f32(alpha_bits);
            const bool gt99 = 0.9900000095367431640625f < alpha;
            const bool gt01 = 0.00999999977648258209228515625f < alpha;
            if (gt99 && gt01) {
                bits5 |= (1u << lane);
            }
            if (gt01 && !gt99) {
                bits6 |= (1u << lane);
            }
        }
        if (g < n5) {
            out5[g] = bits5;
        }
        if (g < n6) {
            out6[g] = bits6;
        }
    }

    if (n5 > 0) {
        if (!cache.TryFillThroughFromCpu(b_out5.base_address, out5.data(), out5_bytes, out5[0],
                                         false)) {
            ++fc_fb_fill;
            report();
            return false;
        }
        rasterizer.GetTextureCache().InvalidateMemory(b_out5.base_address, out5_bytes);
    }
    if (n6 > 0) {
        if (!cache.TryFillThroughFromCpu(b_out6.base_address, out6.data(), out6_bytes, out6[0],
                                         false)) {
            ++fc_fb_fill;
            report();
            return false;
        }
        rasterizer.GetTextureCache().InvalidateMemory(b_out6.base_address, out6_bytes);
    }
    ++fc_accept;
    report();
    return true;
}

bool ExecuteShaderHLE(const Shader::Info& info, const AmdGpu::Regs& regs,
                      const AmdGpu::ComputeProgram& cs_program, Rasterizer& rasterizer) {
    switch (info.pgm_hash) {
    case 0xa3f16e0c:
        return ExecuteSurfaceQueryShaderHLE(info, cs_program, rasterizer);
    case 0x4defcf7f:
        return ExecuteFrustumCullShaderHLE(info, cs_program, rasterizer);
    case 0x72738f80: {
        // Compute FillBuffer (memset uint32): srt_flatbuf[18]=start, [19]=count, [20]=value, [23]=limit.
        static const bool fill_hle_enabled = [] {
            const char* value = std::getenv("SOTC_COMPUTE_FILL_HLE");
            return !value || value[0] != '0';
        }();
        if (!fill_hle_enabled || info.buffers.size() < 2 || cs_program.dim_y != 1 ||
            cs_program.dim_z != 1) {
            return false;
        }
        const auto flat = info.FlatUserData();
        if (flat.size() < 24) {
            return false;
        }
        const auto dst_sharp = info.buffers[0].GetSharp(info);
        const u32 start = flat[18];
        const u32 count = flat[19];
        const u32 fill_word = flat[20];
        const u32 limit = flat[23];
        const u64 dispatched = static_cast<u64>(cs_program.dim_x) * 64u;
        const u64 avail = start < limit ? static_cast<u64>(limit - start) : 0u;
        const u64 n = std::min<u64>({count, dispatched, avail});
        if (n == 0) {
            return true;
        }
        const u64 byte_offset = static_cast<u64>(start) * sizeof(u32);
        const u64 byte_size = n * sizeof(u32);
        if (!dst_sharp.base_address || (dst_sharp.base_address & 3u) != 0 ||
            byte_offset + byte_size > dst_sharp.GetSize() || byte_size > 64_MB) {
            return false;
        }
        const VAddr write_addr = dst_sharp.base_address + byte_offset;
        if (!rasterizer.IsMapped(write_addr, byte_size)) {
            return false;
        }
        auto& cache = rasterizer.GetBufferCache();
        static thread_local u64 fill_accepts = 0, fill_gpu_overwrites = 0, fill_fail = 0;
        static const bool skip_on_gpu = [] {
            const char* v = std::getenv("SOTC_COMPUTE_FILL_SKIP_GPU");
            return v && v[0] == '1';
        }();
        const bool had_gpu = cache.HasPendingGpuWrite(write_addr, byte_size);
        if (had_gpu) {
            if (skip_on_gpu) {
                ++fill_gpu_overwrites;
                return false;
            }
            ++fill_gpu_overwrites;
        }
        thread_local std::vector<u32> scratch;
        scratch.assign(static_cast<size_t>(n), fill_word);
        if (!cache.TryFillThroughFromCpu(write_addr, scratch.data(), byte_size, fill_word, true)) {
            ++fill_fail;
            return false;
        }
        ++fill_accepts;
        if (BbStats::enabled && (fill_accepts & 255) == 0) {
            std::printf("SotC FillShaderHLE: accepts=%llu gpu_overwrites=%llu fail=%llu last=%#llx bytes=%llu\n",
                        static_cast<unsigned long long>(fill_accepts),
                        static_cast<unsigned long long>(fill_gpu_overwrites),
                        static_cast<unsigned long long>(fill_fail),
                        static_cast<unsigned long long>(write_addr),
                        static_cast<unsigned long long>(byte_size));
        }
        rasterizer.GetTextureCache().InvalidateMemory(write_addr, byte_size);
        return true;
    }
    case COPY_SHADER_HASH:
        return ExecuteCopyShaderHLE(info, cs_program, rasterizer);
    case 0x50784801: {
        ReplicateReject rej = ReplicateReject::None;
        if (!BbStats::enabled) {
            return ExecuteReplicateShaderHLE(info, cs_program, rasterizer, rej);
        }
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        const bool accepted = ExecuteReplicateShaderHLE(info, cs_program, rasterizer, rej);
        const auto now = Clock::now();
        static thread_local auto window_start = start;
        static thread_local Clock::duration accepted_time{};
        static thread_local Clock::duration rejected_time{};
        static thread_local u64 accepts{};
        static thread_local u64 rejects{};
        static thread_local std::array<u64, static_cast<size_t>(ReplicateReject::Count)> rej_counts{};
        if (accepted) {
            ++accepts;
            accepted_time += now - start;
        } else {
            ++rejects;
            ++rej_counts[static_cast<size_t>(rej)];
            if (rej == ReplicateReject::SrcGpu && info.buffers.size() >= 3) {
                const auto src = info.buffers[1].GetSharp(info);
                const auto dst = info.buffers[2].GetSharp(info);
                static thread_local std::vector<u64> seen_shapes;
                if (rej_counts[static_cast<size_t>(rej)] == 1) {
                    seen_shapes.clear();
                }
                const u64 sig = (u64(cs_program.dim_x) << 32) ^ u64(dst.GetSize()) ^
                                ((dst.base_address & ~0x3FFFULL) << 8);
                if (seen_shapes.size() < 24 &&
                    std::ranges::find(seen_shapes, sig) == seen_shapes.end()) {
                    seen_shapes.push_back(sig);
                    const auto& cache = rasterizer.GetBufferCache();
                    const u64 src_tag = VideoCore::BufferCache::GetLastWriteTag(
                        src.base_address, std::min<u64>(src.GetSize(), 64_MB));
                    const u64 src_tick = cache.GetGpuWriteTick(
                        src.base_address, std::min<u64>(src.GetSize(), 64_MB));
                    const bool src_free = cache.IsGpuWriteFinished(
                        src.base_address, std::min<u64>(src.GetSize(), 64_MB));
                    std::printf("SotC replicate src_gpu #%zu (cnt=%llu): dim_x=%u src=%#llx (%u B, tag=%#llx, tick=%llu, free=%d) dst=%#llx (%u B)\n",
                                seen_shapes.size(),
                                static_cast<unsigned long long>(rej_counts[static_cast<size_t>(rej)]),
                                cs_program.dim_x,
                                static_cast<unsigned long long>(src.base_address), u32(src.GetSize()),
                                static_cast<unsigned long long>(src_tag),
                                static_cast<unsigned long long>(src_tick), src_free ? 1 : 0,
                                static_cast<unsigned long long>(dst.base_address), u32(dst.GetSize()));
                }
            }
            rejected_time += now - start;
        }
        if (now - window_start >= std::chrono::seconds(5)) {
            using Milliseconds = std::chrono::duration<double, std::milli>;
            std::printf("SotC replicate HLE timing: %.0f ms window, %llu accepted in %.2f ms, "
                        "%llu rejected in %.2f ms (arm=%llu fmt=%llu ctrl_gpu=%llu src_gpu=%llu "
                        "bounds=%llu fill=%llu)\n",
                        Milliseconds(now - window_start).count(),
                        static_cast<unsigned long long>(accepts), Milliseconds(accepted_time).count(),
                        static_cast<unsigned long long>(rejects), Milliseconds(rejected_time).count(),
                        static_cast<unsigned long long>(rej_counts[static_cast<size_t>(ReplicateReject::Arm)]),
                        static_cast<unsigned long long>(rej_counts[static_cast<size_t>(ReplicateReject::CtrlFmt)]),
                        static_cast<unsigned long long>(rej_counts[static_cast<size_t>(ReplicateReject::CtrlGpu)]),
                        static_cast<unsigned long long>(rej_counts[static_cast<size_t>(ReplicateReject::SrcGpu)]),
                        static_cast<unsigned long long>(rej_counts[static_cast<size_t>(ReplicateReject::BoundsOrMap)]),
                        static_cast<unsigned long long>(rej_counts[static_cast<size_t>(ReplicateReject::FillFail)]));
            window_start = now;
            accepted_time = rejected_time = {};
            accepts = rejects = 0;
            rej_counts = {};
        }
        return accepted;
    }
    default:
        return false;
    }
}

} // namespace Vulkan
