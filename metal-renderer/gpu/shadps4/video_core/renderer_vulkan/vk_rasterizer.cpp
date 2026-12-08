// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <tuple>
#include <xxhash.h>
#include "video_core/renderer_metal/sotc_readback_check.h"
#include "video_core/renderer_vulkan/ui_composition.h"
#include "bbport_toggles.h"
#include "sotc_stage_profile.h"
#include "bbport_cpu.h"
#include "video_core/renderer_vulkan/vk_frame_capture.h"
#include "common/debug.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "bbport_metalfx.h"
#include "ffx_metal/ffx_metal.h"
#include "bbport_settings.h"
#include "core/memory.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/amdgpu/pm4_cmds.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_pipeline_build.h"
#include "video_core/renderer_metal/vk_to_mtl.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/vk_depth_attachment.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/sotc_lod_stats.h"
#include "video_core/renderer_vulkan/vk_gpu_profiler.h"
#include "bbport_threads.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_hle.h"
#include "video_core/texture_cache/image_view.h"
#include "video_core/texture_cache/texture_cache.h"

extern "C" int runtime_memory_read_backing(uintptr_t, void*, uint64_t);

namespace Vulkan {
static int PassLabels();

static Shader::PushData MakeUserData(const AmdGpu::Regs& regs) {
    // TODO(roamic): Add support for multiple viewports and geometry shaders when ViewportIndex
    // is encountered and implemented in the recompiler.
    Shader::PushData push_data{};
    push_data.xoffset = regs.viewport_control.xoffset_enable ? regs.viewports[0].xoffset : 0.f;
    push_data.xscale = regs.viewport_control.xscale_enable ? regs.viewports[0].xscale : 1.f;
    push_data.yoffset = regs.viewport_control.yoffset_enable ? regs.viewports[0].yoffset : 0.f;
    push_data.yscale = regs.viewport_control.yscale_enable ? regs.viewports[0].yscale : 1.f;
    return push_data;
}

namespace {
Rasterizer* sotc_srt_test_owner = nullptr;
bool sotc_srt_test_armed = false;
bool sotc_srt_test_selected = false;
u32 sotc_srt_wait_count = 0;
u64 sotc_srt_wait_us = 0;
VAddr sotc_srt_descriptor_address = 0;
VAddr sotc_srt_projection_address = 0;
std::array<u32, 50> sotc_srt_projection{};
std::array<u32, 4> sotc_srt_descriptor{};
u32 sotc_srt_words_served = 0;
bool sotc_srt_snapshot_in_selection = false;
bool sotc_srt_corrected_draw = false;
// Three pages observed in the bounded terrain/material/lighting captures. Journal only
// overlapping bindings and DMA writes for this opt-in diagnostic.
struct SotcProducerEvent {
    VAddr address;
    u64 size;
    u64 shader;
    u64 tick;
    const char* kind;
};
struct SotcProducerPage {
    VAddr address;
    std::array<SotcProducerEvent, 8> recent{};
    u32 writes{};
};
std::array<SotcProducerPage, 3> sotc_producer_pages{{
    {0x7042305000}, {0x7042710000}, {0x705ff04000},
}};
bool sotc_producer_trace = false;
bool sotc_model_probe = false;
bool sotc_model_substitute = false;
bool sotc_model_material_sampled = false;
bool sotc_model_material_probe = false;
bool sotc_model_material_reuse = false;
bool sotc_model_fragment_reuse = false;
u32 sotc_model_fragment_reads = 0;
bool sotc_model_material_selecting = false;
u32 sotc_model_material_words = 0;
VAddr sotc_model_material_other = 0;
bool sotc_model_snapshot_invalid = false;
constexpr VAddr SotcWatchedModelDescriptor = 0x705ff04090;
constexpr u32 SotcModelDescriptorBytes = 16;
constexpr u32 SotcTablePageBytes = 4096;
struct SotcSharedTablePage {
    std::array<u8, SotcTablePageBytes> bytes{};
    u32 producer_version{};
    bool ready{};
};
std::array<SotcSharedTablePage, 3> sotc_shared_pages;
constexpr VAddr SotcTerrainModelPage = 0x705ff04000;
const char* sotc_live_model_arm{};
constexpr u32 SotcTerrainModelRecordStride = 128;
constexpr u32 SotcTerrainModelDescriptorOffset = 16;
struct SotcLiveModelDescriptor {
    std::array<u8, SotcModelDescriptorBytes> bytes{};
    bool ready{};
};
std::array<SotcLiveModelDescriptor, SotcTablePageBytes / SotcTerrainModelRecordStride>
    sotc_live_model_descriptors;
std::array<std::atomic<bool>, SotcTablePageBytes / SotcTerrainModelRecordStride>
    sotc_live_model_ready{};
bool sotc_live_model_armed{};
u32 sotc_live_model_checks{};
std::atomic<u64> sotc_live_model_unlisted_words{};
std::atomic<u64> sotc_terrain_write_epoch{1};
std::array<u64, SotcTablePageBytes / SotcTerrainModelRecordStride> sotc_live_model_clean_epoch{};
bool sotc_share_tables = false;
u32 sotc_shared_color_reads = 0;
u32 sotc_color_gpu_waits = 0;
bool sotc_expand_tables = false;
bool sotc_graphics_selecting = false;
bool sotc_draw_used_shared = false;
u32 sotc_expanded_srt_words = 0;
u32 sotc_expanded_draws = 0;

// The material descriptor bank is filled by the 4 MiB replicate dispatch.
constexpr VAddr SotcTextureTableBase = 0x7042300000;
constexpr u32 SotcTextureTableSize = 4 * 1024 * 1024;
bool sotc_texture_table_enabled{};
bool sotc_texture_table_valid{};
bool sotc_texture_table_attempted{};
std::vector<u8> sotc_texture_table;

bool ReadSotcSharedWord(VideoCore::BufferCache& cache, VAddr address, u32 size, u64& value) {
    if (size != sizeof(u32) && size != sizeof(u64)) return false;
    if (sotc_texture_table_valid && address >= SotcTextureTableBase &&
        address - SotcTextureTableBase <= SotcTextureTableSize - size &&
        !cache.IsRegionCpuModified(address, size) && cache.GpuWriteCovers(address, size)) {
        value = 0;
        std::memcpy(&value, sotc_texture_table.data() + (address - SotcTextureTableBase), size);
        return true;
    }
    for (u32 i = 0; i < sotc_shared_pages.size(); ++i) {
        const auto& watched = sotc_producer_pages[i];
        const auto& snapshot = sotc_shared_pages[i];
        if (address < watched.address || address - watched.address > SotcTablePageBytes - size) {
            continue;
        }
        if (!snapshot.ready || snapshot.producer_version != watched.writes ||
            cache.IsRegionCpuModified(address, size) ||
            !cache.GpuWriteCovers(address, size)) continue;
        value = 0;
        std::memcpy(&value, snapshot.bytes.data() + (address - watched.address), size);
        return true;
    }
    return false;
}


void NoteSotcProducer(VAddr address, u64 size, u64 shader, u64 tick, const char* kind) {
    if (size == 0) return;
    if (sotc_live_model_arm && address < SotcTerrainModelPage + SotcTablePageBytes &&
        address + size > SotcTerrainModelPage) {
        sotc_terrain_write_epoch.fetch_add(1, std::memory_order_release);
        for (u32 i = 0; i < sotc_live_model_descriptors.size(); ++i) {
            const VAddr descriptor = SotcTerrainModelPage + i * SotcTerrainModelRecordStride +
                                     SotcTerrainModelDescriptorOffset;
            auto& snapshot = sotc_live_model_descriptors[i];
            const bool overlaps =
                address < descriptor + SotcModelDescriptorBytes && address + size > descriptor;
            if (overlaps) {
                sotc_live_model_ready[i].store(false, std::memory_order_release);
            }
            if (snapshot.ready && overlaps) {
                snapshot.ready = false;
                std::printf("SotC shader-table sync: model descriptor invalidated by %s "
                            "shader=%#llx dst=%#llx bytes=%llu\n", kind,
                            static_cast<unsigned long long>(shader),
                            static_cast<unsigned long long>(address),
                            static_cast<unsigned long long>(size));
            }
        }
    }
    if (!sotc_producer_trace && !sotc_share_tables) return;
    if (sotc_texture_table_enabled && address < SotcTextureTableBase + SotcTextureTableSize &&
        address + size > SotcTextureTableBase) {
        sotc_texture_table_valid = false;
        sotc_texture_table_attempted = false;
    }
    if (sotc_model_material_probe && sotc_srt_test_armed && sotc_srt_wait_count &&
        address < sotc_srt_descriptor_address + SotcModelDescriptorBytes &&
        address + size > sotc_srt_descriptor_address) {
        sotc_model_snapshot_invalid = true;
    }
    for (auto& page : sotc_producer_pages) {
        const bool exact_model = sotc_model_probe && page.address == 0x705ff04000;
        const auto touches = [=](VAddr start, u32 bytes) {
            return address < start + bytes && address + size > start;
        };
        if (exact_model ? touches(SotcWatchedModelDescriptor, SotcModelDescriptorBytes) ||
                              touches(0x705ff04010, SotcModelDescriptorBytes) :
                          touches(page.address, 4096)) {
            page.recent[page.writes++ % page.recent.size()] = {address, size, shader, tick, kind};
        }
    }
}

void DumpSotcProducers(const char* directory, const char* checkpoint) {
    if (!sotc_producer_trace) return;
    const auto path = fmt::format("{}/table-producers.txt", directory);
    auto* out = std::fopen(path.c_str(), "a");
    if (!out) return;
    for (auto& page : sotc_producer_pages) {
        std::fprintf(out, "%s page=%#llx writes=%u\n", checkpoint,
                     static_cast<unsigned long long>(page.address), page.writes);
        const u32 n = u32(std::min<size_t>(page.writes, page.recent.size()));
        for (u32 i = page.writes - n; i < page.writes; ++i) {
            const auto& e = page.recent[i % page.recent.size()];
            std::fprintf(out, "  %s address=%#llx size=%llu shader=%#llx tick=%llu\n", e.kind,
                         static_cast<unsigned long long>(e.address), static_cast<unsigned long long>(e.size),
                         static_cast<unsigned long long>(e.shader), static_cast<unsigned long long>(e.tick));
        }
    }
    std::fclose(out);
}

constexpr u64 SotcGrassPatchCs = 0x6172cbb0;
constexpr u64 SotcGrassBladeCs = 0xfeaef49e;
constexpr u64 SotcWeedCs = 0x287f5d44;
constexpr u64 SotcMaterialVs = 0xf98a78ea;
constexpr u64 SotcMaterialPs = 0xc7c25a9a;
constexpr u64 SotcLightingPs = 0xbd2fa723;

bool CaptureOnlyTerrainFrame() {
    static const bool enabled = EmulatorSettingsImpl::Flag("SOTC_TERRAIN_FRAME_ONLY", false);
    return enabled;
}

bool AuditSotcTerrainTable() {
    static const bool enabled = EmulatorSettingsImpl::Flag("SOTC_TERRAIN_TABLE_AUDIT", false);
    return enabled;
}

bool SyncUnlistedSotcTerrainReaders() {
    static const bool enabled = EmulatorSettingsImpl::Flag("SOTC_TERRAIN_TABLE_SYNC_UNLISTED", false);
    return enabled;
}

bool UsesSotcTerrainTable(u64 shader_hash) {
    return shader_hash == 0x1fecb550 || shader_hash == SotcMaterialVs ||
           shader_hash == SotcMaterialPs || shader_hash == SotcGrassPatchCs ||
           shader_hash == SotcGrassBladeCs || shader_hash == SotcWeedCs;
}

bool SyncSotcTerrainReader(u64 shader_hash) {
    if (UsesSotcTerrainTable(shader_hash) || SyncUnlistedSotcTerrainReaders()) return true;
    static const bool sync_verified =
        EmulatorSettingsImpl::Flag("SOTC_TERRAIN_TABLE_SYNC_VERIFIED", false);
    // These readers were observed accessing the exact descriptor while its GPU bytes were current.
    static constexpr std::array<u64, 14> verified{
        0x05e8ad5f, 0x0724d3b4, 0x090f5cea, 0x199e1653, 0x2f08429a, 0x3605b565, 0x53ec76c5,
        0x6adfcc71, 0x800d7e0f, 0xa33dab93, 0xa78d0c3c, 0xaddd4df3, 0xb04d9c7c, 0x0d318e76,
    };
    return sync_verified && std::find(verified.begin(), verified.end(), shader_hash) != verified.end();
}

constexpr u32 SotcMaterialWordLimit = 256;
struct SotcMaterialWord {
    VAddr address;
    u32 flat_index;
    u32 cpu;
    u32 gpu;
};
struct SotcMaterialSnapshot {
    std::vector<SotcMaterialWord> words;
    bool captured{};
    bool unresolved_dependency{};
};
std::array<SotcMaterialSnapshot, 3> sotc_material_snapshots;
std::array<SotcMaterialSnapshot, 2> sotc_facade_snapshots;
bool sotc_facade_selecting{};
bool sotc_material_selecting{};
bool sotc_material_attempted{};
bool sotc_material_draw{};
bool sotc_lighting_selecting{};
bool sotc_lighting_attempted{};
bool sotc_lighting_draw{};
VAddr sotc_depth_index_address{};
SotcMaterialSnapshot* SotcMaterialStage(u64 hash) {
    if (sotc_facade_selecting) {
        if (hash == 0x15518672) return &sotc_facade_snapshots[0];
        if (hash == 0x78d8beef) return &sotc_facade_snapshots[1];
    }
    if (hash == SotcMaterialVs) return &sotc_material_snapshots[0];
    if (hash == SotcMaterialPs) return &sotc_material_snapshots[1];
    if (hash == SotcLightingPs) return &sotc_material_snapshots[2];
    return nullptr;
}
}

Rasterizer::Rasterizer(Metal::Device& device_, Scheduler& scheduler_, Runtime& runtime_,
                       AmdGpu::Liverpool* liverpool_)
    : device{device_}, scheduler{scheduler_}, runtime{runtime_}, page_manager{this},
      buffer_cache{device, scheduler, runtime, liverpool_, texture_cache, page_manager},
      texture_cache{device, scheduler, runtime, liverpool_, buffer_cache, page_manager},
      liverpool{liverpool_}, memory{Core::Memory::Instance()},
      pipeline_cache{device, scheduler, liverpool, buffer_cache.GetSparsePageShift()},
      host_markers_enabled{EmulatorSettings.IsVkHostMarkersEnabled()},
      guest_markers_enabled{EmulatorSettings.IsVkGuestMarkersEnabled()} {
    buffer_cache.SetDrainDrawPipe([this] { DrainDrawPipe(DrawPipe::ReasonRasterizer); });
    // Metal has no null descriptors. Shader writes through a null binding land here and are not
    // discarded, so the contents are only mostly zero (docs/MACOS_BACKLOG.md).
    null_buffer.emplace(device, VideoCore::MemoryType::HostUncached, 0, NullBufferSize,
                        "NullBuffer");
    ASSERT_MSG(!null_buffer->mapped_data.empty(), "Null buffer is not host visible");
    std::memset(null_buffer->mapped_data.data(), 0, NullBufferSize);
    // Before the rasterizer is bound: Liverpool enqueues buffers only once it sees it.
    draw_prep = std::make_unique<DrawPreparation>(pipeline_cache);
    scene_targets = std::make_unique<SceneTargets>(device, scheduler, runtime, texture_cache);
    // bbport: the upscaler that runs, before anything reads it (object motion's on/off here,
    // the upscaler's resources): unavailable providers fall back -- MetalFX only where our device
    // has the temporal scaler, FSR 3.1 on Apple7 and later (the FidelityFX Metal back end) -- and
    // the fallback is never saved.
    BbSettings::ConfigureUpscalerSupport(BbMetalFx::Supported(device), FfxMetal::Supported(device),
                                         BbMetalFx::SpatialSupported(device));
    // Object motion first: it fixes the buffer addresses the motion shader variants embed.
    object_motion = std::make_unique<ObjectMotion>(device, scheduler);
    camera_motion = std::make_unique<CameraMotion>(device, scheduler, texture_cache, runtime);
    camera_motion->SetObjectMotion(object_motion.get());
    upscaler = std::make_unique<TemporalUpscaler>(device, scheduler, texture_cache, runtime,
                                                  *camera_motion, *scene_targets);
    if (!EmulatorSettings.IsNullGPU()) {
        liverpool->BindRasterizer(this);
    }
    memory->SetRasterizer(this);

    GpuProfiler::Init(device, scheduler);
    if (DrawPipeWanted()) {
        constant_ring = std::make_unique<ConstantRing>(device, scheduler);
        draw_pipe = std::make_unique<DrawPipe>(&RunDrawPacket, this);
    }
    scheduler.SetPassEndHook(
        [](void* self) { FlushDeferredCopies(*static_cast<Rasterizer*>(self)); }, this);
    // Snapshot one known GPU-produced descriptor for the SRT walker without changing guest backing.
    // Test on the command thread with deferred draw selection disabled.
    const char* srt_test = std::getenv("SOTC_SYNC_SHADER_TABLES");
    const char* model_arm = std::getenv("SOTC_SHRINE_MODEL_ARM");
    if (draw_pipe && model_arm) {
        const char* pipelined_model_sync = std::getenv("SOTC_PIPELINED_MODEL_SYNC");
        if (pipelined_model_sync && std::string_view(pipelined_model_sync) == "1") {
            sotc_live_model_arm = model_arm;
            sotc_srt_test_owner = this;
        }
    }
    if (!draw_pipe && (model_arm || (srt_test && std::string_view(srt_test) == "1"))) {
        sotc_live_model_arm = model_arm;
        sotc_srt_test_owner = this;
        sotc_producer_trace = std::getenv("SOTC_TRACE_TABLE_PRODUCERS") != nullptr;
        sotc_share_tables = std::getenv("SOTC_SHARE_SHADER_TABLES") != nullptr;
        sotc_expand_tables = sotc_share_tables && std::getenv("SOTC_EXPAND_SHADER_TABLES");
        sotc_texture_table_enabled = sotc_expand_tables && std::getenv("SOTC_SHRINE_TEXTURE_TABLE");
        const char* model_probe = std::getenv("SOTC_PROBE_MODEL_DESCRIPTOR");
        sotc_model_probe = model_probe != nullptr;
        const std::string_view model_mode = model_probe ? model_probe : "";
        sotc_model_fragment_reuse = model_mode == "material-fragment";
        sotc_model_material_reuse = model_mode == "material-reuse" || sotc_model_fragment_reuse;
        sotc_model_material_probe = model_mode == "material-control" || sotc_model_material_reuse;
        sotc_model_substitute = model_mode == "substitute" || sotc_model_material_probe;
    }
    const bool extended_sotc_test_hook =
        sotc_producer_trace || sotc_share_tables || sotc_expand_tables ||
        sotc_texture_table_enabled || sotc_model_probe || sotc_model_substitute ||
        std::getenv("SOTC_SRT_SYNC_TEST") ||
        (std::getenv("SOTC_SCENE_CAPTURE_DIR") && !CaptureOnlyTerrainFrame()) ||
        std::getenv("SOTC_SHRINE_DEPTH_OWNER") || std::getenv("SOTC_MODEL_READ_TRACE") ||
        AuditSotcTerrainTable() || SyncUnlistedSotcTerrainReaders();
    if (!sotc_live_model_arm && !extended_sotc_test_hook) {
        sotc_srt_test_owner = nullptr;
    }
    const bool capture_trigger = std::getenv("BB_CAPTURE_TRIGGER") != nullptr;
    if (sotc_srt_test_owner || capture_trigger) {
        // The regular shrine run only synchronizes terrain transforms. Leave the full hook
        // available to diagnostics that observe arbitrary guest reads.
        if (draw_pipe && sotc_live_model_arm && !extended_sotc_test_hook && !capture_trigger) {
            Shader::srt_read_hook_filter = [](u64 hash) {
                return SyncSotcTerrainReader(hash) || FrameCapture::Tracing();
            };
        } else {
            Shader::srt_read_hook_filter = nullptr;
        }
        Shader::srt_read_hook = [](u64 address, u32 size, u64 shader_hash, u32 flat_index,
                                   u64& value) {
            if (FrameCapture::Tracing()) {
                FrameCapture::Trace(fmt::format("W {:#x} {}", address, size));
            }
            auto* owner = sotc_srt_test_owner;
            static const bool trace_model_reads = [] {
                const char* value = std::getenv("SOTC_MODEL_READ_TRACE");
                return value && std::strcmp(value, "1") == 0;
            }();
            if (trace_model_reads && address >= SotcWatchedModelDescriptor &&
                address - SotcWatchedModelDescriptor < SotcModelDescriptorBytes) {
                static thread_local u32 calls = 0;
                if (calls < 12) {
                    std::fprintf(stderr, "SotC model trace: call=%u shader=%#llx address=%#llx "
                                 "size=%u stageA=%d stageB=%d\n", ++calls,
                                 static_cast<unsigned long long>(shader_hash),
                                 static_cast<unsigned long long>(address), size,
                                 owner && owner->OnStageA(), DrawPipe::OnStageB());
                }
            }
            if (AuditSotcTerrainTable() && owner && owner->OnStageA() && sotc_live_model_armed &&
                !UsesSotcTerrainTable(shader_hash) && address >= SotcTerrainModelPage &&
                address - SotcTerrainModelPage < SotcTablePageBytes &&
                (size == sizeof(u32) || size == sizeof(u64))) {
                const u32 offset = u32(address - SotcTerrainModelPage);
                const u32 record_offset = offset % SotcTerrainModelRecordStride;
                if (record_offset >= SotcTerrainModelDescriptorOffset &&
                    record_offset + size <= SotcTerrainModelDescriptorOffset + SotcModelDescriptorBytes) {
                    using Key = std::pair<u64, u32>;
                    static std::array<Key, 64> seen{};
                    static size_t count{};
                    const Key key{shader_hash, offset / SotcTerrainModelRecordStride};
                    auto end = seen.begin() + count;
                    if (count < seen.size() && std::find(seen.begin(), end, key) == end) {
                        seen[count++] = key;
                        if (owner->draw_pipe) {
                            owner->DrainDrawPipe();
                        }
                        const VAddr descriptor = SotcTerrainModelPage +
                            key.second * SotcTerrainModelRecordStride + SotcTerrainModelDescriptorOffset;
                        auto& cache = owner->buffer_cache;
                        std::printf("SotC terrain audit: unlisted shader=%#llx record=%u address=%#llx "
                                    "gpu_covers=%d cpu_modified=%d snapshot_ready=%d\n",
                                    static_cast<unsigned long long>(shader_hash), key.second,
                                    static_cast<unsigned long long>(address),
                                    cache.GpuWriteCovers(descriptor, SotcModelDescriptorBytes),
                                    cache.IsRegionCpuModified(descriptor, SotcModelDescriptorBytes),
                                    sotc_live_model_descriptors[key.second].ready);
                    }
                }
            }
            // A model record can stay GPU-owned after the main tables move to the CPU.
            // Snapshot its four descriptor words on use. Neighboring records can change
            // without invalidating this model.
            // The vegetation selector and both generators consume the same terrain transforms.
            if (owner && sotc_live_model_arm && owner->OnStageA() &&
                SyncSotcTerrainReader(shader_hash) &&
                (size == sizeof(u32) || size == sizeof(u64)) && address >= SotcTerrainModelPage &&
                address - SotcTerrainModelPage < SotcTablePageBytes) {
                const u32 offset = u32(address - SotcTerrainModelPage);
                const u32 record_offset = offset % SotcTerrainModelRecordStride;
                const u32 record = offset / SotcTerrainModelRecordStride;
                if (record_offset >= SotcTerrainModelDescriptorOffset &&
                    record_offset + size <= SotcTerrainModelDescriptorOffset + SotcModelDescriptorBytes) {
                    const u32 fast_record = offset / SotcTerrainModelRecordStride;
                    const VAddr fast_descriptor = SotcTerrainModelPage +
                                                  fast_record * SotcTerrainModelRecordStride +
                                                  SotcTerrainModelDescriptorOffset;
                    auto& fast_cache = owner->GetBufferCache();
                    if (!sotc_live_model_armed) {
                        if ((sotc_live_model_checks++ & 31) == 0) {
                            if (auto* trigger = std::fopen(sotc_live_model_arm, "rb")) {
                                std::fclose(trigger);
                                sotc_live_model_armed = true;
                                sotc_terrain_write_epoch.fetch_add(1, std::memory_order_release);
                            }
                        }
                        if (!sotc_live_model_armed) {
                            return false;
                        }
                    }
                    const bool pending_write = owner->PendingWriteOverlaps(
                        fast_descriptor, SotcModelDescriptorBytes);
                    const bool cpu_modified = fast_cache.IsRegionCpuModifiedSafe(
                        fast_descriptor, SotcModelDescriptorBytes);
                    if (sotc_live_model_ready[fast_record].load(std::memory_order_acquire) &&
                        !pending_write && !cpu_modified) {
                        const auto& snapshot = sotc_live_model_descriptors[fast_record];
                        value = 0;
                        std::memcpy(
                            &value,
                            snapshot.bytes.data() +
                                (record_offset - SotcTerrainModelDescriptorOffset),
                            size);
                        return true;
                    }
                    // Wait for Stage B only when a pending GPU write targets this descriptor or an
                    // unrecorded GPU producer may have populated this CPU-clean page.
                    const u64 write_epoch =
                        sotc_terrain_write_epoch.load(std::memory_order_acquire);
                    if (!pending_write &&
                        (cpu_modified || sotc_live_model_clean_epoch[fast_record] == write_epoch)) {
                        return false;
                    }
                    if (owner->draw_pipe) {
                        owner->DrainDrawPipe();
                    }
                    if (!sotc_live_model_ready[fast_record].load(std::memory_order_relaxed) &&
                        sotc_live_model_descriptors[fast_record].ready &&
                        fast_cache.GpuWriteCovers(fast_descriptor, SotcModelDescriptorBytes) &&
                        !fast_cache.IsRegionCpuModified(fast_descriptor,
                                                        SotcModelDescriptorBytes)) {
                        sotc_live_model_ready[fast_record].store(true, std::memory_order_release);
                    }
                    const VAddr descriptor = SotcTerrainModelPage +
                        record * SotcTerrainModelRecordStride + SotcTerrainModelDescriptorOffset;
                    auto& cache = owner->buffer_cache;
                    if (cache.GpuWriteCovers(descriptor, SotcModelDescriptorBytes) &&
                        !cache.IsRegionCpuModified(descriptor, SotcModelDescriptorBytes)) {
                        auto& snapshot = sotc_live_model_descriptors[record];
                        if (!snapshot.ready) {
                            bool pending = false;
                            const auto* arena = cache.InspectGpuBacking(
                                descriptor, SotcModelDescriptorBytes, pending);
                            if (arena && pending) {
                                const auto start = std::chrono::steady_clock::now();
                                VideoCore::Buffer dst(owner->device, VideoCore::MemoryType::HostCached,
                                    0, SotcModelDescriptorBytes, "SotC terrain model descriptor");
                                const VideoCore::BufferCopy copy{
                                    arena->Offset(descriptor), 0, SotcModelDescriptorBytes};
                                owner->runtime.CopyBuffer(*arena, dst, std::span{&copy, 1});
                                owner->scheduler.Finish();
                                std::memcpy(snapshot.bytes.data(), dst.mapped_data.data(),
                                            SotcModelDescriptorBytes);
                                snapshot.ready = true;
                                sotc_live_model_ready[record].store(true, std::memory_order_release);
                                if (AuditSotcTerrainTable()) {
                                    decltype(snapshot.bytes) backing{};
                                    const bool readable = runtime_memory_read_backing(
                                        descriptor, backing.data(), backing.size());
                                    std::printf("SotC terrain audit: snapshot record=%u cpu_readable=%d "
                                                "cpu_differs=%d\n", record, readable,
                                                readable && backing != snapshot.bytes);
                                }
                                const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - start).count();
                                std::printf("SotC shader-table sync: terrain model descriptor "
                                            "shader=%#llx address=%#llx elapsed=%lld us\n",
                                            static_cast<unsigned long long>(shader_hash),
                                            static_cast<unsigned long long>(descriptor),
                                            static_cast<long long>(elapsed));
                            }
                        }
                        if (snapshot.ready) {
                            value = 0;
                            std::memcpy(&value, snapshot.bytes.data() + (address - descriptor), size);
                            if (!UsesSotcTerrainTable(shader_hash)) {
                                sotc_live_model_unlisted_words.fetch_add(size / sizeof(u32),
                                                                          std::memory_order_relaxed);
                            }
                            return true;
                        }
                    } else if (!cache.GpuWriteCovers(descriptor, SotcModelDescriptorBytes)) {
                        sotc_live_model_clean_epoch[record] =
                            sotc_terrain_write_epoch.load(std::memory_order_acquire);
                    }
                }
            }
            if (owner && owner->OnStageA() && sotc_model_material_selecting &&
                (shader_hash == SotcMaterialVs || shader_hash == SotcMaterialPs) &&
                size == sizeof(u32)) {
                const bool fragment = shader_hash == SotcMaterialPs;
                const VAddr descriptor = sotc_srt_descriptor_address;
                if (address >= descriptor && address - descriptor < SotcModelDescriptorBytes &&
                    (address - descriptor) % sizeof(u32) == 0) {
                    if (fragment) ++sotc_model_fragment_reads;
                    else ++sotc_model_material_words;
                    if ((fragment ? sotc_model_fragment_reuse : sotc_model_material_reuse) &&
                        !sotc_model_snapshot_invalid &&
                        !owner->buffer_cache.IsRegionCpuModified(descriptor, SotcModelDescriptorBytes) &&
                        owner->buffer_cache.GpuWriteCovers(descriptor, SotcModelDescriptorBytes)) {
                        value = sotc_srt_descriptor[(address - descriptor) / sizeof(u32)];
                        return true;
                    }
                } else if (!fragment &&
                           (address & ~VAddr{4095}) == (descriptor & ~VAddr{4095}) &&
                           (address & 127) == 16) {
                    sotc_model_material_other = address;
                }
            }
            if (owner && owner->OnStageA() && (sotc_material_selecting || sotc_lighting_selecting || sotc_facade_selecting)) {
                auto* stage = SotcMaterialStage(shader_hash);
                if (!stage) return false;
                auto& words = stage->words;
                const auto match = std::ranges::find_if(words, [=](const auto& word) {
                    return word.address == address && word.flat_index == flat_index;
                });
                if (stage->captured) {
                    if (match == words.end()) return false;
                    value = match->gpu;
                    return true;
                }
                if (match != words.end() || !owner->buffer_cache.IsRegionGpuModified(address, size)) {
                    return false;
                }
                bool pending = false;
                const auto* arena = owner->buffer_cache.InspectGpuBacking(address, size, pending);
                if (!pending) return false;
                u32 cpu{};
                if (!arena || size != sizeof(cpu) || flat_index == ~0u ||
                    words.size() >= SotcMaterialWordLimit ||
                    !owner->buffer_cache.GpuWriteCovers(address, size) ||
                    !runtime_memory_read_backing(address, &cpu, sizeof(cpu))) {
                    stage->unresolved_dependency = true;
                    return false;
                }
                words.push_back({address, flat_index, cpu, 0});
                return false;
            }

            const bool shared_selection = sotc_graphics_selecting ||
                (sotc_texture_table_enabled && shader_hash == 0xa402ddac);
            // Refresh only after a producer invalidates the bank and a shader actually reads
            // a GPU-owned word. Later consumers reuse the same ordered copy.
            if (sotc_texture_table_enabled && !sotc_texture_table_valid &&
                !sotc_texture_table_attempted && owner && owner->OnStageA() &&
                sotc_srt_test_armed && shared_selection &&
                size <= sizeof(u64) && address >= SotcTextureTableBase &&
                address - SotcTextureTableBase <= SotcTextureTableSize - size &&
                owner->buffer_cache.GpuWriteCovers(address, size) &&
                !owner->buffer_cache.IsRegionCpuModified(address, size)) {
                sotc_texture_table_attempted = true;
                bool pending = false;
                const auto* arena = owner->buffer_cache.InspectGpuBacking(
                    SotcTextureTableBase, SotcTextureTableSize, pending);
                if (arena && pending) {
                    VideoCore::Buffer dst(owner->device, VideoCore::MemoryType::HostCached, 0,
                                          SotcTextureTableSize, "SotC material table snapshot");
                    const VideoCore::BufferCopy copy{arena->Offset(SotcTextureTableBase), 0,
                                                     SotcTextureTableSize};
                    const auto start = std::chrono::steady_clock::now();
                    owner->runtime.CopyBuffer(*arena, dst, std::span{&copy, 1});
                    owner->scheduler.Finish();
                    sotc_texture_table.resize(SotcTextureTableSize);
                    std::memcpy(sotc_texture_table.data(), dst.mapped_data.data(),
                                SotcTextureTableSize);
                    sotc_texture_table_valid = true;
                    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - start).count();
                    std::printf("SotC shader-table sync: texture bank refresh at shader=%#llx in %lld us\n",
                                static_cast<unsigned long long>(shader_hash),
                                static_cast<long long>(elapsed));
                }
            }
            const bool matched_depth_words = sotc_srt_test_selected && shader_hash == 0x1fecb550 &&
                                             flat_index >= 26 && flat_index <= 47 &&
                                             sotc_srt_wait_count == 0;
            if (sotc_expand_tables && sotc_srt_test_armed && shared_selection &&
                owner && owner->OnStageA() && !matched_depth_words &&
                !sotc_srt_snapshot_in_selection &&
                ReadSotcSharedWord(owner->buffer_cache, address, size, value)) {
                ++sotc_expanded_srt_words;
                sotc_draw_used_shared = true;
                return true;
            }
            if (!owner || !owner->OnStageA() || !sotc_srt_test_selected ||
                shader_hash != 0x1fecb550 || flat_index < 26 || flat_index > 47) {
                return false;
            }
            if (sotc_model_probe) {
                if (!sotc_model_substitute || flat_index < 44) return false;
                if (sotc_srt_wait_count == 0 && flat_index == 44 && size == sizeof(u32)) {
                    bool pending = false;
                    const auto* arena = owner->buffer_cache.InspectGpuBacking(
                        address, SotcModelDescriptorBytes, pending);
                    if (!arena || !pending ||
                        !owner->buffer_cache.GpuWriteCovers(address, SotcModelDescriptorBytes)) {
                        return false;
                    }
                    const auto start = std::chrono::steady_clock::now();
                    VideoCore::Buffer dst(owner->device, VideoCore::MemoryType::HostCached, 0,
                                          SotcModelDescriptorBytes, "SotC model descriptor");
                    const VideoCore::BufferCopy copy{
                        arena->Offset(address), 0, SotcModelDescriptorBytes};
                    owner->runtime.CopyBuffer(*arena, dst, std::span{&copy, 1});
                    owner->scheduler.Finish();
                    std::memcpy(sotc_srt_descriptor.data(), dst.mapped_data.data(),
                                SotcModelDescriptorBytes);
                    sotc_srt_wait_us = u64(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - start).count());
                    sotc_srt_wait_count = 1;
                    sotc_srt_snapshot_in_selection = true;
                    sotc_srt_descriptor_address = address;
                    std::printf("SotC shader-table sync: model-only descriptor=%#llx elapsed=%llu us\n",
                                static_cast<unsigned long long>(address),
                                static_cast<unsigned long long>(sotc_srt_wait_us));
                }
                const u32 index = flat_index - 44;
                if (!sotc_srt_snapshot_in_selection ||
                    address != sotc_srt_descriptor_address + index * sizeof(u32)) return false;
                value = sotc_srt_descriptor[index];
                ++sotc_srt_words_served;
                return true;
            }
            if (sotc_srt_wait_count == 0 && flat_index == 26) {
                // The measured walker reads projection words before the model descriptor.
                // Resolve the other source from the same draw's root table and order both
                // copies together. Guest backing and dirty tracking stay untouched.
                const auto& ud = owner->Regs().vs_program.user_data;
                const VAddr root = (u64(ud[0]) | (u64(ud[1]) << 32)) & 0xffffffffffffULL;
                u64 leaf{};
                if (root < Shader::Info::MinTableAddress ||
                    !runtime_memory_read_backing(root + 16, &leaf, sizeof(leaf))) {
                    return false;
                }
                leaf &= 0xffffffffffffULL;
                if (leaf < Shader::Info::MinTableAddress) return false;

                const VAddr descriptor = leaf + 16;
                const u32 projection_bytes = sizeof(sotc_srt_projection);
                const u32 descriptor_bytes = sizeof(sotc_srt_descriptor);
                bool model_pending = false, projection_pending = false;
                const auto* model_arena = owner->buffer_cache.InspectGpuBacking(
                    descriptor, descriptor_bytes, model_pending);
                const auto* projection_arena = owner->buffer_cache.InspectGpuBacking(
                    address, projection_bytes, projection_pending);
                if (!model_arena || !projection_arena || !model_pending || !projection_pending) {
                    return false;
                }
                DumpSotcProducers(std::getenv("SOTC_SCENE_CAPTURE_DIR"), "depth");
                const auto start = std::chrono::steady_clock::now();
                const u32 required_bytes = projection_bytes + descriptor_bytes;
                const u32 shared_bytes = sotc_share_tables ?
                                                u32(sotc_shared_pages.size()) * SotcTablePageBytes : 0;
                VideoCore::Buffer dst(owner->device, VideoCore::MemoryType::HostCached, 0,
                                      required_bytes + shared_bytes, "SotC SRT snapshot");
                const VideoCore::BufferCopy projection_copy{
                    projection_arena->Offset(address), 0, projection_bytes};
                const VideoCore::BufferCopy model_copy{
                    model_arena->Offset(descriptor), projection_bytes, descriptor_bytes};
                owner->runtime.CopyBuffer(*projection_arena, dst, std::span{&projection_copy, 1});
                owner->runtime.CopyBuffer(*model_arena, dst, std::span{&model_copy, 1});
                if (sotc_share_tables) {
                    for (u32 i = 0; i < sotc_shared_pages.size(); ++i) {
                        const auto& page = sotc_producer_pages[i];
                        bool pending = false;
                        const auto* arena = owner->buffer_cache.InspectGpuBacking(
                            page.address, SotcTablePageBytes, pending);
                        if (!arena || !pending) continue;
                        const VideoCore::BufferCopy copy{
                            arena->Offset(page.address), required_bytes + i * SotcTablePageBytes,
                            SotcTablePageBytes};
                        owner->runtime.CopyBuffer(*arena, dst, std::span{&copy, 1});
                        sotc_shared_pages[i].producer_version = page.writes;
                        sotc_shared_pages[i].ready = true;
                    }
                }
                owner->scheduler.Finish();
                for (u32 i = 0; i < sotc_shared_pages.size(); ++i) {
                    auto& page = sotc_shared_pages[i];
                    if (!page.ready) continue;
                    std::memcpy(page.bytes.data(),
                                dst.mapped_data.data() + required_bytes + i * SotcTablePageBytes,
                                SotcTablePageBytes);
                }
                std::memcpy(sotc_srt_projection.data(), dst.mapped_data.data(), projection_bytes);
                std::memcpy(sotc_srt_descriptor.data(), dst.mapped_data.data() + projection_bytes,
                            descriptor_bytes);
                sotc_srt_wait_us = u64(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count());
                sotc_srt_wait_count = 1;
                sotc_srt_snapshot_in_selection = true;
                sotc_srt_descriptor_address = descriptor;
                sotc_srt_projection_address = address;
                std::printf("SotC shader-table sync: projection=%#llx descriptor=%#llx bytes=%u elapsed=%llu us\n",
                            static_cast<unsigned long long>(address),
                            static_cast<unsigned long long>(descriptor),
                            projection_bytes + descriptor_bytes,
                            static_cast<unsigned long long>(sotc_srt_wait_us));
            }
            if (!sotc_srt_snapshot_in_selection) return false;
            if (flat_index < 44) {
                const u32 index = flat_index < 42 ? flat_index - 26 : flat_index - 42 + 48;
                if (address != sotc_srt_projection_address + index * sizeof(u32)) return false;
                value = sotc_srt_projection[index];
            } else {
                const u32 index = flat_index - 44;
                if (address != sotc_srt_descriptor_address + index * sizeof(u32)) return false;
                value = sotc_srt_descriptor[index];
            }
            ++sotc_srt_words_served;
            return true;
        };
        Shader::srt_replay_hook = [](u64 hash) {
            auto* owner = sotc_srt_test_owner;
            if (!owner || !owner->OnStageA() || !(sotc_material_selecting || sotc_lighting_selecting || sotc_facade_selecting)) return false;
            auto* stage = SotcMaterialStage(hash);
            if (!stage || stage->captured || stage->words.empty()) return false;
            if (stage->unresolved_dependency) {
                std::printf("SotC shader-table sync: color shader=%#llx has unresolved load\n",
                            static_cast<unsigned long long>(hash));
                return false;
            }
            if (const char* directory = std::getenv("SOTC_SCENE_CAPTURE_DIR")) {
                DumpSotcProducers(directory, hash == SotcLightingPs ? "lighting" :
                                             hash == SotcMaterialPs ? "material-fragment" :
                                                                      "material-vertex");
            }
            const auto start = std::chrono::steady_clock::now();
            auto* cache = &owner->buffer_cache;
            const auto read_shared = [cache](SotcMaterialWord& word) {
                for (u32 i = 0; i < sotc_shared_pages.size(); ++i) {
                    const auto& watched = sotc_producer_pages[i];
                    const auto& snapshot = sotc_shared_pages[i];
                    if (word.address < watched.address ||
                        word.address - watched.address > SotcTablePageBytes - sizeof(u32)) continue;
                    if (!snapshot.ready || snapshot.producer_version != watched.writes ||
                        cache->IsRegionCpuModified(word.address, sizeof(u32))) return false;
                    const auto offset = word.address - watched.address;
                    std::memcpy(&word.gpu, snapshot.bytes.data() + offset, sizeof(u32));
                    return true;
                }
                return false;
            };
            const bool shared = sotc_share_tables && std::ranges::all_of(stage->words, read_shared);
            if (shared) {
                sotc_shared_color_reads += u32(stage->words.size());
            } else {
                const u32 bytes = u32(stage->words.size()) * sizeof(u32);
                VideoCore::Buffer dst(owner->device, VideoCore::MemoryType::HostCached, 0, bytes,
                                      "SotC material SRT snapshot");
                for (u32 i = 0; i < stage->words.size(); ++i) {
                    const auto address = stage->words[i].address;
                    bool pending = false;
                    const auto* arena = cache->InspectGpuBacking(address, sizeof(u32), pending);
                    ASSERT(arena && pending);
                    const VideoCore::BufferCopy copy{arena->Offset(address), i * sizeof(u32),
                                                     sizeof(u32)};
                    owner->runtime.CopyBuffer(*arena, dst, std::span{&copy, 1});
                }
                owner->scheduler.Finish();
                ++sotc_color_gpu_waits;
                for (u32 i = 0; i < stage->words.size(); ++i) {
                    auto& word = stage->words[i];
                    std::memcpy(&word.gpu, dst.mapped_data.data() + i * sizeof(u32), sizeof(u32));
                }
            }
            const auto changed = std::ranges::count_if(stage->words, [](const auto& word) {
                return word.gpu != word.cpu;
            });
            stage->captured = true;
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start).count();
            std::printf("SotC shader-table sync: color shader=%#llx words=%zu changed=%lld shared=%d elapsed=%lld us\n",
                        static_cast<unsigned long long>(hash), stage->words.size(),
                        static_cast<long long>(changed), shared,
                        static_cast<long long>(elapsed));
            if (const char* directory = std::getenv("SOTC_SCENE_CAPTURE_DIR")) {
                const auto path = fmt::format("{}/material-srt-{:x}.tsv", directory, hash);
                if (auto* file = std::fopen(path.c_str(), "w")) {
                    std::fputs("flat_index\tguest_address\tcpu\tgpu\n", file);
                    for (const auto& word : stage->words) {
                        std::fprintf(file, "%u\t%llx\t%08x\t%08x\n", word.flat_index,
                                     static_cast<unsigned long long>(word.address), word.cpu, word.gpu);
                    }
                    std::fclose(file);
                }
            }
            return true;
        };
    }
    // bbport: this thread joins the texture binding helper before it changes image state.
    runtime.SetImageAccessHook(&JoinBindHelper, this);
}

Rasterizer::~Rasterizer() {
    if (sotc_srt_test_owner == this) {
        sotc_srt_test_armed = false;
        sotc_producer_trace = false;
        sotc_share_tables = false;
        sotc_expand_tables = false;
        sotc_live_model_arm = nullptr;
        sotc_live_model_descriptors = {};
        for (auto& flag : sotc_live_model_ready) {
            flag.store(false, std::memory_order_relaxed);
        }
        sotc_live_model_armed = false;
        sotc_live_model_checks = 0;
        sotc_live_model_clean_epoch = {};
        sotc_terrain_write_epoch.store(1, std::memory_order_relaxed);
        Shader::srt_read_hook = nullptr;
        Shader::srt_read_hook_filter = nullptr;
        Shader::srt_replay_hook = nullptr;
        sotc_srt_test_owner = nullptr;
    }
    ClearPendingReplicateWrites();
}

inline const AmdGpu::Regs& Rasterizer::Regs() const {
    return stage_regs ? *stage_regs : liverpool->regs;
}

inline AmdGpu::CbDbExtent Rasterizer::CbExtent(u32 index) const {
    return stage_regs ? pipe_cb_extent[index] : liverpool->last_cb_extent[index];
}

inline const AmdGpu::ComputeProgram& Rasterizer::CsRegs() const {
    return stage_cs ? *stage_cs : liverpool->GetCsRegs();
}

inline AmdGpu::CbDbExtent Rasterizer::DbExtent() const {
    return stage_regs ? pipe_db_extent : liverpool->last_db_extent;
}

namespace {
/// magic_enum::enum_contains, from a table: it scans every enumerator (per texture per draw).
bool IsKnownFormat(AmdGpu::DataFormat data_fmt, AmdGpu::NumberFormat num_fmt) {
    static const auto tables = [] {
        std::pair<std::array<bool, 256>, std::array<bool, 256>> t{};
        for (const auto value : magic_enum::enum_values<AmdGpu::DataFormat>()) {
            if (static_cast<u32>(value) < 256) {
                t.first[static_cast<u32>(value)] = true;
            }
        }
        for (const auto value : magic_enum::enum_values<AmdGpu::NumberFormat>()) {
            if (static_cast<u32>(value) < 256) {
                t.second[static_cast<u32>(value)] = true;
            }
        }
        return t;
    }();
    const u32 d = static_cast<u32>(data_fmt), n = static_cast<u32>(num_fmt);
    return d < 256 && n < 256 && tables.first[d] && tables.second[n];
}

/// Recording thread: the Metal pipelines of a graphics pipeline, waiting for the creation pool
/// in shader_compile=wait mode. Failed (or no render pipeline): none, so the draw helper skips
/// the draw and counts it once (skipped_no_pipeline).
Metal::Draw::Runs::Graphics DrawPipelines(const GraphicsPipeline& pipeline) {
    pipeline.WaitReady();
    if (pipeline.Failed() || !pipeline.Render()) {
        return {};
    }
    // Guest shaders reach only the arena (ordered by the Runtime's barriers: a plain access for
    // the Encoder) and tracked buffers.
    return {pipeline.Render(), pipeline.Tessellation(), pipeline.Geometry(), Metal::Access::Read};
}

/// Recording thread: the same for a compute pipeline (an empty view: skipped and counted).
Metal::Draw::ComputeView ComputeView(const ComputePipeline& pipeline) {
    pipeline.WaitReady();
    if (pipeline.Failed() || !pipeline.Compute()) {
        return {};
    }
    Metal::Draw::ComputeView view = Metal::Draw::View(*pipeline.Compute());
    view.buffers = Metal::Access::Read; // as DrawPipelines

    return view;
}

/// Producer side: the draw may leave patch draws waiting in the draw runs (a tessellated draw;
/// known from the stages before the pipeline is built).
bool IsTessellated(const GraphicsPipeline& pipeline) {
    return pipeline.GetStages()[u32(Shader::SwStage::TessellationControl)] != nullptr;
}
} // namespace

bool Rasterizer::FilterDraw() {
    const auto& regs = Regs();
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::EliminateFastClear) {
        // Clears the render target if FCE is launched before any draws
        EliminateFastClear();
        return false;
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::FmaskDecompress) {
        // TODO: check for a valid MRT1 to promote the draw to the resolve pass.
        LOG_TRACE(Render_Vulkan, "FMask decompression pass skipped");
        ScopedMarkerInsert("FmaskDecompress");
        return false;
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Resolve) {
        LOG_TRACE(Render_Vulkan, "Resolve pass");
        Resolve();
        return false;
    }
    if (regs.primitive_type == AmdGpu::PrimitiveType::None) {
        LOG_TRACE(Render_Vulkan, "Primitive type 'None' skipped");
        ScopedMarkerInsert("PrimitiveTypeNone");
        return false;
    }

    const bool cb_disabled =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    const auto depth_copy =
        regs.depth_render_override.force_z_dirty && regs.depth_render_override.force_z_valid &&
        regs.depth_buffer.DepthValid() && regs.depth_buffer.DepthWriteValid() &&
        regs.depth_buffer.DepthAddress() != regs.depth_buffer.DepthWriteAddress();
    const auto stencil_copy =
        regs.depth_render_override.force_stencil_dirty &&
        regs.depth_render_override.force_stencil_valid && regs.depth_buffer.StencilValid() &&
        regs.depth_buffer.StencilWriteValid() &&
        regs.depth_buffer.StencilAddress() != regs.depth_buffer.StencilWriteAddress();
    if (cb_disabled && (depth_copy || stencil_copy)) {
        // Games may disable color buffer and enable force depth/stencil dirty and valid to
        // do a copy from one depth-stencil surface to another, without a pixel shader.
        // We need to detect this case and perform the copy, otherwise it will have no effect.
        LOG_TRACE(Render_Vulkan, "Performing depth-stencil override copy");
        DepthStencilCopy(depth_copy, stencil_copy);
        return false;
    }

    return true;
}

template <typename... Parts>
VideoCore::ImageId Rasterizer::FindTargetMemoized(VideoCore::TextureCache::ImageDesc& desc,
                                                  LastTarget& last, auto&& make_desc,
                                                  const Parts&... parts) {
    static_assert((sizeof(Parts) + ...) <= 256, "target memo key too large");
    std::array<u8, 256> key{};
    u32 key_size = 0;
    const auto append = [&](const auto& part) {
        std::memcpy(key.data() + key_size, &part, sizeof(part));
        key_size += sizeof(part);
    };
    (append(parts), ...);
    const u64 generation = texture_cache.RegistryGeneration();
    const bool memo_enabled = !BbToggle::Disabled(BbToggle::TextureBindingMemo);
    if (memo_enabled && last.generation == generation && last.key_size == key_size &&
        std::memcmp(last.key.data(), key.data(), key_size) == 0) {
        texture_cache.MarkFound(last.image_id);
        return last.image_id;
    }
    const auto remember = [&](VideoCore::ImageId image_id) {
        last.key = key;
        last.key_size = key_size;
        last.generation = generation;
        last.image_id = image_id;
    };
    u64 hash = 0xCBF29CE484222325ull;
    for (u32 i = 0; i < key_size; i += 8) {
        u64 word;
        std::memcpy(&word, key.data() + i, 8);
        hash = (hash ^ word) * 0x100000001B3ull;
        hash ^= hash >> 29;
    }
    auto& memo = target_memo[hash % target_memo.size()];
    if (memo.generation == generation && memo.key_size == key_size &&
        std::memcmp(memo.key.data(), key.data(), key_size) == 0 && memo_enabled) {
        desc = memo.desc;
        texture_cache.MarkFound(memo.image_id);
        remember(memo.image_id);
        return memo.image_id;
    }
    make_desc();
    const VideoCore::ImageId image_id = texture_cache.FindImage(desc);
    if (generation == texture_cache.RegistryGeneration()) {
        memo.key = key;
        memo.key_size = key_size;
        memo.generation = generation;
        memo.image_id = image_id;
        memo.desc = desc;
        remember(image_id);
    } else {
        last.generation = ~0ULL;
    }
    return image_id;
}

void Rasterizer::PrepareRenderState(const GraphicsPipeline* pipeline) {
    // Prefetch render targets to handle overlaps with bound textures (e.g. mipgen)
    const auto& key = pipeline->GetGraphicsKey();
    const auto& regs = Regs();
    if (regs.color_control.degamma_enable) {
        LOG_WARNING(Render_Vulkan, "Color buffers require gamma correction");
    }

    const bool skip_cb_binding =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    for (s32 cb = 0; cb < std::bit_width(key.mrt_mask); ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        const auto& col_buf = regs.color_buffers[cb];
        const u32 target_mask = regs.color_target_mask.GetMask(cb);
        if (skip_cb_binding || !col_buf || !target_mask || (key.mrt_mask & (1 << cb)) == 0) {
            image_id = {};
            continue;
        }
        const auto& hint = CbExtent(cb);
        const u32 tag = 1;
        image_id = bound_images.emplace_back(FindTargetMemoized(
            desc, last_targets[cb], [&] { std::construct_at(&desc, col_buf, hint); }, tag,
            col_buf, hint));
        auto& image = texture_cache.GetImage(image_id);
        image.binding.is_target = 1u;
    }

    // bbport: the pipeline key uses the same rule for its depth/stencil formats.
    if (BoundDepthAttachment(regs).Bound()) {
        const auto htile_address = regs.depth_htile_data_base.GetAddress();
        const auto& hint = DbExtent();
        auto& [image_id, desc] = db_desc;
        const u32 tag = 2;
        image_id = bound_images.emplace_back(FindTargetMemoized(
            desc, last_targets[AmdGpu::NUM_COLOR_BUFFERS],
            [&] {
                std::construct_at(&desc, regs.depth_buffer, regs.depth_view, regs.depth_control,
                                  htile_address, hint);
            },
            tag, regs.depth_buffer, regs.depth_view, regs.depth_control, htile_address, hint));
        auto& image = texture_cache.GetImage(image_id);
        image.binding.is_target = 1u;
    } else {
        db_desc.first = {};
    }
    // bbport: the G-buffer pass (5+ color targets) holds the scene depth, and its constants the
    // main camera (shadow passes bind the same layout with the light's camera).
    const bool scene_gbuffer = std::popcount(key.mrt_mask) >= 5 && db_desc.first;
    if (scene_gbuffer && !upscaler->Enabled() && BbSettings::Get().ultrawide_width) {
        const auto& size = texture_cache.GetImage(db_desc.first).info.size;
        auto& settings = BbSettings::Get();
        if (settings.active_render_width != int(size.width) ||
            settings.active_render_height != int(size.height)) {
            settings.active_render_width = size.width;
            settings.active_render_height = size.height;
            std::printf("Native ultrawide: observed scene depth %ux%u (no host scaling)\n",
                        size.width, size.height);
        }
    }
    gbuffer_draw = camera_motion->Enabled() && scene_gbuffer;
    if (gbuffer_draw) {
        camera_motion->OnGBufferPass(db_desc.first);
    }
    if (upscaler->Enabled() && cb_descs[0].first) {
        upscaler->OnColorTarget(cb_descs[0].first);
    }
    // bbport: scene color: a full-size RGBA16F target drawn with the scene depth.
    if (upscaler->Enabled() && db_desc.first && db_desc.first == camera_motion->Depth() &&
        cb_descs[0].first && std::popcount(key.mrt_mask) <= 2) {
        const auto& color = texture_cache.GetImage(cb_descs[0].first);
        const auto& depth = texture_cache.GetImage(db_desc.first);
        if (color.info.pixel_format == vk::Format::eR16G16B16A16Sfloat &&
            color.info.size.width == depth.info.size.width &&
            color.info.size.height == depth.info.size.height) {
            upscaler->OnSceneColor(cb_descs[0].first);
            // Blended geometry without depth writes (not full-screen passes): transparents and
            // effects start. Blended layers writing depth (decals, wet/blood ground) are
            // surfaces and stay in the history.
            if (regs.blend_control[0].enable && !regs.color_buffers[0].info.blend_bypass &&
                !regs.depth_control.depth_write_enable &&
                (regs.num_indices > 6 || regs.num_instances.NumInstances() > 1)) {
                upscaler->OnBlendedSceneDraw();
            } else if (regs.num_indices <= 6 && regs.num_instances.NumInstances() <= 1) {
                // A full-screen pass over the scene (the fog composite): the transparents are in.
                upscaler->OnSceneComposite();
            }
        }
    }
}

static std::pair<u32, u32> GetDrawOffsets(
    const AmdGpu::Regs& regs, const Shader::Info& info,
    const std::optional<Shader::Gcn::FetchShaderData>& fetch_shader) {
    u32 vertex_offset = regs.index_offset;
    u32 instance_offset = 0;
    if (fetch_shader) {
        if (vertex_offset == 0 && fetch_shader->vertex_offset_sgpr != -1) {
            vertex_offset = info.UserData()[fetch_shader->vertex_offset_sgpr];
        }
        if (fetch_shader->instance_offset_sgpr != -1) {
            instance_offset = info.UserData()[fetch_shader->instance_offset_sgpr];
        }
    }
    return {vertex_offset, instance_offset};
}

void Rasterizer::EliminateFastClear() {
    auto& col_buf = Regs().color_buffers[0];
    if (!col_buf || !col_buf.info.fast_clear) {
        return;
    }
    VideoCore::TextureCache::ImageDesc desc(col_buf, CbExtent(0));
    const auto image_id = texture_cache.FindImage(desc);
    const auto& image_view = texture_cache.FindRenderTarget(image_id, desc);
    if (!texture_cache.IsMetaCleared(col_buf.CmaskAddress(), col_buf.view.slice_start)) {
        return;
    }
    for (u32 slice = col_buf.view.slice_start; slice <= col_buf.view.slice_max; ++slice) {
        texture_cache.TouchMeta(col_buf.CmaskAddress(), slice, false);
    }
    auto& image = texture_cache.GetImage(image_id);
    const auto clear_value = LiverpoolToVK::ColorBufferClearValue(col_buf);

    ScopeMarkerBegin(fmt::format("EliminateFastClear:MRT={:#x}:M={:#x}", col_buf.Address(),
                                 col_buf.CmaskAddress()));
    runtime.ClearImage(&image, desc.view_info.range, clear_value);
    ScopeMarkerEnd();
}

// bbport: two-stage draw pipeline (vk_draw_pipe.h). Packet layout, 8-byte aligned parts:
// DrawPacket, u16 block indices, u32 block words (RegDirty::BlockWords each), then per stage a
// PacketStage with its user data and flattened user data, then (verification) the full file.
namespace {
enum class PacketKind : u32 { Draw, Task, Dispatch, Special, Indirect, IndirectDispatch };
struct TaskPacket {
    PacketKind kind;
    u32 size;
    Rasterizer::OrderedTask task;
};
struct DrawPacket {
    PacketKind kind;
    const Pipeline* pipeline;
    const PreparedDraw* prepared;
    u32 index_offset;
    u8 is_indexed;
    u8 regs_reset;
    u16 num_blocks;
    u32 num_stages;
    u32 verify;
    std::array<AmdGpu::CbDbExtent, AmdGpu::NUM_COLOR_BUFFERS> cb_extent;
    AmdGpu::CbDbExtent db_extent;
    u64 ring_end; ///< constant ring position after this packet's copies
};
struct PacketStage {
    const Shader::Info* info;
    VAddr pgm_base;
    u32 ud_size;
    u32 flat_size;
    u32 num_ring;
    u32 pad;
};
constexpr u32 AlignPacket(u32 size) {
    return (size + 7) & ~7u;
}
u32 VerifyInterval() {
    static const u32 interval = [] {
        const char* env = std::getenv("BB_PIPE_VERIFY");
        return env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
    }();
    return interval;
}
} // namespace

bool Rasterizer::DrawPipeWanted() {
    const char* env = std::getenv("BB_DRAW_PIPE");
    if (env && env[0]) {
        return env[0] == '1';
    }
    // Stage B spins while draws flow. Measured ahead with 16 threads (+19%) and with 4 cores /
    // 8 threads (taskset, Steam Deck-like: +18%).
    return BbThreads::Available() >= 8;
}

bool Rasterizer::UseDrawPipe() const {
    return draw_pipe && !host_markers_enabled && !BbToggle::Disabled(BbToggle::DrawPipeline);
}

bool Rasterizer::OnStageA() const {
    return std::this_thread::get_id() == liverpool->GetGpuCommandProcessorThread();
}

namespace {
/// Stage A: cycles waited per drain site (BB_FRAME_STATS), keyed by function name and line.
std::unordered_map<const char*, std::unordered_map<u32, u64>> drain_sites;
thread_local Rasterizer* srt_pending_owner = nullptr;
} // namespace

void Rasterizer::ClearPendingReplicateWrites() noexcept {
    pending_replicate_writes.clear();
    if (srt_pending_owner == this) {
        Shader::srt_pending_write_min = ~0ULL;
        Shader::srt_pending_write_max = 0;
        Shader::srt_pending_write_hook = nullptr;
        srt_pending_owner = nullptr;
    }
}

void Rasterizer::NotePendingReplicateWrite(VAddr address, u64 size) {
    if (!draw_pipe || !size || !OnStageA()) {
        return;
    }
    const u64 position = draw_pipe->Head();
    const VAddr end = address + size;
    srt_pending_owner = this;
    Shader::srt_pending_write_hook = &SrtPendingWriteDrain;
    for (auto& write : pending_replicate_writes) {
        if (address <= write.end && write.begin <= end) {
            write.begin = std::min(write.begin, address);
            write.end = std::max(write.end, end);
            write.position = position;
            Shader::srt_pending_write_min = std::min<u64>(Shader::srt_pending_write_min, write.begin);
            Shader::srt_pending_write_max = std::max<u64>(Shader::srt_pending_write_max, write.end);
            return;
        }
    }
    pending_replicate_writes.push_back({address, end, position});
    Shader::srt_pending_write_min = std::min<u64>(Shader::srt_pending_write_min, address);
    Shader::srt_pending_write_max = std::max<u64>(Shader::srt_pending_write_max, end);
}

void Rasterizer::DrainIfPendingReplicateOverlaps(VAddr address, u32 size) {
    if (!draw_pipe || !size || pending_replicate_writes.empty()) {
        return;
    }
    std::erase_if(pending_replicate_writes, [&](const PendingWrite& write) {
        return draw_pipe->Reached(write.position);
    });
    u64 min_addr = ~0ULL;
    u64 max_addr = 0;
    const VAddr end = address + size;
    bool overlaps = false;
    for (const auto& write : pending_replicate_writes) {
        min_addr = std::min<u64>(min_addr, write.begin);
        max_addr = std::max<u64>(max_addr, write.end);
        if (address < write.end && write.begin < end) {
            overlaps = true;
        }
    }
    Shader::srt_pending_write_min = min_addr;
    Shader::srt_pending_write_max = max_addr;
    if (overlaps) {
        ++srt_replicate_drains;
        DrainDrawPipe(DrawPipe::ReasonRasterizer);
    }
}

void Rasterizer::SrtPendingWriteDrain(u64 address, u32 size) {
    if (srt_pending_owner) {
        srt_pending_owner->DrainIfPendingReplicateOverlaps(address, size);
    }
}

bool Rasterizer::ReadRingBinding(const Shader::Info& stage, u32 index, void* dst, u64 bytes) const {
    if (!constant_ring || !num_ring_stages || !bytes) {
        return false;
    }
    const RingBinding* ring = FindRingBinding(stage, index);
    if (!ring || ring->size < bytes) {
        return false;
    }
    std::memcpy(dst, constant_ring->Data(ring->offset), bytes);
    return true;
}

void Rasterizer::DrainDrawPipe(u32 reason, u32 line, const char* function) {
    if (!draw_pipe || !OnStageA()) {
        return;
    }
    static const bool stats = std::getenv("BB_FRAME_STATS") != nullptr;
    if (!stats) {
        draw_pipe->Drain(reason);
        ClearPendingReplicateWrites();
        return;
    }
    const u64 before = draw_pipe->drain_cycles;
    draw_pipe->Drain(reason);
    ClearPendingReplicateWrites();
    if (const u64 waited = draw_pipe->drain_cycles - before) {
        drain_sites[function][line] += waited;
    }
}

bool Rasterizer::IsGpuSideThread() const {
    return OnStageA() || DrawPipe::OnStageB();
}

bool Rasterizer::IsGpuSideThreadId(u32 tid) const {
    // The userfaultfd thread handles the fault while the faulting thread waits: without locks
    // only if that thread owns the caches. The GPU command thread does not while the draw
    // recording thread may be running, so its faults take the locked path of guest threads.
    if (draw_pipe) {
        return tid == draw_pipe->StageBThreadId();
    }
    return tid == liverpool->GetGpuCommandProcessorThreadId();
}

void Rasterizer::NotePendingGpuWrite(VAddr address, u64 size) {
    if (!draw_pipe || !size) {
        return;
    }
    // Draws write the same buffers over and over: an entry for the range only moves on.
    const u64 position = draw_pipe->Head();
    const VAddr end = address + size;
    for (auto& write : pending_writes) {
        if (address <= write.end && write.begin <= end) {
            write.begin = std::min(write.begin, address);
            write.end = std::max(write.end, end);
            write.position = position;
            pending_min = std::min(pending_min, address);
            pending_max = std::max(pending_max, end);
            return;
        }
    }
    pending_writes.push_back({address, end, position});
    pending_min = std::min(pending_min, address);
    pending_max = std::max(pending_max, end);
}

bool Rasterizer::PendingWriteOverlaps(VAddr address, u64 size) {
    if (pending_writes.empty() || address >= pending_max || address + size <= pending_min) {
        return false;
    }
    // Now and then drop entries whose writes the recording thread has done: the bounds shrink.
    if ((++pending_checks & 63) == 0) {
        std::erase_if(pending_writes, [&](const PendingWrite& write) {
            return draw_pipe->Reached(write.position);
        });
        pending_min = ~VAddr{0};
        pending_max = 0;
        for (const auto& write : pending_writes) {
            pending_min = std::min(pending_min, write.begin);
            pending_max = std::max(pending_max, write.end);
        }
    }
    const VAddr end = address + size;
    for (const auto& write : pending_writes) {
        if (address < write.end && write.begin < end && !draw_pipe->Reached(write.position)) {
            return true;
        }
    }
    return false;
}

bool Rasterizer::PendingWriteOverlapsAfter(VAddr address, u64 size, u64 after_position) {
    if (!draw_pipe || !size || pending_writes.empty() || address >= pending_max ||
        address + size <= pending_min) {
        return false;
    }
    const VAddr end = address + size;
    for (const auto& write : pending_writes) {
        if (write.position > after_position && address < write.end && write.begin < end &&
            !draw_pipe->Reached(write.position)) {
            return true;
        }
    }
    return false;
}

void Rasterizer::CollectRingBindings(
    const Shader::Info& stage, const PreparedDraw* prepared,
    boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS>& out, PacketWrites& writes,
    const AmdGpu::ComputeProgram* cs) {
    const PreparedStage* prepared_stage = nullptr;
    if (prepared && !BbToggle::Disabled(BbToggle::PreparedResources)) {
        for (u32 i = 0; i < prepared->num_stages; ++i) {
            const auto& candidate = prepared->stages[i];
            if (&candidate.program->info == &stage &&
                candidate.num_buffers == stage.buffers.size()) {
                prepared_stage = &candidate;
                break;
            }
        }
    }
    const auto& limits = device.GetLimits();
    const u64 alignment = std::max<u64>(limits.storage_alignment, limits.uniform_alignment);
    const auto copy = [&](u32 index, const void* source, VAddr address, u64 size) {
        const auto offset = constant_ring->Allocate(size, alignment);
        if (!offset) {
            if (SotcStageProfile::Enabled()) {
                SotcStageProfile::ring_alloc_fail.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        if (SotcStageProfile::Enabled()) {
            SotcStageProfile::ring_copied.fetch_add(1, std::memory_order_relaxed);
        }
        u8* dst = constant_ring->Data(*offset);
        if (source) {
            std::memcpy(dst, source, size);
        } else {
            memory->CopySparseMemory(address, dst, size);
            if (FrameCapture::Tracing()) {
                FrameCapture::Trace(fmt::format("R {} {:08x} {:#x} {}", u32(stage.sw_stage),
                                                u32(stage.pgm_hash), address, size));
            }
        }
        out.push_back({index, static_cast<u32>(size), *offset, address});
    };
    for (u32 index = 0; index < stage.buffers.size(); ++index) {
        const auto& desc = stage.buffers[index];
        if (desc.IsSpecial()) {
            if (desc.buffer_type == Shader::BufferType::Flatbuf &&
                !stage.flattened_ud_buf.empty()) {
                copy(index, stage.flattened_ud_buf.data(), 0,
                     stage.flattened_ud_buf.size() * sizeof(u32));
            }
            continue;
        }
        const auto vsharp = prepared_stage ? prepared_stage->buffer_sharps[index]
                                           : desc.GetSharp(stage);
        const VAddr address = vsharp.base_address;
        if (address == 0 || vsharp.GetSize() == 0) {
            continue;
        }
        u64 size = memory->ClampRangeSize(address, vsharp.GetSize());
        if (desc.is_written) {
            if (cs && stage.pgm_hash == 0x50784801u && index == 2 && stage.buffers.size() >= 3) {
                const auto control = stage.buffers[0].GetSharp(stage);
                if (control.base_address && control.GetSize() >= 2 * sizeof(u32) &&
                    !PendingWriteOverlaps(control.base_address, 2 * sizeof(u32)) &&
                    !buffer_cache.IsRegionGpuModified(control.base_address, 2 * sizeof(u32))) {
                    std::array<u32, 2> params{};
                    if (runtime_memory_read_backing(control.base_address, params.data(),
                                                    sizeof(params))) {
                        const u64 count = std::min<u64>(
                            {params[0], cs->user_data[6], u64(cs->dim_x) * 64});
                        size = std::min<u64>(size, count * sizeof(u32));
                    }
                }
            }
            if (size != 0) {
                writes.emplace_back(address, size);
            }
            continue;
        }
        // The stream path of BufferCache::ObtainBuffer, taken here: small, read-only, not
        // written by the GPU (now or by work still queued for the recording thread).
        if (size == 0 || size > VideoCore::BufferCache::STREAM_THRESHOLD) {
            continue;
        }
        if (buffer_cache.IsRegionGpuModified(address, size)) {
            if (SotcStageProfile::Enabled()) {
                SotcStageProfile::ring_gpu_mod.fetch_add(1, std::memory_order_relaxed);
            }
            continue;
        }
        if (PendingWriteOverlaps(address, size) ||
            std::ranges::any_of(writes, [address, size](const auto& write) {
                const auto [start, length] = write;
                return address < start + length && start < address + size;
            })) {
            if (SotcStageProfile::Enabled()) {
                SotcStageProfile::ring_pending_wr.fetch_add(1, std::memory_order_relaxed);
            }
            continue;
        }
        copy(index, nullptr, address, size);
    }
}

void Rasterizer::PostDraw(const Pipeline* pipeline, const PreparedDraw* used_prepared,
                          bool is_indexed, u32 index_offset, const AmdGpu::ComputeProgram* cs,
                          const IndirectDraw* indirect) {
    auto& dirty = liverpool->pipe_dirty;
    if (!pipe_synced) {
        // Stage B has not run yet: its register copy starts as this one.
        pipe_regs = liverpool->regs;
        dirty.Clear();
        pipe_synced = true;
    }
    std::array<u16, AmdGpu::RegDirty::NumBlocks> blocks;
    u32 num_blocks = 0;
    dirty.ForEachBlock([&](u32 block) { blocks[num_blocks++] = static_cast<u16>(block); });
    const auto stages =
        pipeline ? pipeline->GetStages() : std::span<const Shader::Info* const>{};
    // Constants: copied here into the ring, the recording thread only binds them.
    thread_local std::array<boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS>,
                            Shader::MaxStageTypes>
        rings;
    PacketWrites writes;
    u32 num_stages = 0;
    bool is_replicate_dispatch = false;
    u32 size = sizeof(DrawPacket) + AlignPacket(num_blocks * sizeof(u16)) +
               num_blocks * AmdGpu::RegDirty::BlockWords * sizeof(u32);
    for (const auto* stage : stages) {
        if (stage) {
            if (cs && stage->pgm_hash == 0x50784801u) {
                is_replicate_dispatch = true;
            }
            auto& ring = rings[num_stages];
            ring.clear();
            if (constant_ring && !BbToggle::Disabled(BbToggle::ConstantRing)) {
                CollectRingBindings(*stage, used_prepared, ring, writes, cs);
            }
            ++num_stages;
            size += sizeof(PacketStage) +
                    AlignPacket(u32(stage->user_data.size() + stage->flattened_ud_buf.size()) *
                                sizeof(u32)) +
                    u32(ring.size() * sizeof(RingBinding));
        }
    }
    if (cs) {
        size += AlignPacket(sizeof(AmdGpu::ComputeProgram));
    }
    if (indirect) {
        size += AlignPacket(sizeof(IndirectDraw));
    }
    const u32 interval = VerifyInterval();
    const bool verify = interval && (draw_pipe->packets % interval) == 0;
    if (verify) {
        size += sizeof(AmdGpu::Regs);
    }

    u8* out = draw_pipe->Begin(size);
    u8* const start = out;
    auto& packet = *reinterpret_cast<DrawPacket*>(out);
    packet.kind = cs         ? (indirect ? PacketKind::IndirectDispatch : PacketKind::Dispatch)
                  : indirect ? PacketKind::Indirect
                  : pipeline ? PacketKind::Draw
                             : PacketKind::Special;
    packet.pipeline = pipeline;
    packet.prepared = used_prepared;
    packet.index_offset = index_offset;
    packet.is_indexed = is_indexed;
    packet.regs_reset = dirty.reset;
    packet.num_blocks = static_cast<u16>(num_blocks);
    packet.num_stages = num_stages;
    packet.verify = verify;
    packet.cb_extent = liverpool->last_cb_extent;
    packet.db_extent = liverpool->last_db_extent;
    packet.ring_end = constant_ring ? constant_ring->Position() : 0;
    out += sizeof(DrawPacket);
    std::memcpy(out, blocks.data(), num_blocks * sizeof(u16));
    out += AlignPacket(num_blocks * sizeof(u16));
    for (u32 i = 0; i < num_blocks; ++i) {
        std::memcpy(out,
                    liverpool->regs.reg_array.data() + blocks[i] * AmdGpu::RegDirty::BlockWords,
                    AmdGpu::RegDirty::BlockWords * sizeof(u32));
        out += AmdGpu::RegDirty::BlockWords * sizeof(u32);
    }
    u32 stage_index = 0;
    for (const auto* stage : stages) {
        if (!stage) {
            continue;
        }
        const auto& ring = rings[stage_index++];
        auto& header = *reinterpret_cast<PacketStage*>(out);
        header = {stage,
                  stage->pgm_base,
                  static_cast<u32>(stage->user_data.size()),
                  static_cast<u32>(stage->flattened_ud_buf.size()),
                  static_cast<u32>(ring.size()),
                  0};
        out += sizeof(PacketStage);
        std::memcpy(out, ring.data(), ring.size() * sizeof(RingBinding));
        out += ring.size() * sizeof(RingBinding);
        std::memcpy(out, stage->user_data.data(), stage->user_data.size_bytes());
        std::memcpy(out + stage->user_data.size_bytes(), stage->flattened_ud_buf.data(),
                    stage->flattened_ud_buf.size() * sizeof(u32));
        out += AlignPacket(u32(stage->user_data.size() + stage->flattened_ud_buf.size()) *
                           sizeof(u32));
    }
    if (cs) {
        std::memcpy(out, cs, sizeof(AmdGpu::ComputeProgram));
        out += AlignPacket(sizeof(AmdGpu::ComputeProgram));
    }
    if (indirect) {
        std::memcpy(out, indirect, sizeof(IndirectDraw));
        out += AlignPacket(sizeof(IndirectDraw));
    }
    if (verify) {
        std::memcpy(out, &liverpool->regs, sizeof(AmdGpu::Regs));
        out += sizeof(AmdGpu::Regs);
    }
    dirty.Clear();
    draw_pipe->Commit(static_cast<u32>(out - start));
    // The position before Commit belongs to the preceding packet and can already be consumed.
    for (const auto& [address, size] : writes) {
        NotePendingGpuWrite(address, size);
        if (is_replicate_dispatch) {
            NotePendingReplicateWrite(address, size);
        }
    }
    PrintPipeStats();
}

void Rasterizer::RetireSubmission() {
    if (!draw_pipe || !OnStageA()) {
        return;
    }
    while (!pipe_keepalive.empty() && draw_pipe->Reached(pipe_keepalive.front().first)) {
        pipe_keepalive.pop_front();
    }
    if (!draw_pipe->Idle()) {
        pipe_keepalive.emplace_back(draw_pipe->Head(), draw_prep->KeepCurrent());
    }
}

bool Rasterizer::RunInOrder(OrderedTask task, const void* data, u32 size, u64 toggle) {
    if (!UseDrawPipe() || BbToggle::Disabled(toggle)) {
        DrainDrawPipe(DrawPipe::ReasonRasterizer);
        task(*this, static_cast<const u8*>(data));
        return false;
    }
    const u32 total = sizeof(TaskPacket) + AlignPacket(size);
    u8* out = draw_pipe->Begin(total);
    *reinterpret_cast<TaskPacket*>(out) = {PacketKind::Task, size, task};
    std::memcpy(out + sizeof(TaskPacket), data, size);
    draw_pipe->Commit(total);
    return true;
}

void Rasterizer::RunDrawPacket(void* context, const u8* data, u32 size) {
    SotcStageProfile::Scope prof_pkt(SotcStageProfile::stage_b.cycles_run_packet);
    if (SotcStageProfile::Enabled()) {
        ++SotcStageProfile::stage_b.packets;
    }
    auto& self = *static_cast<Rasterizer*>(context);
    if (*reinterpret_cast<const PacketKind*>(data) == PacketKind::Task) {
        SotcStageProfile::Scope prof_task(SotcStageProfile::stage_b.cycles_task);
        if (SotcStageProfile::Enabled()) {
            ++SotcStageProfile::stage_b.tasks;
        }
        const auto& task = *reinterpret_cast<const TaskPacket*>(data);
        task.task(self, data + sizeof(TaskPacket));
        return;
    }
    const u64 decode_start = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
    const auto& packet = *reinterpret_cast<const DrawPacket*>(data);
    const u8* in = data + sizeof(DrawPacket);
    const auto* blocks = reinterpret_cast<const u16*>(in);
    in += AlignPacket(packet.num_blocks * sizeof(u16));
    auto& regs = self.pipe_regs;
    if (packet.regs_reset) {
        regs.SetDefaults();
    }
    for (u32 i = 0; i < packet.num_blocks; ++i) {
        std::memcpy(regs.reg_array.data() + blocks[i] * AmdGpu::RegDirty::BlockWords, in,
                    AmdGpu::RegDirty::BlockWords * sizeof(u32));
        in += AmdGpu::RegDirty::BlockWords * sizeof(u32);
    }
    ASSERT(packet.num_stages <= Shader::Info::MaxUdSnapshots);
    for (u32 i = 0; i < packet.num_stages; ++i) {
        const auto& stage = *reinterpret_cast<const PacketStage*>(in);
        in += sizeof(PacketStage);
        self.ring_stages[i] = {stage.info, reinterpret_cast<const RingBinding*>(in),
                               stage.num_ring};
        in += stage.num_ring * sizeof(RingBinding);
        const auto* words = reinterpret_cast<const u32*>(in);
        Shader::Info::ud_snapshots[i] = {stage.info, words, stage.ud_size, words + stage.ud_size,
                                         stage.flat_size, stage.pgm_base};
        in += AlignPacket((stage.ud_size + stage.flat_size) * sizeof(u32));
    }
    Shader::Info::num_ud_snapshots = packet.num_stages;
    self.num_ring_stages = packet.num_stages;
    const AmdGpu::ComputeProgram* cs = nullptr;
    if (packet.kind == PacketKind::Dispatch || packet.kind == PacketKind::IndirectDispatch) {
        cs = reinterpret_cast<const AmdGpu::ComputeProgram*>(in);
        in += AlignPacket(sizeof(AmdGpu::ComputeProgram));
    }
    const IndirectDraw* indirect = nullptr;
    if (packet.kind == PacketKind::Indirect || packet.kind == PacketKind::IndirectDispatch) {
        indirect = reinterpret_cast<const IndirectDraw*>(in);
        in += AlignPacket(sizeof(IndirectDraw));
    }
    if (packet.verify) {
        // The resource tables the GPU thread walked must read the same now: else a write
        // still queued here (WriteData, DMA) changed them after that thread read them.
        static u32 flat_reports = 0;
        for (u32 i = 0; i < packet.num_stages && flat_reports < 32; ++i) {
            const auto& snapshot = Shader::Info::ud_snapshots[i];
            const auto& srt = snapshot.info->srt_info;
            // Stages the pipeline selection did not refresh (no user data) keep their tables.
            if (!srt.walker_func || snapshot.flat_size == 0 || snapshot.user_data_size == 0) {
                continue;
            }
            std::vector<u32> flat(snapshot.flat_size);
            std::memcpy(flat.data(), snapshot.user_data,
                        std::min(snapshot.user_data_size, snapshot.flat_size) * sizeof(u32));
            // Pointers in the tables may be stale by now: a fault only skips the check.
            BbRecoverBuf recover;
            if (BB_RECOVER_SET(recover)) {
                runtime_fault_recover = nullptr;
                continue;
            }
            runtime_fault_recover = &recover;
            Shader::RunSrtWalker(srt.walker_func, snapshot.user_data, flat.data());
            runtime_fault_recover = nullptr;
            if (std::memcmp(flat.data(), snapshot.flat, snapshot.flat_size * sizeof(u32)) != 0) {
                u32 first = 0, count = 0;
                for (u32 w = 0; w < snapshot.flat_size; ++w) {
                    if (flat[w] != snapshot.flat[w]) {
                        first = count++ ? first : w;
                    }
                }
                std::printf("Draw pipe: resource tables of shader %016llx changed after the GPU "
                            "thread read them (%u of %u words, first %u: %#x -> %#x, user data "
                            "%u words)\n",
                            static_cast<unsigned long long>(snapshot.info->pgm_hash), count,
                            snapshot.flat_size, first, snapshot.flat[first], flat[first],
                            snapshot.user_data_size);
                ++flat_reports;
            }
        }
        const auto* live = reinterpret_cast<const AmdGpu::Regs*>(in);
        in += sizeof(AmdGpu::Regs);
        static u32 reports = 0;
        for (u32 block = 0; block < AmdGpu::RegDirty::NumBlocks && reports < 32; ++block) {
            const u32 at = block * AmdGpu::RegDirty::BlockWords;
            if (std::memcmp(regs.reg_array.data() + at, live->reg_array.data() + at,
                            AmdGpu::RegDirty::BlockWords * sizeof(u32)) != 0) {
                for (u32 w = at; w < at + AmdGpu::RegDirty::BlockWords; ++w) {
                    if (regs.reg_array[w] != live->reg_array[w]) {
                        std::printf("Draw pipe: register copy differs at word %#x (%#x vs %#x)\n",
                                    w, regs.reg_array[w], live->reg_array[w]);
                        ++reports;
                        break;
                    }
                }
            }
        }
    }
    ASSERT(static_cast<u32>(in - data) == size);
    if (SotcStageProfile::Enabled()) {
        SotcStageProfile::stage_b.cycles_decode += bbport::CpuCycles() - decode_start;
    }
    stage_regs = &regs;
    self.pipe_cb_extent = packet.cb_extent;
    self.pipe_db_extent = packet.db_extent;
    if (packet.kind == PacketKind::Special) {
        SotcStageProfile::Scope prof_spec(SotcStageProfile::stage_b.cycles_filter_special);
        // A draw FilterDraw handles (fast clear elimination, resolve, depth copy, skip).
        FrameCapture::Poll();
        self.scheduler.PopPendingOperations();
        self.FilterDraw();
    } else if (cs) {
        stage_cs = cs;
        const auto* pipeline = static_cast<const ComputePipeline*>(packet.pipeline);
        if (indirect) {
            SotcStageProfile::Scope prof_id(SotcStageProfile::stage_b.cycles_dispatch_indirect);
            self.DispatchIndirectRecord(pipeline, indirect->args, indirect->stride);
        } else {
            SotcStageProfile::Scope prof_d(SotcStageProfile::stage_b.cycles_dispatch);
            self.DispatchRecord(pipeline);
        }
        stage_cs = nullptr;
    } else if (indirect) {
        SotcStageProfile::Scope prof_ind(SotcStageProfile::stage_b.cycles_draw_indirect);
        self.DrawIndirectRecord(static_cast<const GraphicsPipeline*>(packet.pipeline),
                                packet.is_indexed, *indirect);
    } else {
        SotcStageProfile::Scope prof_dd(SotcStageProfile::stage_b.cycles_draw_direct);
        self.DrawRecord(static_cast<const GraphicsPipeline*>(packet.pipeline), packet.prepared,
                        packet.is_indexed, packet.index_offset);
    }
    Shader::Info::num_ud_snapshots = 0;
    self.num_ring_stages = 0;
    if (self.constant_ring) {
        SotcStageProfile::Scope prof_stamp(SotcStageProfile::stage_b.cycles_ring_stamp);
        self.constant_ring->Stamp(packet.ring_end);
    }
}

void Rasterizer::PrintPipeStats() {
    static const bool stats = std::getenv("BB_FRAME_STATS") != nullptr;
    if ((!stats && !SotcStageProfile::Enabled()) || (draw_pipe->packets & 1023) != 0) {
        return;
    }
    static auto window = std::chrono::steady_clock::now();
    static u64 last_packets = 0, last_drains = 0, last_drain_cycles = 0, last_busy = 0;
    static u64 last_tsc = bbport::CpuCycles();
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - window).count();
    if (seconds < 5.0) {
        return;
    }
    const u64 tsc = bbport::CpuCycles();
    const double cycles = double(tsc - last_tsc);
    const u64 busy = draw_pipe->busy_cycles.load(std::memory_order_relaxed);
    std::printf("Draw pipe: %.0f draws/s pipelined, %.0f drains/s that waited, stage A waited "
                "%.1f%%, stage B busy %.1f%%\n",
                (draw_pipe->packets - last_packets) / seconds,
                (draw_pipe->drains - last_drains) / seconds,
                100.0 * (draw_pipe->drain_cycles - last_drain_cycles) / cycles,
                100.0 * (busy - last_busy) / cycles);
    std::printf("  drains by reason/s:");
    for (u32 r = 0; r < DrawPipe::NumReasons; ++r) {
        if (const u64 n = draw_pipe->drains_by_reason[r]) {
            static constexpr const char* names[] = {"ConstRam", "commands", "compute",
                                                    "submission end", "draw", "rasterizer"};
            const double share = 100.0 * draw_pipe->cycles_by_reason[r] / cycles;
            draw_pipe->cycles_by_reason[r] = 0;
            if (r < 256) {
                std::printf(" %s=%.0f (%.1f%%)",
                            magic_enum::enum_name(AmdGpu::PM4ItOpcode(r)).data(), n / seconds,
                            share);
            } else {
                std::printf(" %s=%.0f (%.1f%%)", names[r - 256], n / seconds, share);
            }
        }
    }
    std::printf("\n  stage A waits over 0.5%%:");
    for (const auto& [function, lines] : drain_sites) {
        for (const auto& [line, waited] : lines) {
            if (waited * 200 > cycles) {
                std::printf(" %s:%u %.1f%%", function, line, 100.0 * waited / cycles);
            }
        }
    }
    if (srt_replicate_drains) {
        std::printf(" [srtRepDrains=%llu]", static_cast<unsigned long long>(srt_replicate_drains));
        srt_replicate_drains = 0;
    }
    std::printf("\n");
    SotcStageProfile::PrintAndReset(seconds);
    drain_sites.clear();
    draw_pipe->drains_by_reason = {};
    window = now;
    last_tsc = tsc;
    last_packets = draw_pipe->packets;
    last_drains = draw_pipe->drains;
    last_drain_cycles = draw_pipe->drain_cycles;
    last_busy = busy;
}

bool Rasterizer::FilterDrawPasses() const {
    // FilterDraw's checks without its side effects: false when it would skip the draw or run
    // a pass of its own (fast clear elimination, resolve, depth/stencil copy).
    const auto& regs = Regs();
    using Mode = AmdGpu::ColorControl::OperationMode;
    const auto mode = regs.color_control.mode;
    if (mode == Mode::EliminateFastClear || mode == Mode::FmaskDecompress ||
        mode == Mode::Resolve || regs.primitive_type == AmdGpu::PrimitiveType::None) {
        return false;
    }
    const bool depth_copy =
        regs.depth_render_override.force_z_dirty && regs.depth_render_override.force_z_valid &&
        regs.depth_buffer.DepthValid() && regs.depth_buffer.DepthWriteValid() &&
        regs.depth_buffer.DepthAddress() != regs.depth_buffer.DepthWriteAddress();
    const bool stencil_copy =
        regs.depth_render_override.force_stencil_dirty &&
        regs.depth_render_override.force_stencil_valid && regs.depth_buffer.StencilValid() &&
        regs.depth_buffer.StencilWriteValid() &&
        regs.depth_buffer.StencilAddress() != regs.depth_buffer.StencilWriteAddress();
    return !(mode == Mode::Disable && (depth_copy || stencil_copy));
}

static bool TraceSotcOwnerDraw(const AmdGpu::Regs& regs) {
    static const bool enabled = std::getenv("SOTC_SHRINE_DEPTH_OWNER") != nullptr;
    return enabled && sotc_srt_test_armed && regs.num_indices == 24780;
}

void Rasterizer::Draw(bool is_indexed, u32 index_offset, const PreparedDraw* prepared) {
    RENDERER_TRACE;
    BbStats::draws.fetch_add(1, std::memory_order_relaxed);
    // BB_DROP_TESS=1/2/3 (measurement only, wrong image): drop tessellated draws (1), rect and
    // quad lists (2) or both (3), to bound what MoltenVK's tessellation pass splits cost.
    static const int drop_tess = [] {
        const char* env = std::getenv("BB_DROP_TESS");
        return env ? std::atoi(env) : 0;
    }();
    if (drop_tess) {
        const auto& r = liverpool->regs;
        const bool rect = r.primitive_type == AmdGpu::PrimitiveType::RectList ||
                          r.primitive_type == AmdGpu::PrimitiveType::QuadList;
        if (((drop_tess & 1) && r.stage_enable.hs_en) ||
            ((drop_tess & 2) && rect && !r.stage_enable.hs_en)) {
            return;
        }
    }
    if (BbStats::enabled) {
        // Draws MoltenVK runs through its tessellation emulation (a pass split each).
        const auto& r = liverpool->regs;
        if (r.stage_enable.hs_en) {
            BbStats::tess_draws.fetch_add(1, std::memory_order_relaxed);
        } else if (r.primitive_type == AmdGpu::PrimitiveType::RectList ||
                   r.primitive_type == AmdGpu::PrimitiveType::QuadList) {
            BbStats::rect_draws.fetch_add(1, std::memory_order_relaxed);
        }
    }

    const bool trace_owner = TraceSotcOwnerDraw(Regs());
    if (trace_owner) {
        const auto& regs = Regs();
        std::printf("Scene capture: owner direct index=%#llx ps=%#llx write=%u compare=%u indexed=%d viewport=%gx%g\n",
                    static_cast<unsigned long long>(regs.index_base_address.Address<VAddr>() + index_offset),
                    static_cast<unsigned long long>(regs.ps_program.Address<u32*>() ?
                        AmdGpu::GetParams(regs.ps_program).hash : 0),
                    unsigned(regs.depth_control.depth_write_enable),
                    unsigned(regs.depth_control.depth_func), is_indexed,
                    regs.viewports[0].xscale * 2, regs.viewports[0].yscale * 2);
    }
    // bbport: with the draw pipeline this thread only selects the pipeline and hands the draw
    // to the recording thread (DrawRecord there); draws FilterDraw handles itself run here.
    const bool pipelined = UseDrawPipe();
    if (pipelined && !FilterDrawPasses() &&
        !BbToggle::Disabled(BbToggle::PipelinedMemoryWrites)) {
        PostDraw(nullptr, nullptr, false, 0);
        return;
    }
    if (!pipelined || !FilterDrawPasses()) {
        DrainDrawPipe(DrawPipe::ReasonDraw);
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
        if (!FilterDraw()) {
            if (trace_owner) std::puts("Scene capture: owner filtered");
            return;
        }
    }
    const auto& regs = Regs();
    const auto& viewport = regs.viewports[0];
    // The same shader and geometry also draw into a 1024x512 depth atlas.
    const bool scene_viewport = (std::abs(viewport.xscale) == 960.0f &&
                                 std::abs(viewport.yscale) == 540.0f) ||
                                (std::abs(viewport.xscale) == 640.0f &&
                                 std::abs(viewport.yscale) == 360.0f);
    sotc_srt_test_selected = sotc_srt_test_armed && is_indexed && regs.num_indices == 12195 &&
                             regs.depth_control.depth_write_enable && scene_viewport;
    static const bool probe_material = std::getenv("SOTC_SYNC_MATERIAL") != nullptr;
    sotc_material_selecting = probe_material && sotc_srt_test_armed &&
        !sotc_material_attempted && sotc_depth_index_address && is_indexed &&
        scene_viewport && regs.num_indices == 12195 &&
        regs.index_base_address.Address<VAddr>() == sotc_depth_index_address &&
        !regs.depth_control.depth_write_enable;
    const bool wait_for_material = sotc_material_selecting;
    if (wait_for_material) {
        sotc_material_attempted = true;
        sotc_material_snapshots = {};
    }
    static const bool probe_lighting = std::getenv("SOTC_SYNC_LIGHTING") != nullptr;
    if (probe_lighting && sotc_srt_test_armed && sotc_material_attempted &&
        !sotc_lighting_attempted && regs.ps_program.Address<u32*>()) {
        sotc_lighting_selecting = AmdGpu::GetParams(regs.ps_program).hash == SotcLightingPs;
        sotc_lighting_attempted |= sotc_lighting_selecting;
    }
    sotc_model_material_selecting = sotc_model_material_probe && sotc_srt_test_armed &&
        !sotc_model_material_sampled && sotc_depth_index_address && is_indexed &&
        scene_viewport && regs.num_indices == 12195 && !regs.depth_control.depth_write_enable &&
        regs.index_base_address.Address<VAddr>() == sotc_depth_index_address &&
        regs.ps_program.Address<u32*>() && AmdGpu::GetParams(regs.ps_program).hash == SotcMaterialPs;
    if (sotc_model_material_selecting) {
        sotc_model_material_words = 0;
        sotc_model_fragment_reads = 0;
        sotc_model_material_other = 0;
    }
    const bool wait_for_color_pipeline = wait_for_material || sotc_lighting_selecting ||
                                         sotc_model_material_selecting;
    sotc_draw_used_shared = false;
    sotc_graphics_selecting = true;
    const GraphicsPipeline* pipeline = pipeline_cache.GetGraphicsPipeline(
        {}, prepared, wait_for_color_pipeline ? &wait_for_color_pipeline :
                                               &sotc_srt_snapshot_in_selection,
        sotc_lighting_selecting ? 2'500'000'000 : 500'000'000, trace_owner);
    sotc_model_material_selecting = false;
    sotc_graphics_selecting = false;
    sotc_expanded_draws += pipeline && sotc_draw_used_shared;
    sotc_lighting_draw = sotc_lighting_selecting && pipeline && sotc_material_snapshots[2].captured;
    sotc_lighting_selecting = false;
    sotc_material_selecting = false;
    const auto* material_vs = pipeline ? pipeline->GetStages()[u32(Shader::SwStage::Vertex)] : nullptr;
    sotc_material_draw = wait_for_material && material_vs && material_vs->pgm_hash == SotcMaterialVs &&
                         (sotc_material_snapshots[0].captured || sotc_material_snapshots[1].captured);
    sotc_srt_corrected_draw = sotc_srt_snapshot_in_selection && pipeline;
    if (sotc_srt_snapshot_in_selection) {
        std::printf("SotC shader-table sync: %u supplied reads during one draw selection, pipeline=%s\n",
                    sotc_srt_words_served, pipeline ? "ready" : "unavailable");
        if (pipeline) {
            const auto* vertex = pipeline->GetStages()[u32(Shader::SwStage::Vertex)];
            if (vertex && vertex->pgm_hash == 0x1fecb550 && vertex->FlatUserData().size() >= 48) {
                const auto flat = vertex->FlatUserData();
                std::printf("SotC shader-table sync: selected flat words=%08x,%08x,%08x,%08x\n",
                            flat[44], flat[45], flat[46], flat[47]);
            }
        }
        sotc_srt_snapshot_in_selection = false;
    }
    sotc_srt_test_selected = false;
    const PreparedDraw* used_prepared = pipeline_cache.UsedPrepared();
    if (prepared) {
        draw_prep->Count(pipeline != nullptr &&
                         prepared->state.load(std::memory_order_acquire) == PreparedDraw::Ready &&
                         prepared->reg_checksum == liverpool->gfx_reg_checksum);
    }
    if (!pipeline) {
        return;
    }
    if (pipelined && FilterDrawPasses()) {
        PostDraw(pipeline, used_prepared, is_indexed, index_offset);
        return;
    }
    DrawRecord(pipeline, used_prepared, is_indexed, index_offset);
    sotc_material_draw = false;
    sotc_lighting_draw = false;
    sotc_srt_corrected_draw = false;
}

// Optional SotC capture keyed to the game's lighting, HUD and scan-out draws.
// Keep the exact attachment view selected by the producer, including mip and slice.
struct SotcTarget {
    Metal::Object view;
    VideoCore::ImageId id;
    u64 uid{};
    VAddr address{};
    u32 width{}, height{}, level{}, slice{}, z{};
    vk::Format format{};
};

static bool sotc_depth_probe_armed;
static u32 sotc_probe_ordinal;
static std::atomic<VAddr> sotc_capture_display{0};
static bool sotc_capture_tonemap_output = false;
static bool sotc_taa_sampled = false;
static bool sotc_taa_history_overridden = false;

static bool SotcTaaCapturePending() {
    static const bool enabled = std::getenv("SOTC_TAA_INPUTS") != nullptr;
    static const char* dir = std::getenv("SOTC_SCENE_CAPTURE_DIR");
    if (!enabled || !dir || sotc_taa_sampled) return false;
    if (sotc_srt_test_owner && !std::getenv("SOTC_OBSERVE_POST")) return sotc_srt_test_armed;
    const auto path = fmt::format("{}/arm-scene", dir);
    if (auto* file = std::fopen(path.c_str(), "rb")) {
        std::fclose(file);
        return true;
    }
    return false;
}

struct SotcPostWriter {
    VAddr address;
    u64 shader;
    u64 tick;
    const char* kind;
};
static std::array<SotcPostWriter, 64> sotc_post_writers{};
static u32 sotc_post_write_count = 0;

static void NoteSotcPostWriter(VAddr address, u64 shader, u64 tick, const char* kind) {
    // The full-resolution input moved within this allocation range between captures.
    // The dump still requires the exact guest address of the sampled view.
    if (address < 0x7049000000 || address >= 0x704a000000) return;
    sotc_post_writers[sotc_post_write_count++ % sotc_post_writers.size()] = {address, shader, tick, kind};
}

static void DumpSotcPostWriters(VAddr address) {
    const u32 count = std::min(u32(sotc_post_writers.size()), sotc_post_write_count);
    for (u32 i = sotc_post_write_count - count; i < sotc_post_write_count; ++i) {
        const auto& writer = sotc_post_writers[i % sotc_post_writers.size()];
        if (writer.address != address) continue;
        std::printf("Scene capture: post input producer=%s address=%#llx shader=%#llx tick=%llu\n",
                    writer.kind, static_cast<unsigned long long>(writer.address),
                    static_cast<unsigned long long>(writer.shader),
                    static_cast<unsigned long long>(writer.tick));
    }
}

static void NoteSotcMemory(const Metal::Device& device, const char* phase,
                           const VideoCore::BufferCache& cache, VideoCore::TextureCache& textures,
                           Runtime& runtime) {
    static const bool enabled = std::getenv("SOTC_PROBE_MEMORY") != nullptr;
    if (!enabled) return;
    constexpr double mib = 1024.0 * 1024.0;
    std::printf("Scene capture: memory phase=%s metal_allocated_mib=%.2f resident_buffers_mib=%.2f "
                "submitted=%llu completed=%llu\n",
                phase, device.AllocatedSize() / mib, device.ResidentBytes() / mib,
                static_cast<unsigned long long>(device.CurrentTick()),
                static_cast<unsigned long long>(device.KnownGpuTick()));
    u64 guest = 0;
    for (const auto& chunk : cache.GetChunks()) guest += chunk.buffer->SizeBytes();
    const auto staging = runtime.GetStagingPool().BackingBytes();
    std::printf("Scene capture: allocation buckets phase=%s guest_buffers_mib=%.2f "
                "texture_backings_mib=%.2f staging_mib=%.2f,%.2f,%.2f\n",
                phase, guest / mib, textures.AllocatedBackingBytes() / mib,
                staging[0] / mib, staging[1] / mib, staging[2] / mib);
}
bool TakeSotcCaptureDisplay(VAddr address) {
    return address && sotc_capture_display.compare_exchange_strong(address, 0);
}

static void DumpSotcTarget(Metal::Device& device, Scheduler& scheduler, Runtime& runtime,
                           VideoCore::TextureCache& cache, const SotcTarget& target,
                           const char* directory, const char* name) {
    static const bool compact_capture = std::getenv("SOTC_SHRINE_COMPACT_CAPTURE") != nullptr;
    if (!target.view || compact_capture || std::getenv("SOTC_PROBE_POST_INPUTS")) return;
    auto* image = cache.TryGetImage(target.id, target.uid);
    if (!image || image->backing->desc.samples != 1) return;
    const bool depth = target.format == vk::Format::eD32SfloatS8Uint;
    const u32 bytes = target.format == vk::Format::eR16G16B16A16Sfloat ? 8 : 4;
    const u32 row = (target.width * bytes + 255) & ~255U;
    const u32 size = row * target.height;
    if (!size || size > 32_MB) return;
    auto buffer = std::make_shared<VideoCore::Buffer>(device, VideoCore::MemoryType::HostCached,
                                                       0, size, "SotC attachment capture");
    // End the producing encoder, order access, and keep both objects through GPU completion.
    scheduler.EndRendering();
    runtime.AccessImage(image, false);
    auto view = std::make_shared<Metal::Object>(Metal::Object::Retain(target.view.Get()));
    const std::string rows_path = fmt::format("{}/{}.gpu-rows", directory, name);
    scheduler.Record([src=view->Get(), dst=buffer->Ref(), rows_path, w=target.width, h=target.height,
                      level=target.level, slice=target.slice, z=target.z, depth, row, size](Metal::Encoder& e) {
        e.CopyTextureToBuffer(src, level, slice, {0,0,z}, {w,h,1}, dst, row, size,
                              depth ? Metal::BlitAspect::Depth : Metal::BlitAspect::All);
        if (std::getenv("SOTC_VERIFY_READBACK")) {
            e.EndEncoding();
            Metal::SotcReduceTexture(e.CommandBuffer(),src,w,h,level,slice,rows_path.c_str());
        }
    });
    auto path = fmt::format("{}/{}-{:x}-{}x{}-{}-{}.raw", directory, name, target.address,
                            target.width, target.height, vk::to_string(target.format), row);
    scheduler.DeferPriorityOperation([view, buffer, path, size] {
        if (auto* file = std::fopen(path.c_str(), "wb")) {
            const size_t count = std::fwrite(buffer->mapped_data.data(), 1, size, file);
            std::fclose(file);
            std::printf("Scene capture: %s (%zu bytes)\n", path.c_str(), count);
        }
    });
}

// Only called on an armed frame. Keep a small GPU-ordered history at one attachment texel.
static void SampleSotcOwnerDepth(Metal::Device& device, Scheduler& scheduler, Runtime& runtime,
                                 VideoCore::TextureCache& cache, const SotcTarget& target,
                                 const char* dir, u32 draw, u32 sequence) {
    auto* image = cache.TryGetImage(target.id, target.uid);
    if (!image || image->backing->desc.samples != 1 ||
        target.format != vk::Format::eD32SfloatS8Uint) return;
    static const auto texel = [] {
        u32 x = 960, y = 620;
        if (const char* value = std::getenv("SOTC_SHRINE_DEPTH_TEXEL")) {
            if (std::sscanf(value, "%u,%u", &x, &y) != 2) return std::pair{960u, 620u};
        }
        return std::pair{x, y};
    }();
    if (texel.first >= target.width || texel.second >= target.height) return;
    constexpr u32 row = 256;
    auto buffer = std::make_shared<VideoCore::Buffer>(device, VideoCore::MemoryType::HostCached,
                                                     0, row, "SotC depth owner sample");
    auto view = std::make_shared<Metal::Object>(Metal::Object::Retain(target.view.Get()));
    scheduler.EndRendering();
    runtime.AccessImage(image, false);
    scheduler.Record([view, buffer, level = target.level,
                      slice = target.slice, z = target.z](Metal::Encoder& e) {
        e.CopyTextureToBuffer(view->Get(), level, slice, {texel.first, texel.second, z}, {1, 1, 1},
                              buffer->Ref(), row, row, Metal::BlitAspect::Depth);
    });
    const std::string path = fmt::format("{}/depth-owner-samples.tsv", dir);
    scheduler.DeferPriorityOperation([view, buffer, path, draw, sequence, address = target.address] {
        u32 depth_bits{};
        std::memcpy(&depth_bits, buffer->mapped_data.data(), sizeof(depth_bits));
        if (auto* out = std::fopen(path.c_str(), "a")) {
            std::fprintf(out, "%u\t%u\t%llx\t%08x\n", draw, sequence,
                         static_cast<unsigned long long>(address), depth_bits);
            std::fclose(out);
        }
    });
}

// Capture a patch or full view of the actual Metal input used by the draw.
static void DumpSotcPostPatch(Metal::Device& device, Scheduler& scheduler, void* texture,
                             const char* directory, std::string_view name,
                             u32 scene_x = 445, u32 scene_y = 593,
                             Metal::BlitAspect aspect = Metal::BlitAspect::All,
                             bool full_view = false, u32 half_width = 20, u32 half_height = 20) {
    const auto format = Metal::TexturePixelFormat(texture);
    const u32 bytes = aspect == Metal::BlitAspect::Depth ? sizeof(float) :
                                                         Metal::BytesPerBlock(format);
    if (Metal::TextureSampleCount(texture) != 1 || Metal::BlockWidth(format) != 1 ||
        Metal::BlockHeight(format) != 1 || !bytes || bytes > 16) return;
    const auto [width, height] = Metal::TextureExtent2D(texture);
    if (!width || !height) return;
    const u32 x = scene_x * width / 1920;
    const u32 y = scene_y * height / 1080;
    const u32 left = !full_view && x > half_width ? x - half_width : 0;
    const u32 top = !full_view && y > half_height ? y - half_height : 0;
    const u32 w = full_view ? width : std::min(2 * half_width + 1, width - left);
    const u32 h = full_view ? height : std::min(2 * half_height + 1, height - top);
    const u32 row = (w * bytes + 255) & ~255u;
    if (u64{row} * h > 16_MB) return;
    const u32 size = row * h;
    auto buffer = std::make_shared<VideoCore::Buffer>(device, VideoCore::MemoryType::HostCached,
                                                       0, size, "SotC post input patch");
    auto view = std::make_shared<Metal::Object>(Metal::Object::Retain(texture));
    scheduler.EndRendering();
    scheduler.Record([src=view->Get(), dst=buffer->Ref(), left, top, w, h, row, size, aspect](Metal::Encoder& e) {
        e.CopyTextureToBuffer(src, 0, 0, {left, top, 0}, {w, h, 1}, dst, row, size,
                              aspect);
    });
    auto path = fmt::format("{}/{}-{}-{}x{}-{}x{}-{}x{}-{}.raw", directory, name,
                            format, width, height, left, top, w, h, row);
    scheduler.DeferPriorityOperation([view, buffer, path, size] {
        if (auto* file = std::fopen(path.c_str(), "wb")) {
            std::fwrite(buffer->mapped_data.data(), 1, size, file);
            std::fclose(file);
        }
    });
}

// The register or CPU-owned indirect record is a selection hint only. The indirect
// buffer used by the GPU is copied independently and the real draw is left intact.
static bool SotcSceneExtent(u32 width, u32 height) {
    return (width == 1280 && height == 720) || (width == 1920 && height == 1080);
}

bool Rasterizer::ProbeSotcDepth(const GraphicsPipeline* pipeline, const RenderState& state,
                                const Metal::Draw::DrawState& dynamic, bool indexed,
                                VAddr arg_address, Metal::BufferRef gpu_args, bool after) {
    if (sotc_srt_test_owner && !sotc_srt_corrected_draw &&
        (!sotc_model_probe || sotc_model_substitute)) return false;
    if (sotc_srt_corrected_draw && !after) {
        std::printf("SotC shader-table sync: corrected draw targets=%ux%u color=%d depth=%d\n",
                    state.width, state.height, state.colors[0].texture != nullptr, state.has_depth);
    }
    if (!sotc_depth_probe_armed || !indexed || !state.has_depth || state.colors[0].texture ||
        (!sotc_srt_corrected_draw && !SotcSceneExtent(state.width, state.height)) ||
        !db_desc.first) return false;
    const auto& regs = Regs();
    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto* fs = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    static const u64 wanted = std::strtoull(std::getenv("SOTC_PROBE_VS"), nullptr, 0);
    if (!regs.depth_control.depth_write_enable || vs.pgm_hash != wanted) return false;
    const char* dir = std::getenv("SOTC_SCENE_CAPTURE_DIR");
    if (sotc_model_probe && !after) {
        NoteSotcMemory(device, "depth", buffer_cache, texture_cache, runtime);
        DumpSotcProducers(dir, "model-depth");
    }
    const auto& image = texture_cache.GetImage(db_desc.first);
    const auto& a = state.depth;
    SotcTarget target{Metal::Object::Retain(a.texture), db_desc.first, image.image_uid,
                      image.info.guest_address, state.width, state.height,
                      a.level, a.slice, a.depth_plane, image.info.pixel_format};
    if (after) {
        if (sotc_srt_corrected_draw || sotc_model_probe) {
            sotc_depth_index_address = regs.index_base_address.Address<VAddr>();
        }
        DumpSotcTarget(device, scheduler, runtime, texture_cache, target, dir, "one-after");
        sotc_depth_probe_armed = false;
        return true;
    }
    VkDrawIndexedIndirectCommand args{};
    if (arg_address) {
        if (buffer_cache.IsRegionGpuModified(arg_address, sizeof(args)) ||
            !runtime_memory_read_backing(arg_address, &args, sizeof(args))) return false;
    } else {
        const auto [vertex, instance] = GetDrawOffsets(regs, vs, pipeline->GetFetchShader());
        args = {regs.num_indices, regs.num_instances.NumInstances(), 0, s32(vertex), instance};
    }
    const char* selected_count = std::getenv("SOTC_PROBE_COUNT");
    if (!selected_count || args.indexCount != std::strtoul(selected_count, nullptr, 10) ||
        args.indexCount > 500000 || args.instanceCount != 1) return false;
    if (std::getenv("SOTC_PROBE_POST_INPUTS")) return true;
    std::string meta = fmt::format(
        "draw={} vs={:#x} fs={:#x} index_count={} instances={} firstIndex={} baseVertex={} firstInstance={} "
        "indirect_guest={:#x} depth={:#x} mip={} slice={} plane={} clear={} stencilClear={} "
        "depthTest={} depthWrite={} depthFunc={} stencil={} frontRef={} backRef={} cull={} cullAll={} "
        "discard={} winding={} viewport={},{},{},{},{},{} scissor={},{},{},{} "
        "indexWidth={} indexGuestBase={:#x} indexOffset={}\n",
        sotc_probe_ordinal,vs.pgm_hash,fs ? fs->pgm_hash : 0,args.indexCount,args.instanceCount,
        args.firstIndex,args.vertexOffset,args.firstInstance,arg_address,target.address,target.level,target.slice,
        target.z,a.clear,a.clear_stencil,unsigned(regs.depth_control.depth_enable),
        unsigned(regs.depth_control.depth_write_enable),unsigned(regs.depth_control.depth_func),
        unsigned(regs.depth_control.stencil_enable),dynamic.stencil_ref_front,dynamic.stencil_ref_back,
        unsigned(dynamic.cull),dynamic.cull_all,dynamic.rasterizer_discard,unsigned(dynamic.front_face),
        dynamic.viewport_x,dynamic.viewport_y,dynamic.viewport_width,dynamic.viewport_height,
        dynamic.min_depth,dynamic.max_depth,dynamic.scissor_x,dynamic.scissor_y,dynamic.scissor_width,
        dynamic.scissor_height,Metal::Draw::IndexSize(index_bind.type),regs.index_base_address.Address<VAddr>(),
        index_bind.buffer.offset);
    // Each sample is copied on the real GPU queue, before this one draw. Respect
    // the actual Metal allocation and keep all diagnostic staging objects alive.
    auto sample = [&](std::string name, Metal::BufferRef src, u32 bytes) {
        if (!src.buffer || !bytes) return;
        const auto length = Metal::SotcBufferLength(src.buffer);
        if (src.offset >= length) return;
        bytes = u32(std::min<u64>(length - src.offset, bytes));
        auto dst = std::make_shared<VideoCore::Buffer>(device,VideoCore::MemoryType::HostCached,0,bytes,"SotC draw sample");
        scheduler.Record([src,to=dst->Ref(),bytes](Metal::Encoder& e){e.CopyBuffer(src,to,bytes);});
        auto path=fmt::format("{}/one-{}.bin",dir,name);
        scheduler.DeferPriorityOperation([dst,path,bytes]{
            if(auto* f=std::fopen(path.c_str(),"wb")){std::fwrite(dst->mapped_data.data(),1,bytes,f);std::fclose(f);}
        });
    };
    DumpSotcTarget(device,scheduler,runtime,texture_cache,target,dir,"one-before");
    sample("gpu-args",gpu_args,sizeof(args));
    auto indices = index_bind.buffer;
    const u64 width = Metal::Draw::IndexSize(index_bind.type);
    indices.offset += width*args.firstIndex;
    sample("indices",indices,u32(width*args.indexCount));
    for (u32 i=0;i<vertex_binds.streams.size();++i) {
        const auto& stream=vertex_binds.streams[i];
        if (!stream.buffer.buffer) continue;
        meta+=fmt::format("vertex {} offset={} stride={}\n",i,stream.buffer.offset,stream.stride);
        sample(fmt::format("vertex{}",i),stream.buffer,512);
    }
    const auto fallback = NullBufferBinding();
    for (u32 i=0;i<bound.size();++i) {
        const auto& b=bound[i];
        if (!b.buffer.buffer) continue;
        const bool is_fallback = b.buffer.buffer == fallback.buffer.buffer &&
                                 b.buffer.offset == fallback.buffer.offset;
        meta += fmt::format("binding {} offset={} size={} fallback={}\n",
                            i, b.buffer.offset, b.size, is_fallback);
        if (i < vs.buffers.size()) {
            const auto& desc = vs.buffers[i];
            meta += fmt::format("vertex descriptor {} type={} special={}\n",
                                i, unsigned(desc.buffer_type), desc.IsSpecial());
            if (!desc.IsSpecial()) {
                const auto sharp = desc.GetSharp(vs);
                const auto address = VAddr(sharp.base_address);
                meta += fmt::format("guest sharp {} address={:#x} size={} stride={} mapped={}\n",
                                    i, address, sharp.GetSize(), sharp.GetStride(),
                                    address != 0 && memory->IsValidGpuMapping(address, 0));
                const auto flat = vs.FlatUserData();
                const auto& fetch = desc.sharp_fetch;
                for (u32 word = 0; word < fetch.offsets.size(); ++word) {
                    const u32 offset = fetch.offsets[word];
                    const bool from_flat = fetch.load_mask & (1u << word);
                    if (from_flat && offset >= flat.size()) {
                        meta += fmt::format("sharp {} word {} unresolved flat[{}]\n", i, word, offset);
                    } else {
                        const u32 value = from_flat ? flat[offset] : fetch.immediates[word];
                        meta += fmt::format("sharp {} word {} {}[{}]={:#010x}\n",
                                            i, word, from_flat ? "flat" : "immediate",
                                            from_flat ? offset : word, value);
                    }
                }
            }
        }
        const u32 bytes = i == 0 ? 256 * 1024 : 256;
        sample(fmt::format("binding{}",i),b.buffer,u32(std::min<u64>(b.size,bytes)));
    }
    // The selected shader's walker resolves this descriptor through SGPR pair 0
    // and DWORD 4 of the root table. Sample both tables in the guest backing.
    if (wanted == 0x1fecb550 && vs.UserData().size() >= 2) {
        const auto ud = vs.UserData();
        const VAddr root = (VAddr(ud[0]) | (VAddr(ud[1]) << 32)) & 0xffffffffffffULL;
        u64 leaf_word{};
        const bool leaf_word_read = root >= Shader::Info::MinTableAddress &&
            runtime_memory_read_backing(root + 16, &leaf_word, sizeof(leaf_word));
        const VAddr leaf = leaf_word & 0xffffffffffffULL;
        std::array<u32, 4> raw{};
        const bool leaf_read = leaf_word_read && leaf >= Shader::Info::MinTableAddress &&
            runtime_memory_read_backing(leaf + 16, raw.data(), sizeof(raw));
        meta += fmt::format(
            "model table root={:#x} pointerAddress={:#x} rawPointer={:#x} leaf={:#x} "
            "pointerRead={} descriptorRead={} descriptor={:08x},{:08x},{:08x},{:08x}\n",
            root, root + 16, leaf_word, leaf, leaf_word_read, leaf_read,
            raw[0], raw[1], raw[2], raw[3]);
        u64 constants_word{};
        const bool constants_pointer_read = root >= Shader::Info::MinTableAddress &&
            runtime_memory_read_backing(root + 8, &constants_word, sizeof(constants_word));
        const VAddr constants = constants_word & 0xffffffffffffULL;
        if (constants_pointer_read && constants >= Shader::Info::MinTableAddress) {
            // The projection reads DWORDs 32–47 and 80–81 from this table.
            constexpr u32 bytes = (82 - 32) * sizeof(u32);
            const VAddr address = constants + 32 * sizeof(u32);
            std::array<u8, bytes> cpu{};
            const bool cpu_read = runtime_memory_read_backing(address, cpu.data(), cpu.size());
            bool pending = false;
            const auto* arena = buffer_cache.InspectGpuBacking(address, bytes, pending);
            meta += fmt::format("projection source={:#x} cpuRead={} gpuArena={} pendingGpuWrite={}\n",
                                address, cpu_read, arena != nullptr, pending);
            if (cpu_read) {
                if (auto* f = std::fopen(fmt::format("{}/one-projection-cpu.bin", dir).c_str(), "wb")) {
                    std::fwrite(cpu.data(), 1, cpu.size(), f);
                    std::fclose(f);
                }
            }
            if (arena && pending) {
                auto dst = std::make_shared<VideoCore::Buffer>(
                    device, VideoCore::MemoryType::HostCached, 0, bytes, "SotC projection witness");
                const VideoCore::BufferCopy copy{arena->Offset(address), 0, bytes};
                runtime.CopyBuffer(*arena, *dst, std::span{&copy, 1});
                const auto path = fmt::format("{}/one-projection-gpu.bin", dir);
                scheduler.DeferPriorityOperation([dst, path] {
                    if (auto* f = std::fopen(path.c_str(), "wb")) {
                        std::fwrite(dst->mapped_data.data(), 1, bytes, f);
                        std::fclose(f);
                    }
                });
            }
        }
        if (leaf_read) {
            const VAddr descriptor_address = leaf + 16;
            bool pending_write = false;
            const auto* arena = buffer_cache.InspectGpuBacking(descriptor_address, sizeof(raw),
                                                               pending_write);
            meta += fmt::format("model descriptor gpuArena={} pendingGpuWrite={} gpuPageDirty={}\n",
                                arena != nullptr, pending_write,
                                buffer_cache.IsRegionGpuModified(descriptor_address, sizeof(raw)));
            // A resident arena may contain unrelated stale bytes when no GPU write is pending.
            // Only sample exact outstanding writes marked by the buffer cache.
            if (arena && pending_write) {
                auto dst = std::make_shared<VideoCore::Buffer>(
                    device, VideoCore::MemoryType::HostCached, 0, sizeof(raw), "SotC descriptor");
                const VideoCore::BufferCopy copy{arena->Offset(descriptor_address), 0, sizeof(raw)};
                runtime.CopyBuffer(*arena, *dst, std::span{&copy, 1});
                const auto path = fmt::format("{}/one-model-descriptor-gpu.bin", dir);
                scheduler.DeferPriorityOperation([dst, path] {
                    if (auto* f = std::fopen(path.c_str(), "wb")) {
                        std::fwrite(dst->mapped_data.data(), 1, 16, f);
                        std::fclose(f);
                    }
                });
            }
        }
    }
    if (auto* f=std::fopen(fmt::format("{}/one-draw.txt",dir).c_str(),"w")) {
        std::fwrite(meta.data(),1,meta.size(),f);std::fclose(f);
    }
    const auto& srt = vs.srt_info;
    if (srt.walker_func && srt.walker_func_size <= 32_KB) {
        if (auto* f = std::fopen(fmt::format("{}/one-srt-walker.bin", dir).c_str(), "wb")) {
            std::fwrite(srt.walker_func, 1, srt.walker_func_size, f);
            std::fclose(f);
        }
    }
    if (auto* f=std::fopen(fmt::format("{}/one-push.bin",dir).c_str(),"wb")) {
        std::fwrite(&push_data,1,sizeof(push_data),f);std::fclose(f);
    }
    return true;
}

static std::pair<u32, u32> TerrainMaterialTexel() {
    static const auto texel = [] {
        u32 x{}, y{};
        if (const char* text = std::getenv("SOTC_TERRAIN_MATERIAL_OWNER")) {
            if (std::sscanf(text, "%u,%u", &x, &y) == 2 && x < 1920 && y < 1080) {
                return std::pair{x, y};
            }
        }
        return std::pair{1920u, 1080u};
    }();
    return texel;
}

static const SotcTarget* sotc_material_tail_target;
static u64 sotc_material_tail_bytes;

static void TraceSotcMaterialWrite(const char* kind, VAddr address, u64 bytes, u64 shader,
                                  u64 tick, const AmdGpu::Regs* regs = nullptr) {
    if (!sotc_material_tail_target || !bytes ||
        address >= sotc_material_tail_target->address + sotc_material_tail_bytes ||
        sotc_material_tail_target->address >= address + bytes) {
        return;
    }
    std::printf("Scene capture: material overlap %s shader=%08x tick=%llu address=%#llx size=%llu",
                kind, u32(shader), static_cast<unsigned long long>(tick),
                static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes));
    if (regs) {
        const auto& shader_depth = regs->depth_shader_control;
        const auto& depth = regs->depth_control;
        std::printf(" order=%u before_shader=%u exec_hier_fail=%u exec_noop=%u kill=%u"
                    " depth_export=%u stencil_export=%u/%u mask_export=%u depth=%u/%u/%u stencil=%u",
                    u32(shader_depth.z_order), shader_depth.depth_before_shader,
                    shader_depth.exec_on_hier_fail, shader_depth.exec_on_noop,
                    shader_depth.kill_enable, shader_depth.z_export_enable,
                    shader_depth.stencil_test_val_export_enable, shader_depth.stencil_op_val_export_enable,
                    shader_depth.mask_export_enable, depth.depth_enable, depth.depth_write_enable,
                    u32(depth.depth_func), depth.stencil_enable);
    }
    std::printf("\n");
}

static void CaptureSotcLightingBoundary(Metal::Device& device, Scheduler& scheduler,
                                        const GraphicsPipeline& pipeline) {
    if (!sotc_material_tail_target || !sotc_material_tail_target->view) {
        return;
    }
    const auto* fs = pipeline.GetStages()[u32(Shader::SwStage::Fragment)];
    if (!fs || fs->pgm_hash != SotcLightingPs) {
        return;
    }
    const auto [x, y] = TerrainMaterialTexel();
    DumpSotcPostPatch(device, scheduler, sotc_material_tail_target->view.Get(),
                      std::getenv("SOTC_SCENE_CAPTURE_DIR"), "terrain-light-unbound",
                      x, y, Metal::BlitAspect::All, false, 320, 96);
}

void Rasterizer::CaptureSotcDraw(const GraphicsPipeline* pipeline, const RenderState& state,
                                 const char* dir) {
    enum Phase { Idle, Geometry, Lighting, AfterPost, AfterHud };
    static Phase phase = Idle;
    const bool terrain_frame_only = CaptureOnlyTerrainFrame();
    static std::array<SotcTarget, 4> gbuffer;
    static fmt::memory_buffer material_owner_journal;
    static fmt::memory_buffer material_tail_journal;
    static u32 pending_material_checkpoint;
    static u32 material_tail_draws;
    static u32 material_tail_samples;
    static const bool trace_material_tail =
        EmulatorSettingsImpl::Flag("SOTC_TERRAIN_MATERIAL_TAIL", false);
    static SotcTarget depth, prepass, lighting, scene, post;
    static u32 draws = 0, gdraws = 0, material_samples = 0;
    static const char* pixel_trace = std::getenv("SOTC_SHRINE_DEPTH_OWNER");
    static u32 writer_sequence = 0;
    static u32 pixel_samples = 0;
    static u32 material_trace = 0;
    static const u32 sample_every = pixel_trace ?
        std::clamp(u32(std::strtoul(pixel_trace, nullptr, 10)), 1u, 32u) : 8;
    const auto& regs = Regs();
    const auto* fs = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    const u64 ps = fs ? fs->pgm_hash : 0;
    static const bool post_observe = std::getenv("SOTC_OBSERVE_POST") != nullptr;
    if (post_observe && state.width == 1920 && state.height == 1080) {
        for (u32 slot = 0; slot < state.num_colors; ++slot) {
            if (!cb_descs[slot].first || !state.colors[slot].texture) continue;
            const auto& target = state.colors[slot];
            if (target.level || target.slice || target.depth_plane) continue;
            const auto addr = texture_cache.GetImage(cb_descs[slot].first).info.guest_address;
            NoteSotcPostWriter(addr, ps, scheduler.CurrentTick(), "render target");
        }
    }
    if (post_observe && phase == Idle && ps == 0x291dbcd0 && state.width == 1920 &&
        state.height == 1080 && std::remove(fmt::format("{}/arm-scene", dir).c_str()) == 0) {
        phase = Geometry;
        draws = 0;
    }
    if (regs.color_buffers[0] &&
        FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address())) {
        if (phase >= Lighting || (sotc_model_probe && phase == Geometry && sotc_model_material_sampled)) {
            NoteSotcMemory(device, "scanout", buffer_cache, texture_cache, runtime);
            if (!terrain_frame_only && phase == Lighting) {
                DumpSotcTarget(device, scheduler, runtime, texture_cache, lighting, dir, "lighting-at-scanout");
                DumpSotcTarget(device, scheduler, runtime, texture_cache, scene, dir, "scene-at-scanout");
            }
            if (phase == AfterPost) DumpSotcTarget(device, scheduler, runtime, texture_cache, post, dir, "post-at-scanout");
            if (sotc_srt_test_armed) {
                std::printf("SotC shader-table sync: %u waits, %llu total us in captured frame\n",
                            sotc_srt_wait_count, static_cast<unsigned long long>(sotc_srt_wait_us));
                if (sotc_share_tables) {
                    std::printf("SotC shader-table sync: %u shared color words, %u color GPU waits\n",
                                sotc_shared_color_reads, sotc_color_gpu_waits);
                    if (sotc_expand_tables) {
                        std::printf("SotC shader-table sync: %u expanded reads, %u pipelines selected\n",
                                    sotc_expanded_srt_words, sotc_expanded_draws);
                    }
                }
                sotc_srt_test_armed = false;
            }
            sotc_capture_display.store(regs.color_buffers[0].Address());
            std::printf("Scene capture: display %#llx, %u draws including %u G-buffer draws\n",
                        (unsigned long long)regs.color_buffers[0].Address(), draws, gdraws);
        }
        phase = Idle;
        sotc_depth_probe_armed = false;
        material_owner_journal.clear();
        material_tail_journal.clear();
        sotc_material_tail_target = nullptr;
        pending_material_checkpoint = 0;
        material_tail_draws = material_tail_samples = 0;
        gbuffer = {};
        depth = {}; prepass = {}; lighting = {}; scene = {}; post = {};
        if (!post_observe && std::remove(fmt::format("{}/arm-scene", dir).c_str()) == 0) {
            phase = Geometry;
            NoteSotcMemory(device, "armed", buffer_cache, texture_cache, runtime);
            sotc_depth_probe_armed = !terrain_frame_only && std::getenv("SOTC_PROBE_VS");
            if (!terrain_frame_only && sotc_srt_test_owner == this) {
                sotc_srt_wait_count = 0;
                sotc_srt_words_served = 0;
                sotc_srt_wait_us = 0;
                sotc_srt_test_armed = true;
                sotc_material_attempted = false;
                sotc_model_material_sampled = false;
                sotc_model_snapshot_invalid = false;
                sotc_lighting_attempted = false;
                sotc_depth_index_address = 0;
                sotc_material_snapshots = {};
                sotc_shared_pages = {};
                sotc_texture_table_valid = false;
                sotc_texture_table_attempted = false;
                sotc_shared_color_reads = sotc_color_gpu_waits = 0;
                sotc_expanded_srt_words = sotc_expanded_draws = 0;
            }
            draws = gdraws = material_samples = 0;
            writer_sequence = pixel_samples = material_trace = 0;
        }
        return;
    }
    if (phase == Idle) return;
    ++draws;
    static const bool post_probe = std::getenv("SOTC_PROBE_POST_INPUTS") != nullptr;
    if (post_probe && phase < AfterHud && ps == 0x291dbcd0 &&
        (post_observe || sotc_model_material_sampled) &&
        state.width == 1920 && state.height == 1080 && state.colors[0].texture &&
        state.colors[0].level == 0 && state.colors[0].slice == 0 && state.colors[0].depth_plane == 0 &&
        cb_descs[0].first && fs->images.size() == 7 && image_infos.size() == 7) {
        const auto addr = texture_cache.GetImage(cb_descs[0].first).info.guest_address;
        const auto output_format = Metal::TexturePixelFormat(state.colors[0].texture);
        if (output_format == Metal::VkToMtl::PixelFormat(vk::Format::eR16G16B16A16Sfloat)) {
            NoteSotcMemory(device, "tonemap", buffer_cache, texture_cache, runtime);
            std::printf("Scene capture: post draw=%u ps=%#llx output=%#llx inputs=%zu\n",
                        draws, static_cast<unsigned long long>(ps),
                        static_cast<unsigned long long>(addr), fs->images.size());
            for (u32 slot = 0; slot < fs->images.size(); ++slot) {
                const auto sharp = fs->images[slot].GetSharp(*fs);
                void* texture = image_infos[slot].texture;
                if (!texture || !sharp.Address() || sharp.Address() == addr ||
                    sharp.GetType() != AmdGpu::ImageType::Color2D || sharp.base_level != 0) continue;
                std::printf("Scene capture: post input=%u address=%#llx format=%u\n", slot,
                            static_cast<unsigned long long>(sharp.Address()), Metal::TexturePixelFormat(texture));
                if (slot == 2) DumpSotcPostWriters(sharp.Address());
                DumpSotcPostPatch(device, scheduler, texture, dir, fmt::format("post-input{}", slot));
            }
            sotc_capture_tonemap_output = true;
            phase = AfterHud;
        }
    }
    if (post_probe) {
        sotc_probe_ordinal = draws;
        return;
    }
    sotc_probe_ordinal = draws;
    auto retain = [&](SotcTarget& t, const RenderAttachment& a, VideoCore::ImageId id) {
        if (!id || !a.texture) return;
        const auto& image = texture_cache.GetImage(id);
        t = {Metal::Object::Retain(a.texture), id, image.image_uid, image.info.guest_address,
             state.width, state.height, a.level, a.slice, a.depth_plane, image.info.pixel_format};
    };
    static const bool compact_capture = std::getenv("SOTC_SHRINE_COMPACT_CAPTURE") != nullptr;
    if (pixel_trace && !compact_capture && phase == Geometry && state.width == 1920 && state.height == 1080 &&
        state.has_depth && db_desc.first &&
        texture_cache.GetImage(db_desc.first).info.pixel_format == vk::Format::eD32SfloatS8Uint) {
        const bool writer = regs.depth_control.depth_write_enable && !state.colors[0].texture;
        const bool material = state.num_colors >= 4 && cb_descs[0].first &&
            texture_cache.GetImage(cb_descs[0].first).info.pixel_format == vk::Format::eR32Uint;
        if ((writer && writer_sequence < 8192) || (material && material_trace++ < 8192)) {
            const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
            const auto path = fmt::format("{}/depth-owner-draws.tsv", dir);
            if (auto* out = std::fopen(path.c_str(), "a")) {
                std::fprintf(out, "%s\t%u\t%u\t%llx\t%llx\t%u\t%llx\t%llx\t%d\t%u\n",
                             writer ? "depth" : "material", draws, writer_sequence,
                             static_cast<unsigned long long>(vs.pgm_hash),
                             static_cast<unsigned long long>(ps), regs.num_indices,
                             static_cast<unsigned long long>(regs.index_base_address.Address<VAddr>()),
                             static_cast<unsigned long long>(texture_cache.GetImage(db_desc.first)
                                                                 .info.guest_address),
                             state.depth.clear, unsigned(regs.depth_control.depth_func));
                std::fclose(out);
            }
            if (pixel_samples < 512 && ((writer && ((writer_sequence >= 2600 && writer_sequence <= 2800) || writer_sequence % 20 == 0) && writer_sequence % sample_every == 0) ||
                                        (material && !gdraws))) {
                SotcTarget target;
                retain(target, state.depth, db_desc.first);
                SampleSotcOwnerDepth(device, scheduler, runtime, texture_cache, target, dir,
                                     draws, writer_sequence);
                ++pixel_samples;
            }
            writer_sequence += writer;
        }
    }
    if (phase == Geometry && state.has_depth && SotcSceneExtent(state.width, state.height) &&
        regs.depth_control.depth_write_enable && !state.colors[0].texture)
        retain(prepass, state.depth, db_desc.first);
    const auto scene_texel = [](const char* setting) {
        u32 x{}, y{};
        if (const char* value = std::getenv(setting)) {
            if (std::sscanf(value, "%u,%u", &x, &y) == 2 && x < 1920 && y < 1080)
                return std::pair{x, y};
        }
        return std::pair{1920u, 1080u};
    };
    static const auto gap_texel = scene_texel("SOTC_SHRINE_GROUND_TEXEL");
    const auto material_owner_texel = TerrainMaterialTexel();
    static const u64 material_writer = [] {
        const char* value = std::getenv("SOTC_TERRAIN_MATERIAL_WRITER");
        return value ? std::strtoull(value, nullptr, 0) : 0;
    }();
    const auto material_patch = [&](void* texture, std::string_view label, u32 ordinal) {
        DumpSotcPostPatch(device, scheduler, texture, dir,
                          fmt::format("terrain-{}-{}", label, ordinal),
                          material_owner_texel.first, material_owner_texel.second,
                          Metal::BlitAspect::All, false, 320, 96);
    };
    if (pending_material_checkpoint) {
        if (gbuffer[0].view) {
            material_patch(gbuffer[0].view.Get(), "writer-next", pending_material_checkpoint);
        }
        pending_material_checkpoint = 0;
    }
    const bool gap_capture = gap_texel.first < 1920 && state.width == 1920 && state.height == 1080;
    const auto ground_patch = [&](const SotcTarget& target, std::string_view name) {
        if (!gap_capture || !target.view || target.level || target.slice || target.z) return;
        const bool depth = target.format == vk::Format::eD32SfloatS8Uint;
        if (!depth && target.format != vk::Format::eR16G16B16A16Sfloat &&
            target.format != vk::Format::eR32Uint) return;
        DumpSotcPostPatch(device, scheduler, target.view.Get(), dir, fmt::format("gap-{}", name),
                          gap_texel.first, gap_texel.second,
                          depth ? Metal::BlitAspect::Depth : Metal::BlitAspect::All);
    };
    const bool material_draw = phase == Geometry && state.num_colors >= 4 && cb_descs[0].first &&
        texture_cache.GetImage(cb_descs[0].first).info.pixel_format == vk::Format::eR32Uint;
    if (sotc_material_tail_target && phase == Geometry && !material_draw &&
        material_tail_journal.size() < 512 * 1024) {
        const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
        fmt::format_to(std::back_inserter(material_tail_journal), "{}\t{}\t{:08x}\t{:08x}\t{}",
                       draws, scheduler.CurrentTick(), u32(vs.pgm_hash), u32(ps), state.num_colors);
        for (u32 slot = 0; slot < state.num_colors; ++slot) {
            if (cb_descs[slot].first && state.colors[slot].texture) {
                const auto& image = texture_cache.GetImage(cb_descs[slot].first);
                fmt::format_to(std::back_inserter(material_tail_journal), "\t{}:{:x}:{}", slot,
                               image.info.guest_address, image.image_uid);
            }
        }
        material_tail_journal.push_back('\n');
        if ((++material_tail_draws == 1 || material_tail_draws % 128 == 0) &&
            material_tail_samples < 64 && sotc_material_tail_target->view) {
            material_patch(sotc_material_tail_target->view.Get(), "tail-before", draws);
            ++material_tail_samples;
        }
    }
    if (material_draw) {
        if (!gdraws && prepass.view) {
            if (terrain_frame_only) {
                if (state.has_depth && db_desc.first == prepass.id && state.width == prepass.width &&
                    state.height == prepass.height) {
                    DumpSotcTarget(device, scheduler, runtime, texture_cache, prepass, dir,
                                   "terrain-depth-prepass");
                }
            } else {
                DumpSotcTarget(device, scheduler, runtime, texture_cache, prepass, dir, "depth-prepass");
                ground_patch(prepass, "depth-prepass");
            }
        }
        ++gdraws;
        if (terrain_frame_only && material_owner_texel.first < 1920 &&
            state.width == 1920 && state.height == 1080 && gdraws <= 8192) {
            const auto& target = state.colors[0];
            if (target.texture && !target.level && !target.slice && !target.depth_plane) {
                // The patch precedes this draw. The journal identifies writers between samples.
                const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
                const auto& image = texture_cache.GetImage(cb_descs[0].first);
                fmt::format_to(std::back_inserter(material_owner_journal),
                               "{}\t{}\t{:08x}\t{:08x}\t{}\t{}\t{:x}\t{}\n",
                               gdraws, draws, u32(vs.pgm_hash), u32(ps), regs.num_indices,
                               scheduler.CurrentTick(), image.info.guest_address, image.image_uid);
                if (gdraws == 1 || gdraws % 32 == 0) {
                    material_patch(target.texture, "owner-before", gdraws);
                }
                if (material_writer && ps == material_writer) {
                    material_patch(target.texture, "writer-before", gdraws);
                    pending_material_checkpoint = gdraws;
                }
            }
        }
        static const bool trace_normal_owner = std::getenv("SOTC_SHRINE_NORMAL_OWNER") != nullptr;
        if (trace_normal_owner && state.width == 1920 && state.height == 1080 &&
            state.colors[1].texture && cb_descs[1].first && gdraws <= 8192) {
            const auto& target = state.colors[1];
            const auto& image = texture_cache.GetImage(cb_descs[1].first);
            if (image.info.pixel_format == vk::Format::eR32Uint &&
                !target.level && !target.slice && !target.depth_plane) {
                const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
                const auto path = fmt::format("{}/normal-owner-draws.tsv", dir);
                if (auto* file = std::fopen(path.c_str(), "a")) {
                    std::fprintf(file, "%u\t%u\t%llx\t%llx\t%u\t%llx\n",
                                 gdraws, draws, static_cast<unsigned long long>(vs.pgm_hash),
                                 static_cast<unsigned long long>(ps), regs.num_indices,
                                 static_cast<unsigned long long>(image.info.guest_address));
                    std::fclose(file);
                }
                static const auto precise_range = [] {
                    u32 begin{}, end{};
                    if (const char* range = std::getenv("SOTC_SHRINE_NORMAL_RANGE")) {
                        if (std::sscanf(range, "%u:%u", &begin, &end) != 2 || end < begin ||
                            end - begin > 128) return std::pair{0u, 0u};
                    }
                    return std::pair{begin, end};
                }();
                const auto [begin, end] = precise_range;
                if (gdraws == 1 || gdraws % 32 == 0 || (gdraws >= begin && gdraws <= end)) {
                    DumpSotcPostPatch(device, scheduler, target.texture, dir,
                                      fmt::format("normal-owner-{}", gdraws));
                }
            }
        }
        if (material_samples < 16 && (gdraws <= 4 || regs.num_indices == 12195)) {
            ++material_samples;
            const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
            std::string trace = fmt::format(
                "draw={} material={} vs={:#x} ps={:#x} count={} instances={} index_base={:#x} "
                "viewport={}x{} depth_test={} depth_write={} compare={} mrt_mask={:#x}\n",
                draws, gdraws, vs.pgm_hash, ps, regs.num_indices, regs.num_instances.NumInstances(),
                regs.index_base_address.Address<VAddr>(), state.width, state.height,
                unsigned(regs.depth_control.depth_enable),
                unsigned(regs.depth_control.depth_write_enable),
                unsigned(regs.depth_control.depth_func), pipeline->GetGraphicsKey().mrt_mask);
            for (const auto* stage : {&vs, fs}) {
                if (!stage) continue;
                const auto ud = stage->UserData();
                if (ud.size() >= 2) {
                    const VAddr root = (u64(ud[0]) | (u64(ud[1]) << 32)) & 0xffffffffffffULL;
                    trace += fmt::format("  shader={:#x} SRT root={:#x}\n", stage->pgm_hash, root);
                }
                for (u32 binding = 0; binding < stage->buffers.size(); ++binding) {
                    const auto& resource = stage->buffers[binding];
                    if (resource.IsSpecial()) continue;
                    const auto sharp = resource.GetSharp(*stage);
                    trace += fmt::format("    binding={} guest_address={:#x} bytes={} stride={}\n",
                                         binding, VAddr(sharp.base_address),
                                         sharp.GetSize(), sharp.GetStride());
                }
            }
            const auto path = fmt::format("{}/gbuffer-draws.txt", dir);
            if (auto* out = std::fopen(path.c_str(), "ab")) {
                std::fwrite(trace.data(), 1, trace.size(), out);
                std::fclose(out);
            }
        }
        for (u32 i = 0; i < gbuffer.size(); ++i) retain(gbuffer[i], state.colors[i], cb_descs[i].first);
        if (trace_material_tail && terrain_frame_only && material_owner_texel.first < 1920) {
            sotc_material_tail_target = &gbuffer[0];
            sotc_material_tail_bytes = texture_cache.GetImage(cb_descs[0].first).info.guest_size;
            material_tail_draws = 0;
            material_tail_journal.clear();
        }
        if (state.has_depth) retain(depth, state.depth, db_desc.first);
        if (gdraws <= 12 || gdraws % 256 == 0) std::printf("Scene G-buffer draw: %u idx=%u vs=%08x fs=%08x ztest=%u zwrite=%u zfunc=%u "
                    "stencil=%u zclear=%u mrt=%u mask=%x depth=%#llx\n", gdraws,
                    regs.num_indices, u32(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash), u32(ps),
                    unsigned(regs.depth_control.depth_enable), unsigned(regs.depth_control.depth_write_enable),
                    unsigned(regs.depth_control.depth_func), unsigned(regs.depth_control.stencil_enable),
                    unsigned(state.depth.clear), state.num_colors, unsigned(regs.color_target_mask.GetMask(0)),
                    (unsigned long long)depth.address);
    }
    if (terrain_frame_only) {
        if (phase == Geometry && gdraws && depth.view && ps == SotcLightingPs) {
            if (sotc_material_tail_target && gbuffer[0].view) {
                material_patch(gbuffer[0].view.Get(), "light-bound", draws);
                const auto path = fmt::format("{}/terrain-material-tail.tsv", dir);
                if (auto* out = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(material_tail_journal.data(), 1, material_tail_journal.size(), out);
                    std::fclose(out);
                }
                sotc_material_tail_target = nullptr;
            }
            if (material_owner_journal.size() != 0) {
                const auto path = fmt::format("{}/terrain-material-owners.tsv", dir);
                if (auto* out = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(material_owner_journal.data(), 1, material_owner_journal.size(), out);
                    std::fclose(out);
                }
            }
            std::printf("Scene capture: terrain words served to unlisted readers=%llu\n",
                        static_cast<unsigned long long>(
                            sotc_live_model_unlisted_words.load(std::memory_order_relaxed)));
            for (u32 record = 0; record < 2; ++record) {
                const VAddr descriptor = SotcTerrainModelPage + record * SotcTerrainModelRecordStride +
                                         SotcTerrainModelDescriptorOffset;
                const auto& snapshot = sotc_live_model_descriptors[record];
                decltype(snapshot.bytes) backing{};
                const bool readable = runtime_memory_read_backing(descriptor, backing.data(),
                                                                  backing.size());
                std::printf("Scene capture: terrain descriptor record=%u gpu_covers=%d "
                            "cpu_modified=%d snapshot_ready=%d cpu_differs=%d\n",
                            record, buffer_cache.GpuWriteCovers(descriptor, backing.size()),
                            buffer_cache.IsRegionCpuModified(descriptor, backing.size()),
                            snapshot.ready, readable && snapshot.ready && backing != snapshot.bytes);
            }
            static const bool capture_shadows = EmulatorSettingsImpl::Flag("SOTC_SHADOW_INPUTS", false);
            if (capture_shadows) {
                std::printf("Scene capture: deferred-lighting images=%zu fragment descriptors=%zu\n",
                            image_infos.size(), fs->images.size());
                if (fs->images.size() == image_infos.size()) {
                    for (u32 slot = 0; slot < image_infos.size(); ++slot) {
                        void* texture = image_infos[slot].texture;
                        if (!texture) continue;
                        const auto [width, height] = Metal::TextureExtent2D(texture);
                        const auto format = Metal::TexturePixelFormat(texture);
                        const auto sharp = fs->images[slot].GetSharp(*fs);
                        std::printf("Scene capture: lighting slot=%u extent=%ux%u format=%u guest=%#llx\n",
                                    slot, width, height, format,
                                    static_cast<unsigned long long>(sharp.Address()));
                        if (width == 960 && height == 540 &&
                            sharp.GetType() == AmdGpu::ImageType::Color2D) {
                            DumpSotcPostPatch(device, scheduler, texture, dir,
                                              fmt::format("lighting-half-res-{}", slot), 0, 0,
                                              Metal::BlitAspect::All, true);
                        }
                        if (!width || !height || width != 1024 || height > 1024 ||
                            sharp.GetType() != AmdGpu::ImageType::Color2D) continue;
                        const bool depth_stencil = format ==
                            Metal::VkToMtl::PixelFormat(vk::Format::eD32SfloatS8Uint);
                        if (!depth_stencil &&
                            format != Metal::VkToMtl::PixelFormat(vk::Format::eD32Sfloat) &&
                            format != Metal::VkToMtl::PixelFormat(vk::Format::eR32Sfloat)) continue;
                        DumpSotcPostPatch(device, scheduler, texture, dir,
                                          fmt::format("lighting-shadow-{}", slot), 0, 0,
                                          depth_stencil ? Metal::BlitAspect::Depth : Metal::BlitAspect::All,
                                          true);
                    }
                }
            }
            DumpSotcTarget(device, scheduler, runtime, texture_cache, gbuffer[0], dir, "terrain-material");
            DumpSotcTarget(device, scheduler, runtime, texture_cache, depth, dir, "terrain-depth");
            phase = Lighting;
        }
        return;
    }
    auto dump = [&](const SotcTarget& target, const char* name) {
        ground_patch(target, name);
        if (compact_capture) {
            if (target.view && !target.level && !target.slice && !target.z &&
                (target.format == vk::Format::eR16G16B16A16Sfloat ||
                 target.format == vk::Format::eR32Uint)) {
                DumpSotcPostPatch(device, scheduler, target.view.Get(), dir,
                                  fmt::format("shrine-{}", name));
            }
            return;
        }
        DumpSotcTarget(device, scheduler, runtime, texture_cache, target, dir, name);
    };
    if (phase == Geometry && gdraws && ps == 0xbd2fa723) {
        NoteSotcMemory(device, "lighting", buffer_cache, texture_cache, runtime);
        for (size_t i = 0; i < gbuffer.size(); ++i) dump(gbuffer[i], fmt::format("gbuffer{}", i).c_str());
        dump(depth, "scene-depth");
        phase = Lighting;
    }
    if (phase == AfterPost) {
        dump(post, "pre-hud");
        phase = AfterHud;
        return;
    }
    if (phase != Lighting) return;
    if (ps == 0xe19e4ec7) {
        dump(lighting, "lighting");
        dump(scene, "scene-color");
        dump(post, "pre-hud");
        phase = AfterHud;
        return;
    }
    if (state.num_colors && cb_descs[0].first) {
        auto& image = texture_cache.GetImage(cb_descs[0].first);
        if (image.info.pixel_format == vk::Format::eR16G16B16A16Sfloat) {
            if (ps == 0xbd2fa723) {
                retain(lighting, state.colors[0], cb_descs[0].first);
                if (state.num_colors > 1) retain(scene, state.colors[1], cb_descs[1].first);
            }
            if (ps == 0x291dbcd0) {
                NoteSotcMemory(device, "tonemap", buffer_cache, texture_cache, runtime);
                dump(lighting, "lighting");
                dump(scene, "scene-color");
                retain(post, state.colors[0], cb_descs[0].first);
                phase = AfterPost;
            }
        }
    }
}

void Rasterizer::CaptureMaterialOverlap(const RenderState* state, u64 shader) {
    static const char* directory = std::getenv("SOTC_MATERIAL_OVERLAP_DIR");
    if (!directory) {
        return;
    }

    enum class Phase { Idle, First, Gap, Second };
    static Phase phase = Phase::Idle;
    static RenderState attachments;
    static std::array<SotcTarget, 2> targets;
    static SotcTarget depth_target;
    static constexpr std::array<u32, 2> slots{0, 3};
    static u64 frame;
    static u32 first_draws, second_draws;

    const auto dump = [&](const char* point) {
        for (u32 i = 0; i < targets.size(); ++i) {
            const auto name = fmt::format("material-overlap-{}-{}-{}", frame, slots[i], point);
            DumpSotcTarget(device, scheduler, runtime, texture_cache, targets[i], directory,
                           name.c_str());
        }
    };
    if (!state) {
        if (phase == Phase::First && shader == 0xa0adab44) {
            dump("between");
            phase = Phase::Gap;
        }
        return;
    }

    if (phase == Phase::Idle) {
        if (shader != 0x29a78180 || state->width != 1920 || state->height != 1080 ||
            state->num_colors != 7 || !state->has_depth ||
            std::remove(fmt::format("{}/arm-material-overlap", directory).c_str()) != 0) {
            return;
        }
        for (u32 i = 0; i < slots.size(); ++i) {
            const u32 slot = slots[i];
            const auto& attachment = state->colors[slot];
            const auto id = cb_descs[slot].first;
            if (!attachment.texture || !id || attachment.clear) {
                targets = {};
                return;
            }
            const auto& image = texture_cache.GetImage(id);
            if (image.info.pixel_format != vk::Format::eR32Uint) {
                targets = {};
                return;
            }
            targets[i] = {Metal::Object::Retain(attachment.texture), id, image.image_uid,
                          image.info.guest_address, state->width, state->height, attachment.level,
                          attachment.slice, attachment.depth_plane, image.info.pixel_format};
        }
        frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
        first_draws = second_draws = 0;
        attachments = *state;
        if (db_desc.first && state->depth.texture) {
            const auto& image = texture_cache.GetImage(db_desc.first);
            if (image.info.pixel_format == vk::Format::eD32SfloatS8Uint) {
                const auto& depth = state->depth;
                depth_target = {Metal::Object::Retain(depth.texture), db_desc.first, image.image_uid,
                                image.info.guest_address, state->width, state->height, depth.level,
                                depth.slice, depth.depth_plane, image.info.pixel_format};
            }
        }
        dump("before");
        phase = Phase::First;
    }

    if (attachments.CanContinueWithLoad(*state)) {
        if (phase == Phase::First) {
            ++first_draws;
        } else {
            phase = Phase::Second;
            ++second_draws;
        }
        return;
    }
    if (phase == Phase::Second) {
        dump("after");
        const auto name = fmt::format("material-overlap-{}-depth-after", frame);
        DumpSotcTarget(device, scheduler, runtime, texture_cache, depth_target, directory,
                       name.c_str());
        fmt::print("SotC material overlap: frame={} first_draws={} second_draws={}\n",
                   frame, first_draws, second_draws);
    }
    phase = Phase::Idle;
    targets = {};
    depth_target = {};
}

namespace {
struct DrawWorkload {
    struct Count {
        u32 direct{};
        u32 indirect{};
        u32 indirect_known{};
        u32 indirect_empty{};
    };
    using Key = std::tuple<u64, u64, u32, u32, u32>;
    std::map<Key, Count> counts;
    u64 frame{};
    bool sampling{};

    void NextFrame(u64 next, const char* path) {
        if (sampling) {
            if (auto* output = std::fopen(path, "a")) {
                for (const auto& [key, count] : counts) {
                    const auto& [vs, ps, width, height, colors] = key;
                    std::fprintf(output, "%llu\t%llx\t%llx\t%u\t%u\t%u\t%u\t%u\t%u\t%u\n",
                                 static_cast<unsigned long long>(frame),
                                 static_cast<unsigned long long>(vs),
                                 static_cast<unsigned long long>(ps), width, height, colors,
                                 count.direct, count.indirect, count.indirect_known,
                                 count.indirect_empty);
                }
                std::fclose(output);
            }
            counts.clear();
        }
        frame = next;
        sampling = frame % 30 == 0;
    }
};

const char* DrawWorkloadLog() {
    static const char* path = std::getenv("SOTC_DRAW_WORKLOAD_LOG");
    return path;
}

DrawWorkload& GetDrawWorkload() {
    static DrawWorkload workload;
    return workload;
}
} // namespace

void Rasterizer::TraceDrawDepth(const GraphicsPipeline& pipeline, const RenderState& state,
                                const IndirectDraw* args) {
    const bool indirect = args != nullptr;
    if (DrawWorkloadLog()) {
        auto& workload = GetDrawWorkload();
        if (workload.sampling) {
            const auto* ps = pipeline.GetStages()[u32(Shader::SwStage::Fragment)];
            auto& count = workload.counts[{pipeline.GetStage(Shader::SwStage::Vertex).pgm_hash,
                                          ps ? ps->pgm_hash : 0, state.width, state.height,
                                          state.num_colors}];
            ++(indirect ? count.indirect : count.direct);
            if (args && !args->count && args->max_count == 1 &&
                (args->stride == sizeof(VkDrawIndexedIndirectCommand) ||
                 args->stride == sizeof(VkDrawIndirectCommand)) &&
                !buffer_cache.IsRegionGpuModified(args->args, args->stride)) {
                std::array<u32, 2> counts{};
                if (runtime_memory_read_backing(args->args, counts.data(), sizeof(counts))) {
                    ++count.indirect_known;
                    count.indirect_empty += counts[0] == 0 || counts[1] == 0;
                }
            }
        }
    }
    if (!FrameCapture::Tracing() || !db_desc.first) {
        return;
    }
    const auto& regs = Regs();
    const auto& control = regs.depth_control;
    const auto& ops = regs.stencil_control;
    constexpr auto keep = AmdGpu::StencilFunc::Keep;
    const bool stencil_front_changes = regs.stencil_ref_front.stencil_write_mask &&
        (ops.stencil_fail_front != keep || ops.stencil_zpass_front != keep ||
         ops.stencil_zfail_front != keep);
    const bool stencil_back_changes = control.backface_enable &&
        regs.stencil_ref_back.stencil_write_mask &&
        (ops.stencil_fail_back != keep || ops.stencil_zpass_back != keep ||
         ops.stencil_zfail_back != keep);
    const bool depth_write = state.has_depth && control.depth_enable &&
        control.depth_write_enable && !regs.depth_render_control.depth_clear_enable;
    const bool stencil_write = state.has_stencil && control.stencil_enable &&
        !regs.depth_render_control.stencil_clear_enable &&
        (stencil_front_changes || stencil_back_changes);
    const auto& depth = texture_cache.GetImage(db_desc.first).info;
    const auto* ps = pipeline.GetStages()[u32(Shader::SwStage::Fragment)];
    FrameCapture::Trace(fmt::format(
        "Z {:08x} {:08x} {:#x} indirect={} depth_write={} stencil_write={} depth_clear={} "
        "stencil_clear={}",
        pipeline.GetStage(Shader::SwStage::Vertex).pgm_hash, ps ? ps->pgm_hash : 0,
        depth.guest_address, indirect, depth_write, stencil_write, state.depth.clear,
        state.depth.clear_stencil));
}

void Rasterizer::DrawRecord(const GraphicsPipeline* pipeline, const PreparedDraw* used_prepared,
                            bool is_indexed, u32 index_offset) {
    if (DrawPipe::OnStageB()) {
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
    }
    if (sotc_material_tail_target) {
        CaptureSotcLightingBoundary(device, scheduler, *pipeline);
    }
    const auto& regs = Regs();
    // bbport: the pass copying a finished frame to a display buffer; the previous draw's
    // target is that frame.
    // Object motion needs the frame boundary too (its history halves alternate per frame).
    if ((camera_motion->Enabled() || object_motion->Enabled()) && regs.color_buffers[0] &&
        FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address())) {
        scene_started = false;
        camera_motion->OnDisplayPass(cb_descs[0].first);
        if (upscaler->OnFrameStart()) {
            object_motion->InvalidateHistory();
            camera_motion->InvalidateHistory();
        }
        camera_motion->SetJitter(upscaler->Jitter());
        object_motion->OnFrameStart();
        NoteFrameStart();
        static const char* scene_debug = std::getenv("BB_SCENE_DEBUG");
        scene_debug_frame = scene_debug && std::remove(scene_debug) == 0;
        scene_targets->debug = scene_debug_frame;
    }
    if (SotcStageProfile::Enabled()) {
        ++SotcStageProfile::stage_b.draws_direct;
    }
    bind_prepared = used_prepared;
    motion_draw = pipeline->GetGraphicsKey().motion_vectors;
    motion_geometry = 0;

    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_prep_state);
        FlushPendingReadbackWork();
        SetDrawEncoders(*pipeline);
        PrepareRenderState(pipeline);
    }
    // bbport: one color target, or none with a depth target (Scaleform's stencil masks).
    if (const u32 mrt_mask = pipeline->GetGraphicsKey().mrt_mask;
        upscaler->Enabled() && (std::popcount(mrt_mask) == 1 || (mrt_mask == 0 && db_desc.first))) {
        const auto& viewport = Regs().viewports[0];
        upscaler->OnDraw(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                         mrt_mask ? cb_descs[0].first : VideoCore::ImageId{}, db_desc.first,
                         UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2));
    }
    const PreparedDraw* draw_prepared = bind_prepared;
    // bbport: vertex and index buffers are resolved while the helper binds textures (their
    // commands are recorded after BeginRendering, as before).
    draw_inputs = {pipeline, draw_prepared, index_offset, is_indexed, true, false};
    const bool bound = [&] {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_bind_res);
        return BindResources(pipeline);
    }();
    bind_prepared = nullptr; // indirect draws and dispatches bind without prepared sharps
    const bool inputs_resolved = draw_inputs.resolved;
    draw_inputs.pending = false;
    if (TraceSotcOwnerDraw(regs)) {
        std::printf("Scene capture: owner resource binding=%d\n", bound);
    }
    if (!bound) {
        if (sotc_srt_corrected_draw) {
            std::printf("SotC shader-table sync: corrected draw declined by resource binding\n");
        }
        return;
    }
    const auto state = [&] {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_begin_rend);
        return BeginRendering(pipeline);
    }();
    CaptureMaterialOverlap(&state, pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash);
    static const char* capture_dir = std::getenv("SOTC_SCENE_CAPTURE_DIR");
    if (capture_dir) CaptureSotcDraw(pipeline, state, capture_dir);

    if (!inputs_resolved) {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_resolve_vi);
        ResolveVertexBuffers(pipeline, draw_prepared);
        if (is_indexed) {
            ResolveIndexBuffer(index_offset);
        }
    }

    // bbport: screen-space (clip disabled) draws into the upscaler's output-size images.
    push_data.xscale *= target_scale[0];
    push_data.xoffset *= target_scale[0];
    push_data.yscale *= target_scale[1];
    push_data.yoffset *= target_scale[1];
    if (motion_draw && motion_geometry) {
        const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
        const auto [base_vertex, first_instance] =
            GetDrawOffsets(regs, vs, pipeline->GetFetchShader());
        const u32 index_size =
            regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16 ? 2u : 4u;
        const VAddr index_address = is_indexed
            ? regs.index_base_address.Address<VAddr>() + u64(index_offset) * index_size : 0;
        // Without a character-size skeleton the draw is gated on its bone palette changing
        // since last frame (model constants follow the camera, the palette does not). The
        // check comes first: most gated draws are static world pieces with long index lists.
        static const bool all_motion = [] {
            const char* value = std::getenv("BB_OBJECT_MOTION_ALL");
            return value && value[0] == '1';
        }();
        bool gated = !all_motion;
        u64 palette = 0;
        for (const auto& resource : vs.buffers) {
            if (resource.IsSpecial()) continue;
            const auto buffer = resource.GetSharp(vs);
            const u32 size = buffer.GetSize();
            if (!buffer.Valid() || buffer.GetStride() != 16) continue;
            const auto role = Motion::ClassifyBuffer(size);
            if (role == Motion::BufferRole::Skeleton) {
                gated = false;
                break;
            }
            const VAddr address = buffer.base_address;
            if (role == Motion::BufferRole::SmallSkeleton &&
                memory->IsValidGpuMapping(address, 0) &&
                memory->ClampRangeSize(address, size) == size) {
                palette = XXH3_64bits_withSeed(reinterpret_cast<const void*>(address), size,
                                               palette);
            }
        }
        push_data.motion_param = 0;
        if (!gated || object_motion->Moving({.shader = vs.pgm_hash,
                                             .geometry = motion_geometry,
                                             .indices = index_address,
                                             .index_count = regs.num_indices,
                                             .instances = regs.num_instances.NumInstances(),
                                             .first_instance = first_instance},
                                            palette)) {
            Motion::VertexRange range{base_vertex, regs.num_indices};
            u64 topology = 0;
            if (is_indexed) {
                range = {};
                const u64 bytes = u64(regs.num_indices) * index_size;
                if (index_address && memory->IsValidGpuMapping(index_address, 0) &&
                    memory->ClampRangeSize(index_address, bytes) == bytes) {
                    const bool restart = regs.enable_primitive_restart != 0;
                    const u32 count = regs.num_indices;
                    const auto scanned = object_motion->IndexRange(
                        {index_address, count, index_size, s32(base_vertex), restart}, [&] {
                            const auto* data = reinterpret_cast<const void*>(index_address);
                            const auto scan_range =
                                index_size == 2
                                    ? Motion::IndexedRange(
                                          std::span(static_cast<const u16*>(data), count),
                                          s32(base_vertex), restart)
                                    : Motion::IndexedRange(
                                          std::span(static_cast<const u32*>(data), count),
                                          s32(base_vertex), restart);
                            return Motion::IndexRangeCache::Result{scan_range,
                                                                   XXH3_64bits(data, bytes)};
                        });
                    range = scanned.range;
                    topology = scanned.topology;
                }
            }
            push_data.motion_param = object_motion->PrepareDraw({
                .shader = vs.pgm_hash,
                .geometry = motion_geometry,
                .indices = index_address,
                .topology = topology,
                .index_count = regs.num_indices,
                .instances = regs.num_instances.NumInstances(),
                .first_instance = first_instance,
                .vertices = range,
            });
        }
    }
    // bbport: jitter geometry drawn with the scene depth, not full-screen passes (a shifted
    // full-screen quad leaves an edge column unwritten).
    draw_jitter = {};
    if (upscaler->Enabled() && db_desc.first && db_desc.first == camera_motion->Depth() &&
        (regs.num_indices > 6 || regs.num_instances.NumInstances() > 1)) {
        draw_jitter = upscaler->Jitter();
    }
    const Metal::Draw::DrawState draw_state = [&] {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_dyn_state);
        auto ds = UpdateDynamicState(pipeline, is_indexed, state);
        MarkPass(pipeline, state);
        return ds;
    }();
    const bool one = sotc_depth_probe_armed && ProbeSotcDepth(pipeline,state,draw_state,is_indexed,0, {},false);
    auto capture_material = [&](const char* name) {
        if (!cb_descs[0].first || !state.colors[0].texture) return;
        const auto id = cb_descs[0].first;
        const auto& image = texture_cache.GetImage(id);
        const auto& color = state.colors[0];
        const SotcTarget target{Metal::Object::Retain(color.texture), id, image.image_uid,
                               image.info.guest_address, state.width, state.height,
                               color.level, color.slice, color.depth_plane, image.info.pixel_format};
        DumpSotcTarget(device, scheduler, runtime, texture_cache, target, capture_dir, name);
    };
    static const bool capture_lighting = std::getenv("SOTC_SYNC_LIGHTING") != nullptr;
    const auto* material_fragment = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    static const bool trace_light = std::getenv("SOTC_SHRINE_LIGHT_INPUTS") != nullptr;
    const bool capture_light_inputs = trace_light && capture_dir && sotc_lighting_draw &&
        state.width == 1920 && state.height == 1080 && material_fragment &&
        material_fragment->pgm_hash == SotcLightingPs;
    const bool capture_terrain_normal = trace_light && capture_dir && sotc_material_draw &&
        state.width == 1920 && state.height == 1080 && state.num_colors >= 2 &&
        material_fragment && material_fragment->pgm_hash == SotcMaterialPs;
    const auto capture_normal = [&](const char* when) {
        const auto& target = state.colors[1];
        if (target.texture && !target.level && !target.slice && !target.depth_plane)
            DumpSotcPostPatch(device, scheduler, target.texture, capture_dir,
                              fmt::format("terrain-normal-{}", when));
    };
    if (capture_terrain_normal) capture_normal("before");
    const auto capture_light_targets = [&](const char* when) {
        for (u32 slot = 0; slot < std::min(state.num_colors, 2u); ++slot) {
            const auto& target = state.colors[slot];
            if (target.texture && !target.level && !target.slice && !target.depth_plane)
                DumpSotcPostPatch(device, scheduler, target.texture, capture_dir,
                                  fmt::format("light-{}-{}", when, slot));
        }
    };
    if (capture_light_inputs) {
        const auto& fs = *material_fragment;
        std::printf("Scene capture: light ordinal=%u inputs=%zu bound=%zu\n",
                    sotc_probe_ordinal, fs.images.size(), image_infos.size());
        if (fs.images.size() == image_infos.size()) {
            for (u32 slot = 0; slot < fs.images.size(); ++slot) {
                const auto sharp = fs.images[slot].GetSharp(fs);
                void* texture = image_infos[slot].texture;
                const auto extent = texture ? Metal::TextureExtent2D(texture) : std::array<u32, 2>{};
                std::printf("Scene capture: light slot=%u guest=%#llx extent=%ux%u metal_fmt=%u\n",
                            slot, static_cast<unsigned long long>(sharp.Address()),
                            extent[0], extent[1], texture ? Metal::TexturePixelFormat(texture) : 0);
                if (texture && extent == std::array<u32, 2>{1920, 1080} &&
                    sharp.base_level == 0 && sharp.GetType() == AmdGpu::ImageType::Color2D &&
                    Metal::TexturePixelFormat(texture) < 250) {
                    DumpSotcPostPatch(device, scheduler, texture, capture_dir,
                                      fmt::format("light-input-{}", slot));
                }
            }
        }
        capture_light_targets("before");
    }
    const bool model_material = sotc_model_probe && sotc_srt_test_armed &&
        !sotc_model_material_sampled && sotc_depth_index_address && is_indexed &&
        SotcSceneExtent(state.width, state.height) && state.num_colors >= 4 &&
        regs.num_indices == 12195 && !regs.depth_control.depth_write_enable &&
        regs.index_base_address.Address<VAddr>() == sotc_depth_index_address &&
        pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash == SotcMaterialVs &&
        material_fragment && material_fragment->pgm_hash == SotcMaterialPs;
    if ((sotc_material_draw && !capture_lighting) || model_material) {
        capture_material("material-before");
    }
    if (model_material) {
        NoteSotcMemory(device, "material", buffer_cache, texture_cache, runtime);
        const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
        const auto sharp = vs.buffers.size() > 1 ? vs.buffers[1].GetSharp(vs) : AmdGpu::Buffer{};
        if (sotc_model_material_probe) {
            const auto fragment_model = material_fragment->buffers.empty() ? AmdGpu::Buffer{} :
                material_fragment->buffers[0].GetSharp(*material_fragment);
            std::printf("Scene capture: material fragment model=%#llx size=%u reads=%u images=%zu\n",
                        static_cast<unsigned long long>(fragment_model.base_address),
                        u32(fragment_model.GetSize()), sotc_model_fragment_reads,
                        material_fragment->images.size());
            std::printf("Scene capture: material descriptor depth=%#llx matching=%u other=%#llx invalid=%d cpuDirty=%d\n",
                        static_cast<unsigned long long>(sotc_srt_descriptor_address),
                        sotc_model_material_words,
                        static_cast<unsigned long long>(sotc_model_material_other),
                        sotc_model_snapshot_invalid,
                        buffer_cache.IsRegionCpuModified(sotc_srt_descriptor_address,
                                                         SotcModelDescriptorBytes));
        }
        std::printf("Scene capture: model material draw=%u vs=%08x ps=%08x index=%#llx model=%#llx size=%u\n",
                    sotc_probe_ordinal, u32(vs.pgm_hash), u32(material_fragment->pgm_hash),
                    static_cast<unsigned long long>(sotc_depth_index_address),
                    static_cast<unsigned long long>(sharp.base_address), u32(sharp.GetSize()));
    }
    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_sched_begin_rend);
        scheduler.BeginRendering(state);
    }

    const auto& vs_info = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto& fetch_shader = pipeline->GetFetchShader();
    const auto [vertex_offset, instance_offset] = GetDrawOffsets(regs, vs_info, fetch_shader);

    const u32 num_indices = regs.num_indices;
    const u32 num_instances = regs.num_instances.NumInstances();
    const u32 first_vertex = vertex_offset;
    const u32 first_instance = instance_offset;
    // Indexed: the index buffer is bound at the first index; the base vertex is added to each.
    const Metal::Draw::DrawArgs draw_args{
        .count = num_indices,
        .instances = num_instances,
        .first = is_indexed ? 0u : first_vertex,
        .vertex_offset = is_indexed ? s32(first_vertex) : 0,
        .first_instance = first_instance,
        .indexed = is_indexed,
    };
    const u64 rec_start = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
    OrderAccesses();
    // Right before the command: the copies share its chunk (push_data is final here).
    const Metal::Draw::Resources resources = RecordResources(is_indexed);
    // bbport: the pipeline may still be compiling on the creation pool; the recording thread
    // waits for it as late as possible (failed: the draw helper skips and counts it).
    scheduler.RecordDraw(
        [=, runs = &scheduler.GetDrawRuns()](Metal::Encoder& e) {
            runs->Draw(e, DrawPipelines(*pipeline), draw_state, resources, draw_args);
        },
        IsTessellated(*pipeline));
    if (SotcStageProfile::Enabled()) {
        SotcStageProfile::stage_b.cycles_order_rec += bbport::CpuCycles() - rec_start;
    }
    TraceDrawDepth(*pipeline, state, nullptr);
    if (FrameCapture::Active()) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        FrameCapture::Draw(vs_info.pgm_hash, ps ? ps->pgm_hash : 0, num_indices, num_instances);
        if (const auto& bc = regs.blend_control[0]; bc.enable && regs.color_buffers[0]) {
            char note[128];
            std::snprintf(note, sizeof(note), "\n  blend ps %08x idx %u: src %u dst %u func %u z %u%u",
                          u32(ps ? ps->pgm_hash : 0), num_indices, u32(bc.color_src_factor),
                          u32(bc.color_dst_factor), u32(bc.color_func),
                          u32(regs.depth_control.depth_enable),
                          u32(regs.depth_control.depth_write_enable));
            FrameCapture::Note(note);
        }
    }
    if (sotc_capture_tonemap_output) {
        DumpSotcPostPatch(device, scheduler, state.colors[0].texture, capture_dir, "post-output");
        sotc_capture_tonemap_output = false;
    }
    if (one) ProbeSotcDepth(pipeline,state,draw_state,is_indexed,0, {},true);
    if ((sotc_material_draw && !capture_lighting) || model_material) {
        capture_material("material-after");
    }
    sotc_model_material_sampled |= model_material;
    if (capture_terrain_normal) capture_normal("after");
    if (capture_light_inputs) capture_light_targets("after");
    if (sotc_lighting_draw) capture_material("lighting-after");
    DebugState.IncDrawCall();
    if (PassLabels() == 2) {
        scheduler.EndRendering();
    }

    ResetBindings();
    runtime.GetStagingPool().DrainAllocationBurst();
    scheduler.KickRecording();
}

void Rasterizer::DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 stride,
                              u32 max_count, VAddr count_address, u16 vertex_sgpr_offset,
                              u16 instance_sgpr_offset) {
    RENDERER_TRACE;
    const auto& regs = Regs();
    const bool trace_owner = TraceSotcOwnerDraw(regs);
    if (trace_owner) {
        std::printf("Scene capture: owner indirect index=%#llx ps=%#llx args=%#llx draw_count=%u "
                    "gpu_count_address=%#llx indexed=%d write=%u viewport=%gx%g\n",
                    static_cast<unsigned long long>(regs.index_base_address.Address<VAddr>()),
                    static_cast<unsigned long long>(regs.ps_program.Address<u32*>() ?
                        AmdGpu::GetParams(regs.ps_program).hash : 0),
                    static_cast<unsigned long long>(arg_address + offset), max_count,
                    static_cast<unsigned long long>(count_address), is_indexed,
                    unsigned(regs.depth_control.depth_write_enable),
                    regs.viewports[0].xscale * 2, regs.viewports[0].yscale * 2);
    }
    // bbport: like direct draws, handed to the recording thread after the pipeline selection
    // (else the GPU thread waited here for a whole frame of queued draws).
    const bool pipelined = UseDrawPipe() && FilterDrawPasses() &&
                           !BbToggle::Disabled(BbToggle::PipelinedIndirectDraws);
    if (!pipelined) {
        DrainDrawPipe();
        scheduler.PopPendingOperations();
        if (!FilterDraw()) {
            if (trace_owner) std::puts("Scene capture: owner indirect filtered");
            return;
        }
    }

    const DrawIndirectParams params = {
        .vertex_sgpr_offset = vertex_sgpr_offset,
        .instance_sgpr_offset = instance_sgpr_offset,
    };
    sotc_draw_used_shared = false;
    sotc_graphics_selecting = true;
    // The expanded table lookup can select a new material pipeline after the corresponding
    // depth has already been written. Skipping that material draw leaves a hole in the G-buffer.
    // Wait only for the measured material draw's pipeline compilation, never GPU completion.
    static const bool wait_for_shrine_material = std::getenv("SOTC_SHRINE_WAIT_MATERIAL") != nullptr;
    const bool wait_for_material = wait_for_shrine_material && sotc_expand_tables &&
        sotc_srt_test_armed && is_indexed && regs.num_indices == 24780 &&
        !regs.depth_control.depth_write_enable &&
        regs.ps_program.Address<u32*>() && AmdGpu::GetParams(regs.ps_program).hash == SotcMaterialPs;
    static const bool prioritize_shrine_material =
        std::getenv("SOTC_SHRINE_PRIORITIZE_MATERIAL") != nullptr;
    static const bool sync_facade = std::getenv("SOTC_SHRINE_SYNC_FACADE") != nullptr;
    const bool wait_for_facade = (sync_facade || sotc_texture_table_enabled) &&
        sotc_srt_test_armed && is_indexed &&
        regs.num_indices == 1002682 && std::abs(regs.viewports[0].xscale) == 960 &&
        !regs.depth_control.depth_write_enable && regs.ps_program.Address<u32*>() &&
        AmdGpu::GetParams(regs.ps_program).hash == 0x78d8beef;
    sotc_facade_selecting = sync_facade && wait_for_facade;
    if (sotc_facade_selecting) sotc_facade_snapshots = {};
    const bool wait_for_color = wait_for_material || wait_for_facade;
    const GraphicsPipeline* pipeline = pipeline_cache.GetGraphicsPipeline(
        params, nullptr, wait_for_color ? &wait_for_color : nullptr, 500'000'000, trace_owner,
        wait_for_color && prioritize_shrine_material);
    sotc_facade_selecting = false;
    sotc_graphics_selecting = false;
    sotc_expanded_draws += pipeline && sotc_draw_used_shared;
    if (!pipeline) {
        return;
    }
    const IndirectDraw indirect = {arg_address + offset, count_address, stride, max_count};
    if (pipelined) {
        PostDraw(pipeline, nullptr, is_indexed, 0, nullptr, &indirect);
        return;
    }
    DrawIndirectRecord(pipeline, is_indexed, indirect);
}

namespace {
bool EarlyReadbackFlushEnabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("SOTC_EARLY_READBACK_FLUSH");
        return !value || std::string_view(value) != "0";
    }();
    return enabled;
}

bool IsSotcReadbackProducer(u64 pgm_hash) noexcept {
    switch (pgm_hash) {
    case 0x4defcf7fULL:
    case 0x2e0f474bULL:
    case 0x93aec24bULL:
    case 0x729c541eULL:
    case 0xf94d23d4ULL:
    case 0xa3f16e0cULL:
        return true;
    default:
        return false;
    }
}
} // namespace

void Rasterizer::FlushPendingReadbackWork() {
    if (!EarlyReadbackFlushEnabled() || scheduler.IsRendering()) {
        return;
    }
    const u64 target_tick = pending_readback_tick.load(std::memory_order_acquire);
    if (target_tick != 0 && target_tick == scheduler.CurrentTick()) {
        pending_readback_tick.store(0, std::memory_order_release);
        scheduler.Flush();
    }
}

void Rasterizer::DrawIndirectRecord(const GraphicsPipeline* pipeline, bool is_indexed,
                                    const IndirectDraw& indirect) {
    if (DrawPipe::OnStageB()) {
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
    }
    if (sotc_material_tail_target) {
        CaptureSotcLightingBoundary(device, scheduler, *pipeline);
    }
    if (SotcStageProfile::Enabled()) {
        ++SotcStageProfile::stage_b.draws_indirect;
    }
    const VAddr count_address = indirect.count;
    const u32 stride = indirect.stride;
    const u32 max_count = indirect.max_count;
    static const char* capture_dir = std::getenv("SOTC_SCENE_CAPTURE_DIR");
    if (!count_address && max_count == 1 &&
        ((is_indexed && stride == sizeof(VkDrawIndexedIndirectCommand)) ||
         (!is_indexed && stride == sizeof(VkDrawIndirectCommand)))) {
        if (!buffer_cache.IsRegionGpuModified(indirect.args, stride)) {
            bool cpu_empty = false;
            bool cpu_known = false;
            if (is_indexed) {
                VkDrawIndexedIndirectCommand args{};
                if (runtime_memory_read_backing(indirect.args, &args, sizeof(args))) {
                    cpu_known = true;
                    cpu_empty = (args.indexCount == 0 || args.instanceCount == 0);
                }
            } else {
                VkDrawIndirectCommand args{};
                if (runtime_memory_read_backing(indirect.args, &args, sizeof(args))) {
                    cpu_known = true;
                    cpu_empty = (args.vertexCount == 0 || args.instanceCount == 0);
                }
            }
            if (cpu_known) {
                if (cpu_empty) {
                    if (SotcStageProfile::Enabled()) {
                        ++SotcStageProfile::stage_b.ind_cpu_zero;
                    }
                    const auto& indirect_regs = Regs();
                    const bool non_clear_draw =
                        !indirect_regs.depth_render_control.depth_clear_enable &&
                        !indirect_regs.depth_render_control.stencil_clear_enable &&
                        (indirect_regs.color_control.mode ==
                             AmdGpu::ColorControl::OperationMode::Normal ||
                         indirect_regs.color_control.mode ==
                             AmdGpu::ColorControl::OperationMode::Disable);
                    if (non_clear_draw && !sotc_material_tail_target && !capture_dir) {
                        return;
                    }
                } else if (SotcStageProfile::Enabled()) {
                    ++SotcStageProfile::stage_b.ind_cpu_nonzero;
                }
            }
        } else if (SotcStageProfile::Enabled()) {
            ++SotcStageProfile::stage_b.ind_gpu_mod;
        }
    }

    // Indirect arguments may be GPU-written: leave these draws on camera fallback.
    motion_draw = false;
    motion_geometry = 0;
    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_prep_state);
        FlushPendingReadbackWork();
        // (The count clamp and the indirect geometry kernels read the records in compute encoders.)
        SetDrawEncoders(*pipeline, true);
        PrepareRenderState(pipeline);
    }
    if (const u32 mrt_mask = pipeline->GetGraphicsKey().mrt_mask;
        upscaler->Enabled() && (std::popcount(mrt_mask) == 1 || (mrt_mask == 0 && db_desc.first))) {
        const auto& viewport = Regs().viewports[0];
        upscaler->OnDraw(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                         mrt_mask ? cb_descs[0].first : VideoCore::ImageId{}, db_desc.first,
                         UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2));
    }
    const bool bound = [&] {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_bind_res);
        return BindResources(pipeline);
    }();
    if (TraceSotcOwnerDraw(Regs())) {
        std::printf("Scene capture: owner indirect resource binding=%d\n", bound);
    }
    if (!bound) {
        return;
    }
    const auto state = [&] {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_begin_rend);
        return BeginRendering(pipeline);
    }();
    CaptureMaterialOverlap(&state, pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash);
    if (capture_dir) CaptureSotcDraw(pipeline, state, capture_dir);

    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_resolve_vi);
        ResolveVertexBuffers(pipeline);
        if (is_indexed) {
            ResolveIndexBuffer();
        }
    }

    // SotC writes many single-draw records with PM4 WRITE_DATA. Snapshot ordinary
    // triangle-list draws in command order, before the guest reuses their bytes.
    // The indirect path still handles GPU-written arguments and special topologies.
    static const bool snapshot_args = [] {
        const char* value = std::getenv("SOTC_SNAPSHOT_DRAW_ARGS");
        return value && std::string_view(value) == "1";
    }();
    std::optional<Metal::Draw::DrawArgs> direct;
    if (snapshot_args && !count_address && max_count == 1 &&
        pipeline->GetKey().prim_type == AmdGpu::PrimitiveType::TriangleList &&
        !IsTessellated(*pipeline) &&
        !pipeline->GetStages()[u32(Shader::SwStage::Geometry)] &&
        !buffer_cache.IsRegionGpuModified(indirect.args, stride)) {
        if (is_indexed && stride == sizeof(VkDrawIndexedIndirectCommand)) {
            VkDrawIndexedIndirectCommand args{};
            if (runtime_memory_read_backing(indirect.args, &args, sizeof(args))) {
                direct = {args.indexCount, args.instanceCount, args.firstIndex,
                          args.vertexOffset, args.firstInstance, true};
            }
        } else if (!is_indexed && stride == sizeof(VkDrawIndirectCommand)) {
            VkDrawIndirectCommand args{};
            if (runtime_memory_read_backing(indirect.args, &args, sizeof(args))) {
                direct = {args.vertexCount, args.instanceCount, args.firstVertex, 0,
                          args.firstInstance, false};
            }
        }
    }
    if (direct) {
        static u64 snapshots{};
        static u64 material_snapshots{};
        material_snapshots += state.num_colors >= 7;
        if (++snapshots == 1 || snapshots % 262144 == 0) {
            std::printf("SotC CPU-owned draw arguments: %llu snapshots, %llu with seven targets\n",
                        static_cast<unsigned long long>(snapshots),
                        static_cast<unsigned long long>(material_snapshots));
        }
    }
    // bbport: without a GPU count Metal reads the records at a 32-bit indirectBufferOffset
    // (copied when they end past 4 GiB of the arena); with one, the clamp kernel reads them at
    // any offset and draws from its own scratch buffer (Encoder::DrawIndirectCount).
    const u64 ind_obt_start = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
    const auto [buffer, base] = direct ? std::pair<const VideoCore::Buffer*, u64>{} :
        count_address == 0
            ? buffer_cache.ObtainDrawArgumentBuffer(indirect.args, stride * max_count)
            : buffer_cache.ObtainBuffer(indirect.args, stride * max_count, false, false, true,
                                        BbArenaRuns::Caller::Indirect);
    if (count_address != 0 && base + u64(stride) * max_count > (u64{1} << 32)) {
        BbStats::indirect_counted_high.fetch_add(1, std::memory_order_relaxed);
    }
    if (buffer) NoteRead(buffer, base, stride * max_count);
    if (FrameCapture::Tracing()) {
        FrameCapture::Trace(fmt::format("A {:#x} {}", indirect.args, stride * max_count));
    }

    const VideoCore::Buffer* count_buffer;
    u64 count_offset;
    if (count_address != 0) {
        std::tie(count_buffer, count_offset) = buffer_cache.ObtainBuffer(
            count_address, 4, false, false, true, BbArenaRuns::Caller::Indirect);
        NoteRead(count_buffer, count_offset, 4);
    }
    if (SotcStageProfile::Enabled()) {
        SotcStageProfile::stage_b.cycles_indirect_obtain += bbport::CpuCycles() - ind_obt_start;
    }

    // bbport: screen-space (clip disabled) draws into the upscaler's output-size images.
    push_data.xscale *= target_scale[0];
    push_data.xoffset *= target_scale[0];
    push_data.yscale *= target_scale[1];
    push_data.yoffset *= target_scale[1];
    draw_jitter = {};
    if (upscaler->Enabled() && db_desc.first && db_desc.first == camera_motion->Depth()) {
        draw_jitter = upscaler->Jitter();
    }
    const Metal::Draw::DrawState draw_state = [&] {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_dyn_state);
        auto ds = UpdateDynamicState(pipeline, is_indexed, state);
        MarkPass(pipeline, state);
        return ds;
    }();
    const auto* facade_fs = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    const bool facade = capture_dir && sotc_srt_test_armed && std::getenv("SOTC_SHRINE_DEPTH_OWNER") &&
        Regs().num_indices == 1002682 && state.width == 1920 && state.height == 1080 &&
        facade_fs && facade_fs->pgm_hash == 0x78d8beef && state.num_colors >= 4;
    const auto capture_facade = [&](const char* when) {
        for (u32 i = 0; i < 4; ++i) {
            const auto& att = state.colors[i];
            if (att.texture && !att.level && !att.slice && !att.depth_plane)
                DumpSotcPostPatch(device, scheduler, att.texture, capture_dir,
                    fmt::format("facade-{}-{}-g{}", sotc_probe_ordinal, when, i), 960, 320);
        }
    };
    if (facade) {
        capture_facade("before");
        for (u32 i = 0; i < facade_fs->images.size(); ++i) {
            const auto sharp = facade_fs->images[i].GetSharp(*facade_fs);
            std::printf("Scene capture: facade draw=%u slot=%u guest=%#llx type=%u size=%ux%u\n",
                        sotc_probe_ordinal, i, static_cast<unsigned long long>(sharp.Address()),
                        unsigned(sharp.GetType()), sharp.width + 1, sharp.height + 1);
        }
    }
    const bool one = sotc_depth_probe_armed && ProbeSotcDepth(pipeline,state,draw_state,is_indexed,indirect.args, buffer ? buffer->Ref(base) : Metal::BufferRef{},false);
    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_sched_begin_rend);
        scheduler.BeginRendering(state);
    }

    ASSERT(stride == (is_indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                 : sizeof(VkDrawIndirectCommand)));
    // The records and the GPU count are arguments of the draw calls (hazard-tracked by Metal).
    const Metal::Draw::IndirectArgs indirect_args{
        .args = buffer ? buffer->Ref(base) : Metal::BufferRef{},
        .count = max_count,
        .stride = stride,
        .indexed = is_indexed,
        .count_buffer =
            count_address != 0 ? count_buffer->Ref(count_offset) : Metal::BufferRef{},
    };
    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_order_rec);
        OrderAccesses();
        const Metal::Draw::Resources resources = RecordResources(is_indexed);
        // Indirect tessellated draws are skipped by the helper (no run is left waiting).
        scheduler.RecordDraw(
            [=, runs = &scheduler.GetDrawRuns()](Metal::Encoder& e) {
                if (direct) {
                    runs->Draw(e, DrawPipelines(*pipeline), draw_state, resources, *direct);
                } else {
                    runs->DrawIndirect(e, DrawPipelines(*pipeline), draw_state, resources,
                                       indirect_args);
                }
            },
            false);
    }
    TraceDrawDepth(*pipeline, state, &indirect);
    if (sotc_capture_tonemap_output) {
        DumpSotcPostPatch(device, scheduler, state.colors[0].texture, capture_dir, "post-output");
        sotc_capture_tonemap_output = false;
    }
    if (facade) capture_facade("after");
    // Read the same indirect record Metal consumed, after the draw and before reuse.
    const auto& regs = Regs();
    static const bool compact_capture = std::getenv("SOTC_SHRINE_COMPACT_CAPTURE") != nullptr;
    if (!compact_capture && capture_dir && sotc_srt_test_armed && buffer && !direct && is_indexed &&
        max_count == 1 && !count_address && state.width == 1920 && state.height == 1080 &&
        (regs.num_indices == 1002682 || regs.num_indices == 1510998) &&
        std::getenv("SOTC_SHRINE_DEPTH_OWNER")) {
        auto copy = std::make_shared<VideoCore::Buffer>(device, VideoCore::MemoryType::HostCached,
                                                       0, 256, "Shrine indirect record");
        scheduler.EndRendering();
        scheduler.Record([copy, src = buffer->Ref(base)](Metal::Encoder& e) {
            e.CopyBuffer(src, copy->Ref(), sizeof(VkDrawIndexedIndirectCommand));
        });
        scheduler.DeferPriorityOperation([copy, draw = sotc_probe_ordinal, address = indirect.args] {
            VkDrawIndexedIndirectCommand cmd{};
            std::memcpy(&cmd, copy->mapped_data.data(), sizeof(cmd));
            const auto path = fmt::format("{}/facade-indirect.tsv", capture_dir);
            if (auto* file = std::fopen(path.c_str(), "a")) {
                std::fprintf(file, "%u\t%llx\t%u\t%u\t%u\t%d\t%u\n", draw,
                             static_cast<unsigned long long>(address), cmd.indexCount,
                             cmd.instanceCount, cmd.firstIndex, cmd.vertexOffset, cmd.firstInstance);
                std::fclose(file);
            }
        });
    }
    if (one) ProbeSotcDepth(pipeline,state,draw_state,is_indexed,indirect.args, buffer ? buffer->Ref(base) : Metal::BufferRef{},true);
    DebugState.IncDrawCall();
    if (PassLabels() == 2) {
        scheduler.EndRendering();
    }

    ResetBindings();
    runtime.GetStagingPool().DrainAllocationBurst();
    scheduler.KickRecording();
}

void Rasterizer::DispatchDirect() {
    RENDERER_TRACE;
    const auto& cs_program = CsRegs();
    if ((cs_program.dim_x == 0 || cs_program.dim_y == 0 || cs_program.dim_z == 0) &&
        !FrameCapture::Active()) {
        return;
    }
    BbStats::dispatches.fetch_add(1, std::memory_order_relaxed);
    static const bool sync_direct_replicate = [] {
        const char* replicate = std::getenv("SOTC_REPLICATE_CPU");
        const char* draw_pipe = std::getenv("BB_DRAW_PIPE");
        const char* pipelined_replicate = std::getenv("SOTC_PIPELINED_REPLICATE");
        return replicate && std::strcmp(replicate, "1") == 0 &&
               draw_pipe && std::strcmp(draw_pipe, "1") == 0 &&
               pipelined_replicate && std::strcmp(pipelined_replicate, "1") == 0;
    }();
    // The replicate shader publishes guest bytes on stage A after pending draw packets drain.
    static const bool narrow_replicate = [] {
        const char* value = std::getenv("SOTC_PIPELINED_REPLICATE_NARROW");
        return value && std::string_view(value) == "1";
    }();
    static const bool queue_replicate =
        EmulatorSettingsImpl::Flag("SOTC_QUEUE_REPLICATE", false);
    const bool tracked_replicate = queue_replicate && constant_ring &&
                                   !BbToggle::Disabled(BbToggle::ConstantRing);
    const bool pipelined =
        UseDrawPipe() && !BbToggle::Disabled(BbToggle::PipelinedDispatch) &&
        (!sync_direct_replicate ||
         (narrow_replicate &&
          (tracked_replicate || AmdGpu::GetParams(CsRegs()).hash != 0x50784801u)));
    if (!pipelined) {
        DrainDrawPipe();
    }
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (!pipeline) {
        return;
    }
    if (pipelined) {
        PostDraw(pipeline, nullptr, false, 0, &CsRegs());
        return;
    }
    DispatchRecord(pipeline);
}

bool Rasterizer::TryRecordNarrowIndirect(const Shader::Info& cs,
                                         const AmdGpu::ComputeProgram& program) {
    static const bool enabled = [] {
        const char* batch = std::getenv("SOTC_BATCH_INDIRECT_RECORDS");
        const char* narrow = std::getenv("SOTC_NARROW_INDIRECT_RECORDS");
        return batch && std::string_view(batch) == "1" && narrow && std::string_view(narrow) == "1";
    }();
    const auto* profiler = GpuProfiler::Get();
    if (!enabled || cs.pgm_hash != 0xc54081d1 || !device.HazardTracking() || cs.uses_dma ||
        FrameCapture::Active() || (profiler && !profiler->NaturalRenderPasses()) ||
        program.dim_x != 1 || program.dim_y != 1 ||
        program.dim_z != 1 || cs.buffers.size() != 4 || !cs.images.empty() || !cs.samplers.empty()) {
        return false;
    }
    const auto flat = cs.FlatUserData();
    if (flat.size() <= 33 || flat[33] != 5 || cs.buffers[0].IsSpecial() ||
        cs.buffers[1].IsSpecial() || cs.buffers[2].IsSpecial() ||
        cs.buffers[3].buffer_type != Shader::BufferType::Flatbuf ||
        cs.buffers[0].is_written || cs.buffers[1].is_written || !cs.buffers[2].is_written ||
        cs.buffers[0].is_formatted || cs.buffers[1].is_formatted) {
        return false;
    }
    const auto count = cs.buffers[0].GetSharp(cs);
    const auto source = cs.buffers[1].GetSharp(cs);
    const auto target = cs.buffers[2].GetSharp(cs);
    constexpr u32 word_size = sizeof(u32);
    constexpr u32 record_size = 5 * word_size;
    const u64 source_offset = u32(flat[18] * word_size);
    const u64 count_offset = u32(flat[19] * word_size);
    const auto valid = [&](const AmdGpu::Buffer& buffer, u64 offset, u32 size) {
        return buffer.base_address && buffer.base_address % word_size == 0 &&
               offset <= buffer.GetSize() && size <= buffer.GetSize() - offset &&
               IsMapped(buffer.base_address + offset, size) &&
               memory->ClampRangeSize(buffer.base_address + offset, size) == size;
    };
    auto& runs = scheduler.GetDrawRuns();
    if (target.GetSize() != record_size || !valid(target, 0, record_size) ||
        !valid(source, source_offset, word_size) ||
        (flat[21] && !valid(count, count_offset, word_size)) || !runs.PrepareIndirectRecordKernel()) {
        return false;
    }

    const auto [source_buffer, source_at] =
        buffer_cache.ObtainBuffer(source.base_address + source_offset, word_size, false);
    const auto [count_buffer, count_at] = flat[21]
        ? buffer_cache.ObtainBuffer(count.base_address + count_offset, word_size, false)
        : std::pair{source_buffer, u64{0}};
    VideoCore::BufferCache::SetCurrentWriteTag(cs.pgm_hash);
    const auto [target_buffer, target_at] =
        buffer_cache.ObtainBuffer(target.base_address, record_size, true, cs.buffers[2].is_formatted);
    VideoCore::BufferCache::SetCurrentWriteTag(0);
    constexpr u64 max_offset = (u64{std::numeric_limits<u32>::max()} - 5) * word_size;
    const auto usable = [&](const VideoCore::Buffer* buffer, u64 offset, u64 size) {
        return buffer && offset % word_size == 0 && offset <= max_offset &&
               offset <= buffer->SizeBytes() && size <= buffer->SizeBytes() - offset;
    };
    if (!usable(source_buffer, source_at, word_size) || !usable(count_buffer, count_at, word_size) ||
        !usable(target_buffer, target_at, record_size)) {
        return false;
    }
    texture_cache.InvalidateMemoryFromGPU(target.base_address, record_size, cs.pgm_hash);
    scheduler.EndRendering();
    bound_buffers.emplace_back(source_buffer, source_at, word_size, false, Metal::ReadStage::Late,
                               draw_encoders);
    if (flat[21]) {
        bound_buffers.emplace_back(count_buffer, count_at, word_size, false, Metal::ReadStage::Late,
                                   draw_encoders);
    }
    bound_buffers.emplace_back(target_buffer, target_at, record_size, true, Metal::ReadStage::Late,
                               draw_encoders);
    OrderAccesses();

    const Metal::Draw::IndirectRecord record{u32(source_at / word_size), u32(count_at / word_size),
                                           u32(target_at / word_size), flat[20], flat[21]};
    const std::array<void*, 3> buffers{source_buffer->Ref().buffer, count_buffer->Ref().buffer,
                                       target_buffer->Ref().buffer};
    scheduler.RecordDraw([runs = &runs, buffers, record](Metal::Encoder& e) {
        const bool queued = runs->QueueIndirectRecord(e, buffers, record);
        ASSERT_MSG(queued, "Prepared indirect record could not be queued");
    }, true);
    static thread_local u64 records{};
    if (++records == 1 || records % 8192 == 0) {
        std::printf("SotC narrow indirect records: %llu\n", static_cast<unsigned long long>(records));
    }
    return true;
}

void Rasterizer::DispatchRecord(const ComputePipeline* pipeline) {
    if (SotcStageProfile::Enabled()) {
        ++SotcStageProfile::stage_b.dispatches;
    }
    FrameCapture::Poll();
    gbuffer_draw = false;

    scheduler.PopPendingOperations();

    const auto& cs_program = CsRegs();
    if ((cs_program.dim_x == 0 || cs_program.dim_y == 0 || cs_program.dim_z == 0) &&
        !FrameCapture::Active()) {
        return;
    }

    const auto& cs = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs.pgm_hash == 0xa0adab44) {
        CaptureMaterialOverlap(nullptr, cs.pgm_hash);
    }
    // After the resource binding: its transfers (image uploads, downloads) mark themselves.
    const auto mark = [&] {
        if (auto* profiler = GpuProfiler::Get()) {
            profiler->Mark(cs.pgm_hash ^ 0xD15Aull, [&] {
                return fmt::format("dispatch cs {:016x} ({}x{}x{} groups)", cs.pgm_hash,
                                   cs_program.dim_x, cs_program.dim_y, cs_program.dim_z);
            });
        }
    };
    if (upscaler->Enabled()) {
        upscaler->OnDispatch(cs.pgm_hash);
    }
    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_hle);
        if (ExecuteShaderHLE(cs, Regs(), cs_program, *this)) {
            if (SotcStageProfile::Enabled()) {
                ++SotcStageProfile::stage_b.dispatches_hle;
            }
            return;
        }
    }

    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_prep_state);
        SetDrawEncoders(*pipeline);
        if (!IsSotcReadbackProducer(cs.pgm_hash)) {
            FlushPendingReadbackWork();
        }
    }
    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_narrow);
        if (TryRecordNarrowIndirect(cs, cs_program)) {
            if (SotcStageProfile::Enabled()) {
                ++SotcStageProfile::stage_b.dispatches_narrow;
            }
            DebugState.IncDispatch();
            ResetBindings();
            runtime.GetStagingPool().DrainAllocationBurst();
            scheduler.KickRecording();
            return;
        }
    }
    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_bind_res);
        if (!BindResources(pipeline)) {
            return;
        }
    }

    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_sched_begin_rend);
        scheduler.EndRendering();
    }
    mark();

    const u32 dim_x = cs_program.dim_x, dim_y = cs_program.dim_y, dim_z = cs_program.dim_z;
    if (FrameCapture::Active()) {
        FrameCapture::Dispatch(cs.pgm_hash, dim_x, dim_y, dim_z);
    }
    // An empty grid is a no-op (as in Vulkan); Metal's validation rejects it.
    if (dim_x != 0 && dim_y != 0 && dim_z != 0) {
        const Metal::Size3 groups{dim_x, dim_y, dim_z};
        static const char* capture_dir = std::getenv("SOTC_SCENE_CAPTURE_DIR");
        void* taa_output = nullptr;
        if (cs.pgm_hash == 0xa402ddac && cs.images.size() == 7 && image_infos.size() == 7 &&
            image_infos[6].texture &&
            Metal::TextureExtent2D(image_infos[6].texture) == std::array<u32, 2>{1920, 1080} &&
            SotcTaaCapturePending()) {
            sotc_taa_sampled = true;
            NoteSotcMemory(device, "taa", buffer_cache, texture_cache, runtime);
            taa_output = image_infos[6].texture;
            const auto flat = cs.FlatUserData();
            std::printf("Scene capture: TAA tick=%llu groups=%u,%u,%u history_word=%08x\n",
                        static_cast<unsigned long long>(scheduler.CurrentTick()), dim_x, dim_y, dim_z,
                        flat.size() > 42 ? flat[42] : 0);
            std::printf("Scene capture: TAA history_override=%d\n", sotc_taa_history_overridden);
            if (const auto* module = pipeline->Module()) {
                const auto spirv = module->Spirv();
                const auto path = fmt::format("{}/taa-live.spv", capture_dir);
                if (auto* file = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(spirv.data(), sizeof(u32), spirv.size(), file);
                    std::fclose(file);
                }
            }
            for (u32 slot = 0; slot < cs.images.size(); ++slot) {
                const auto sharp = cs.images[slot].GetSharp(cs);
                void* texture = image_infos[slot].texture;
                const u32 format = texture ? Metal::TexturePixelFormat(texture) : 0;
                const auto extent = texture ? Metal::TextureExtent2D(texture) : std::array<u32, 2>{};
                std::printf("Scene capture: TAA slot=%u address=%#llx extent=%ux%u metal_fmt=%u "
                            "guest_fmt=%u number_fmt=%u written=%d\n",
                            slot, static_cast<unsigned long long>(sharp.Address()), extent[0], extent[1],
                            format, u32(sharp.GetDataFmt()), u32(sharp.GetNumberFmt()), cs.images[slot].is_written);
                if (slot < 6 && texture && texture != taa_output && sharp.Address() &&
                    sharp.GetType() == AmdGpu::ImageType::Color2D && sharp.base_level == 0 &&
                    format < 250) {
                    DumpSotcPostPatch(device, scheduler, texture, capture_dir,
                                      fmt::format("taa-input{}", slot));
                }
            }
        }
        {
            SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_order_rec);
            OrderAccesses();
            const Metal::Draw::Resources resources = RecordResources(false);
        static const bool batch_indirect_records = [] {
            const char* value = std::getenv("SOTC_BATCH_INDIRECT_RECORDS");
            return value && std::string_view(value) == "1";
        }();
        Metal::Draw::IndirectRecord record{};
        std::array<void*, 3> record_buffers{};
        bool batch_record = false;
        const auto* profiler = GpuProfiler::Get();
        if (batch_indirect_records && cs.pgm_hash == 0xc54081d1 && device.HazardTracking() &&
            !FrameCapture::Active() && (!profiler || profiler->NaturalRenderPasses()) &&
            dim_x == 1 && dim_y == 1 &&
            dim_z == 1 && bound_buffers.size() == 3 && read_ranges.empty() &&
            bound_images.empty()) {
            const auto flat = cs.FlatUserData();
            const auto& count = bound_buffers[0];
            const auto& source = bound_buffers[1];
            const auto& target = bound_buffers[2];
            const u64 source_delta = flat.size() > 33 ? u32(flat[18] * 4u) : 0;
            const u64 count_delta = flat.size() > 33 ? u32(flat[19] * 4u) : 0;
            const auto fits = [](const BoundBuffer& bound, u64 delta, u64 bytes) {
                return (bound.offset % 4) == 0 && delta <= bound.size &&
                       bytes <= bound.size - delta &&
                       (bound.offset + delta) / 4 <= std::numeric_limits<u32>::max() - 5;
            };
            if (flat.size() > 33 && flat[33] == 5 && !count.is_written && !source.is_written &&
                target.is_written && fits(source, source_delta, 4) && (!flat[21] || fits(count, count_delta, 4)) &&
                target.size == 20 && fits(target, 0, 20)) {
                record = {u32((source.offset + source_delta) / 4),
                          flat[21] ? u32((count.offset + count_delta) / 4) : 0,
                          u32(target.offset / 4), flat[20], flat[21]};
                record_buffers = {source.buffer->Ref().buffer, count.buffer->Ref().buffer,
                                  target.buffer->Ref().buffer};
                batch_record = true;
            }
        }
        // Dispatches always wait for their pipeline: skipping one could leave its results
        // missing for later frames (a failed one is skipped and counted).
        const u64 trace_shader = PassLabels() && BbPassLog::Enabled() ? cs.pgm_hash : 0;
        auto dispatch = [=, runs = &scheduler.GetDrawRuns()](Metal::Encoder& e) {
            if (trace_shader) e.SetComputeTraceShader(trace_shader);
            runs->Dispatch(e, ComputeView(*pipeline), resources.bound, resources.push, groups);
            if (trace_shader) e.SetComputeTraceShader(0);
        };
        if (EarlyReadbackFlushEnabled() && IsSotcReadbackProducer(cs.pgm_hash)) {
            pending_readback_tick.store(scheduler.CurrentTick(), std::memory_order_release);
        }
        if (batch_record) {
            scheduler.RecordDraw(
                [=, runs = &scheduler.GetDrawRuns()](Metal::Encoder& e) {
                    if (!runs->QueueIndirectRecord(e, record_buffers, record)) {
                        dispatch(e);
                    }
                },
                true);
        } else {
            scheduler.RecordDraw(std::move(dispatch), false);
        }
        } // end cycles_order_rec
        if (cs.pgm_hash == 0xa3f16e0cULL) {
            FlushPendingReadbackWork();
        }
        if (taa_output) {
            DumpSotcPostPatch(device, scheduler, taa_output, capture_dir, "taa-output");
        }
    }
    DebugState.IncDispatch();

    ResetBindings();
    runtime.GetStagingPool().DrainAllocationBurst();
    scheduler.KickRecording();
}

void Rasterizer::DispatchIndirect(VAddr address, u32 offset, u32 size) {
    RENDERER_TRACE;
    // bbport: handed to the recording thread like direct dispatches.
    const bool pipelined = UseDrawPipe() && !BbToggle::Disabled(BbToggle::PipelinedIndirectDraws);
    if (!pipelined) {
        DrainDrawPipe();
    }
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (!pipeline) {
        return;
    }
    if (pipelined) {
        const IndirectDraw indirect = {address + offset, 0, size, 1};
        PostDraw(pipeline, nullptr, false, 0, &CsRegs(), &indirect);
        return;
    }
    DispatchIndirectRecord(pipeline, address + offset, size);
}

void Rasterizer::DispatchIndirectRecord(const ComputePipeline* pipeline, VAddr address,
                                        u32 size) {
    if (SotcStageProfile::Enabled()) {
        ++SotcStageProfile::stage_b.dispatches_indirect;
    }
    scheduler.PopPendingOperations();
    const u32 offset = 0;

    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_prep_state);
        FlushPendingReadbackWork();
        SetDrawEncoders(*pipeline);
    }
    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_bind_res);
        if (!BindResources(pipeline)) {
            return;
        }
    }

    // bbport: dispatchThreadgroupsWithIndirectBuffer's offset is 32-bit too (copied past 4 GiB).
    const u64 obt_s = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
    const auto [buffer, base] = buffer_cache.ObtainDrawArgumentBuffer(address + offset, size);
    NoteRead(buffer, base, size, Metal::ReadStage::Late);
    if (SotcStageProfile::Enabled()) {
        SotcStageProfile::stage_b.cycles_indirect_obtain += bbport::CpuCycles() - obt_s;
    }

    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_sched_begin_rend);
        scheduler.EndRendering();
    }

    // The group counts are an argument of the dispatch (hazard-tracked by Metal).
    const Metal::BufferRef args = buffer->Ref(base);
    {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_order_rec);
        OrderAccesses();
        const Metal::Draw::Resources resources = RecordResources(false);
        scheduler.RecordDraw(
            [=, runs = &scheduler.GetDrawRuns()](Metal::Encoder& e) {
                runs->DispatchIndirect(e, ComputeView(*pipeline), resources.bound, resources.push,
                                       args); // see DispatchRecord
            },
            false);
    }
    DebugState.IncDispatch();

    ResetBindings();
    runtime.GetStagingPool().DrainAllocationBurst();
    scheduler.KickRecording();
}

u64 Rasterizer::Flush() {
    DrainDrawPipe();
    const u64 current_tick = scheduler.CurrentTick();
    scheduler.Flush();
    return current_tick;
}

void Rasterizer::Finish() {
    DrainDrawPipe();
    scheduler.Finish();
}

void Rasterizer::OnSubmit() {
    DrainDrawPipe();
    if (fault_process_pending) {
        fault_process_pending = false;
        buffer_cache.ProcessFaultBuffer();
    }
    texture_cache.ProcessDownloadImages();
    texture_cache.RunGarbageCollector();
    runtime.TickFrame();

    static const bool memory_probe = std::getenv("SOTC_PROBE_MEMORY") != nullptr;
    if (memory_probe) {
        using Clock = std::chrono::steady_clock;
        static thread_local auto last_sample = Clock::time_point{};
        const auto now = Clock::now();
        if (now - last_sample >= std::chrono::milliseconds(500)) {
            last_sample = now;
            NoteSotcMemory(device, "submit", buffer_cache, texture_cache, runtime);
        }
    }
}

const PreparedStage* Rasterizer::FindPreparedStage(const Shader::Info& stage) const {
    // Sharps a draw-preparation worker read from the same flattened user data.
    if (!bind_prepared || BbToggle::Disabled(BbToggle::PreparedResources)) {
        return nullptr;
    }
    for (u32 i = 0; i < bind_prepared->num_stages; ++i) {
        const auto& candidate = bind_prepared->stages[i];
        if (&candidate.program->info == &stage &&
            candidate.num_images == stage.images.size() &&
            candidate.num_samplers == stage.samplers.size() &&
            candidate.num_buffers == stage.buffers.size()) {
            return &candidate;
        }
    }
    return nullptr;
}

bool Rasterizer::BindHelperWanted() {
    // A spinning helper pays off only with cores to spare (the recording thread spins too).
    const char* env = std::getenv("BB_TEXTURE_HELPER");
    if (env && env[0]) {
        return env[0] == '1';
    }
    // Measured neutral on 16 threads (docs/parallel_gpu.md): opt-in.
    return false;
}

bool Rasterizer::HelperEligible(const Pipeline* pipeline) const {
    if (pipeline->IsCompute() || !bind_helper.Available() || FrameCapture::Active() ||
        BbToggle::Disabled(BbToggle::TextureBindHelper) ||
        BbToggle::Disabled(BbToggle::TextureBindingMemo) ||
        BbToggle::Disabled(BbToggle::UpdateImageFastPath)) {
        return false;
    }
    for (const auto* stage : pipeline->GetStages()) {
        if (!stage) {
            continue;
        }
        // Mip arrays make the descriptor layout depend on the T#s.
        for (const auto& image : stage->images) {
            if (image.mip_fallback_mode != Shader::MipStorageFallbackMode::None) {
                return false;
            }
        }
        // Storage writes invalidate cached images from the buffer side.
        for (const auto& buffer : stage->buffers) {
            if (!buffer.IsSpecial() && buffer.is_written) {
                return false;
            }
        }
    }
    return true;
}

bool Rasterizer::TexturesBindableOnHelper(const Shader::Info& stage,
                                          const PreparedStage* prepared) {
    const u64 generation = texture_cache.RegistryGeneration();
    for (u32 image_index = 0; image_index < stage.images.size(); ++image_index) {
        const auto& image_desc = stage.images[image_index];
        if (image_desc.is_written) {
            return false;
        }
        const auto tsharp =
            prepared ? prepared->image_sharps[image_index] : image_desc.GetSharp(stage);
        const auto data_fmt = tsharp.GetDataFmt();
        const auto num_fmt = tsharp.GetNumberFmt();
        if (tsharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid ||
            !memory->IsValidGpuMapping(tsharp.Address(), 0) ||
            !IsKnownFormat(data_fmt, num_fmt)) {
            continue; // null descriptor
        }
        const auto& entry =
            prepared ? CachedImageDescEntry(tsharp, image_desc, prepared->image_hashes[image_index])
                     : CachedImageDescEntry(tsharp, image_desc);
        const bool memo_valid =
            entry.found_generation == generation ||
            (entry.found_exact && entry.found_id &&
             texture_cache.GetImage(entry.found_id).image_uid == entry.found_uid &&
             True(texture_cache.GetImage(entry.found_id).flags &
                  VideoCore::ImageFlagBits::Registered));
        if (!memo_valid) {
            return false;
        }
        VideoCore::ImageId image_id = entry.found_id;
        auto* image = &texture_cache.GetImage(image_id);
        if (const auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
            image_id = depth_image_id;
            image = &texture_cache.GetImage(image_id);
        }
        // bbport: a lazy usage upgrade (Runtime::UpgradeUsage) runs on the GPU thread.
        if (image->NeededUsage(entry.desc.view_info) != 0) {
            return false;
        }
        if (image->binding.needs_rebind || !texture_cache.IsUpToDate(image_id) ||
            scene_targets->Tracks(image->image_uid) ||
            (upscaler->Enabled() && upscaler->RedirectsSampled(image_id))) {
            return false;
        }
    }
    return true;
}

void Rasterizer::RunTextureTask(void* context) {
    auto& self = *static_cast<Rasterizer*>(context);
    auto& task = self.texture_task;
    for (u32 i = 0; i < task.count; ++i) {
        auto& stage = task.stages[i];
        if (!self.TexturesBindableOnHelper(*stage.info, stage.prepared)) {
            return;
        }
        auto binding = stage.binding;
        self.BindTextures(*stage.info, stage.prepared, binding, true);
        task.completed = i + 1;
    }
}

void Rasterizer::JoinBindHelper(void* context) {
    if (!BindHelper::OnHelper()) {
        static_cast<Rasterizer*>(context)->bind_helper.Join();
    }
}

bool Rasterizer::BindResources(const Pipeline* pipeline) {
    pipeline_is_compute = pipeline->IsCompute();
    if (IsComputeImageCopy(pipeline) || IsComputeMetaClear(pipeline) ||
        IsComputeImageClear(pipeline)) {
        return false;
    }
    // bbport: a stage that reaches memory by address needs the page table and the fault buffer,
    // which exist only with BB_DIRECT_MEMORY_ACCESS=1. Shaders compiled without it never do, and
    // a cache entry compiled with it is rejected at load (LoadShaderMeta): this is a backstop.
    // Skipped, not bound to the zero stand-in (both descriptors would be written).
    if (!buffer_cache.GetBdaPageTableBuffer()) {
        for (const auto* stage : pipeline->GetStages()) {
            if (stage && stage->uses_dma) {
                static std::atomic<bool> reported{false};
                if (!reported.exchange(true)) {
                    LOG_ERROR(Render, "Shader {:#x} reaches memory by address without "
                                      "BB_DIRECT_MEMORY_ACCESS: its draws and dispatches are skipped",
                              stage->pgm_hash);
                }
                return false;
            }
        }
    }

    bound.clear();
    image_infos.clear();
    // bbport: G-buffer passes sample material textures for a scene rendered below the output
    // size; the temporal upscaler restores the detail of the output's mip level (FSR guide:
    // log2(render / output)). Shadows, post-processing and UI keep the guest's bias.
    sampler_lod_bias = 0.0f;
    if (!pipeline->IsCompute() && !BbToggle::Disabled(BbToggle::SceneMipBias) &&
        std::popcount(static_cast<const GraphicsPipeline*>(pipeline)->GetGraphicsKey().mrt_mask &
                      0xff) >= 5) {
        sampler_lod_bias = upscaler->SceneMipBias();
        static float reported = 0.0f;
        if (sampler_lod_bias != reported) {
            reported = sampler_lod_bias;
            std::printf("Upscaler: scene texture LOD bias %.2f\n", sampler_lod_bias);
        }
    }

    bool uses_dma = false;

    static const bool stats = std::getenv("BB_FRAME_STATS") != nullptr;
    if (stats && ((helper_full + helper_partial + helper_serial) & 1023) == 0) {
        static auto window = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - window >= std::chrono::seconds(5)) {
            window = now;
            const double forks = std::max<double>(1, helper_full + helper_partial);
            std::printf("Texture helper: %llu binds in parallel, %llu partly, %llu serial; "
                        "per fork %.0f cycles helper task, %.0f cycles GPU thread wait\n",
                        static_cast<unsigned long long>(helper_full),
                        static_cast<unsigned long long>(helper_partial),
                        static_cast<unsigned long long>(helper_serial),
                        bind_helper.task_cycles.exchange(0) / forks,
                        bind_helper.wait_cycles / forks);
            bind_helper.wait_cycles = 0;
            helper_full = helper_partial = helper_serial = 0;
        }
    }

    // Bind resource buffers and textures.
    Shader::Backend::Bindings binding{};
    push_data = MakeUserData(Regs());
    if (!HelperEligible(pipeline)) {
        ++helper_serial;
        for (const auto* stage : pipeline->GetStages()) {
            if (!stage) {
                continue;
            }
            stage->PushUd(binding, push_data);
            const PreparedStage* prepared = FindPreparedStage(*stage);
            {
                SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_bind_bufs);
                BindBuffers(*stage, prepared, binding, push_data);
            }
            {
                SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_bind_texs);
                BindTextures(*stage, prepared, binding);
            }
            uses_dma |= stage->uses_dma;
        }
    } else {
        // bbport: textures on the helper, buffers here. Without mip arrays every stage's
        // bindings are [buffers][images][samplers], one each, so both sides know their binding
        // numbers up front, and `bound` is sized before the helper starts (neither side grows
        // it).
        struct BufferStage {
            const Shader::Info* info;
            const PreparedStage* prepared;
            Shader::Backend::Bindings binding;
        };
        std::array<BufferStage, Shader::MaxStageTypes> buffer_stages;
        auto& task = texture_task;
        task.count = 0;
        task.completed = 0;
        task.accesses.clear();
        for (const auto* stage : pipeline->GetStages()) {
            if (!stage) {
                continue;
            }
            const u32 num_buffers = static_cast<u32>(stage->buffers.size());
            const u32 num_descriptors =
                num_buffers + static_cast<u32>(stage->images.size() + stage->samplers.size());
            stage->PushUd(binding, push_data);
            const PreparedStage* prepared = FindPreparedStage(*stage);
            buffer_stages[task.count] = {stage, prepared, binding};
            auto texture_binding = binding;
            texture_binding.buffer += num_buffers;
            texture_binding.unified += num_buffers;
            task.stages[task.count] = {stage, prepared, texture_binding};
            ++task.count;
            binding.buffer += num_buffers;
            binding.unified += num_descriptors;
            uses_dma |= stage->uses_dma;
        }
        bound.resize(binding.unified);
        bind_helper.Fork(&RunTextureTask, this);
        {
            SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_bind_bufs);
            for (u32 i = 0; i < task.count; ++i) {
                auto& stage = buffer_stages[i];
                BindBuffers(*stage.info, stage.prepared, stage.binding, push_data);
            }
        }
        if (draw_inputs.pending && !BbToggle::Disabled(BbToggle::EarlyDrawInputs)) {
            SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_resolve_vi);
            ResolveVertexBuffers(draw_inputs.pipeline, draw_inputs.prepared);
            if (draw_inputs.is_indexed) {
                ResolveIndexBuffer(draw_inputs.index_offset);
            }
            draw_inputs.resolved = true;
        }
        {
            SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_helper_join);
            bind_helper.Join();
            // The images the helper bound, accessed here (the runtime is not thread-safe).
            for (const auto& access : task.accesses) {
                runtime.AccessImage(access.image, access.write);
            }
            task.accesses.clear();
        }
        ++(task.completed == task.count ? helper_full
                                        : task.completed ? helper_partial : helper_serial);
        // Stages the helper left (an image needing work that records commands).
        if (task.completed < task.count) {
            SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_bind_texs);
            for (u32 i = task.completed; i < task.count; ++i) {
                auto& stage = task.stages[i];
                BindTextures(*stage.info, stage.prepared, stage.binding);
            }
        }
    }

    if (uses_dma) {
        SotcStageProfile::Scope prof(SotcStageProfile::stage_b.cycles_sync_dma);
        buffer_cache.SynchronizeDmaBuffers();
        fault_process_pending = true;
    }

    return true;
}

Metal::Draw::Bound& Rasterizer::BoundAt(u32 binding) {
    if (binding >= bound.size()) {
        ASSERT_MSG(!BindHelper::OnHelper(), "The texture binding helper grew the binding table");
        bound.resize(binding + 1);
    }
    return bound[binding];
}

void Rasterizer::AccessBoundImage(VideoCore::Image& image, bool write, bool on_helper) {
    if (on_helper) {
        texture_task.accesses.push_back({&image, write});
    } else {
        runtime.AccessImage(&image, write);
    }
}

Metal::Draw::Resources Rasterizer::RecordResources(bool indexed) {
    const std::span<const Metal::Draw::Bound> bound_span{bound};
    const std::span<const u8> push{reinterpret_cast<const u8*>(&push_data), sizeof(push_data)};
    const std::span<const Metal::Draw::VertexStream> streams =
        pipeline_is_compute ? std::span<const Metal::Draw::VertexStream>{}
                            : std::span<const Metal::Draw::VertexStream>{
                                  vertex_binds.streams.data(), vertex_binds.streams.size()};
    // One reservation for the three copies and the command, so that they share a chunk (each
    // RecordData call keeps room for the command after its copy).
    scheduler.ReserveRecordData(bound_span.size_bytes() + push.size_bytes() +
                                streams.size_bytes() + 3 * 64 + 2 * 1024);
    Metal::Draw::Resources resources{
        .bound = scheduler.RecordData(bound_span),
        .push = scheduler.RecordData(push),
        .streams = scheduler.RecordData(streams),
    };
    if (indexed) {
        resources.indices = index_bind.buffer;
        resources.index_type = index_bind.type;
    }
    return resources;
}

void Rasterizer::ResolveVertexBuffers(const GraphicsPipeline* pipeline,
                                      const PreparedDraw* prepared) {
    const auto& regs = Regs();
    auto& streams = vertex_binds.streams;
    streams.clear();
    VertexInputs<VertexAttribute> attributes;
    VertexInputs<AmdGpu::Buffer> guest_buffers;
    // Inputs a draw-preparation worker read from the same registers and (verified) user data.
    // The attribute formats and step rates belong to the pipeline (its key): only the streams
    // are per draw.
    const auto& fetch = pipeline->GetFetchShader();
    const PreparedVertexInputs* ready =
        prepared && prepared->vertex.valid && fetch &&
                fetch->attributes.size() == prepared->vertex.count && !FrameCapture::Active() &&
                !BbToggle::Disabled(BbToggle::PreparedResources) &&
                !BbToggle::Disabled(BbToggle::PreparedVertexInputs)
            ? &prepared->vertex
            : nullptr;
    if (ready) {
        guest_buffers.assign(ready->buffers, ready->buffers + ready->count);
    } else {
        pipeline->GetVertexInputs(attributes, guest_buffers, regs.vgt_instance_step_rate_0,
                                  regs.vgt_instance_step_rate_1);
    }

    if (guest_buffers.empty()) {
        // If there are no streams, there is nothing further to do.
        return;
    }
    if (motion_draw) {
        // Include every stream: identical position buffers can be paired with different
        // skinning/instance data. Index topology and base offsets are matched separately.
        motion_geometry = ready ? ready->buffers_hash
                                : XXH3_64bits(guest_buffers.data(),
                                              guest_buffers.size() * sizeof(AmdGpu::Buffer));
    }
    // Object motion research: vertex streams of G-buffer draws.
    if (FrameCapture::Active() && gbuffer_draw) {
        for (const auto& vb : guest_buffers) {
            char note[128];
            std::snprintf(note, sizeof(note), "\n  gb vb at %#llx size %u stride %u",
                          (unsigned long long)vb.base_address, u32(vb.GetSize()),
                          u32(vb.GetStride()));
            FrameCapture::Note(note);
        }
    }

    struct BufferRange {
        VAddr base_address;
        VAddr end_address;
        const VideoCore::Buffer* buffer;
        u64 offset;

        [[nodiscard]] size_t GetSize() const {
            return end_address - base_address;
        }
    };

    // Build list of ranges covering the requested buffers
    VertexInputs<BufferRange> ranges{};
    VertexInputs<BufferRange> ranges_merged{};
    if (ready) {
        for (u32 i = 0; i < ready->num_ranges; ++i) {
            ranges_merged.emplace_back(ready->ranges[i].base, ready->ranges[i].end);
        }
    } else {
        for (const auto& buffer : guest_buffers) {
            if (buffer.base_address != 0 && buffer.GetSize() > 0) {
                ranges.emplace_back(buffer.base_address, buffer.base_address + buffer.GetSize());
            }
        }
    }

    // Merge connecting ranges together
    if (!ranges.empty()) {
        std::ranges::sort(ranges, [](const BufferRange& lhv, const BufferRange& rhv) {
            return lhv.base_address < rhv.base_address;
        });
        ranges_merged.emplace_back(ranges[0]);
        for (auto range : ranges) {
            auto& prev_range = ranges_merged.back();
            if (prev_range.end_address < range.base_address) {
                ranges_merged.emplace_back(range);
            } else {
                prev_range.end_address = std::max(prev_range.end_address, range.end_address);
            }
        }
    }

    // Map buffers for merged ranges
    for (auto& range : ranges_merged) {
        const u64 size = memory->ClampRangeSize(range.base_address, range.GetSize());
        std::tie(range.buffer, range.offset) =
            buffer_cache.ObtainBuffer(range.base_address, size, false);
        NoteRead(range.buffer, range.offset, size);
        if (FrameCapture::Tracing()) {
            FrameCapture::Trace(fmt::format("V {:#x} {}", range.base_address, size));
        }
    }

    // The streams, by attribute location (fetch shader order, like guest_buffers). A V# without
    // memory leaves its location empty: the draw helper binds its null stand-in there.
    u32 stream_with_memory = 0;
    for (u32 i = 0; i < guest_buffers.size(); ++i) {
        const auto& buffer = guest_buffers[i];
        const bool has_memory = buffer.base_address != 0 && buffer.GetSize() > 0;
        const auto host_buffer_info =
            !has_memory ? ranges_merged.end()
            : ready     ? ranges_merged.begin() + ready->range_index[stream_with_memory++]
                        : std::ranges::find_if(ranges_merged, [&](const BufferRange& range) {
                              return buffer.base_address >= range.base_address &&
                                     buffer.base_address < range.end_address;
                          });
        const u32 location = fetch->attributes[i].semantic;
        if (location >= streams.capacity()) {
            static std::once_flag logged;
            std::call_once(logged, [location] {
                LOG_ERROR(Render, "Vertex attribute location {} has no vertex buffer slot",
                          location);
            });
            continue;
        }
        if (streams.size() <= location) {
            streams.resize(location + 1);
        }
        if (!has_memory) {
            continue;
        }
        ASSERT(host_buffer_info != ranges_merged.cend());
        streams[location] = {
            .buffer = host_buffer_info->buffer->Ref(host_buffer_info->offset + buffer.base_address -
                                                    host_buffer_info->base_address),
            .stride = buffer.GetStride(),
        };
    }
}

void Rasterizer::ResolveIndexBuffer(u32 index_offset) {
    const auto& regs = Regs();

    // Figure out index type and size.
    const bool is_index16 = regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16;
    const u32 index_size = is_index16 ? sizeof(u16) : sizeof(u32);
    const VAddr index_address =
        regs.index_base_address.Address<VAddr>() + index_offset * index_size;

    // Bind index buffer.
    const u32 index_buffer_size = regs.num_indices * index_size;
    const auto [buffer, offset] =
        buffer_cache.ObtainIndexBuffer(index_address, index_buffer_size);
    NoteRead(buffer, offset, index_buffer_size);
    if (FrameCapture::Tracing()) {
        FrameCapture::Trace(fmt::format("I {:#x} {}", index_address, index_buffer_size));
    }
    index_bind = {buffer->Ref(offset), is_index16 ? Metal::IndexType::U16 : Metal::IndexType::U32};
}

void Rasterizer::ResetBindings() {
    for (auto& image_id : bound_images) {
        texture_cache.GetImage(image_id).binding = {};
    }
    for (const auto [buffer, offset, size, is_written, read_stage, encoders] : bound_buffers) {
        runtime.AccessBuffer(buffer, offset, size, is_written, encoders, read_stage);
    }
    for (const auto [buffer, offset, size, is_written, read_stage, encoders] : read_ranges) {
        runtime.AccessBuffer(buffer, offset, size, is_written, encoders, read_stage);
    }
    bound_images.clear();
    bound_buffers.clear();
    read_ranges.clear();
}

void Rasterizer::NoteRead(const VideoCore::Buffer* buffer, u64 offset, u64 size,
                          Metal::ReadStage stage) {
    read_ranges.push_back({buffer, offset, size, false, stage, draw_encoders});
}

void Rasterizer::SetDrawEncoders(const Pipeline& pipeline, bool indirect) {
    if (pipeline.IsCompute()) {
        draw_encoders = Metal::EncoderCompute;
        return;
    }
    const auto stages = pipeline.GetStages();
    const bool kernels = stages[u32(Shader::SwStage::TessellationControl)] != nullptr ||
                         stages[u32(Shader::SwStage::Geometry)] != nullptr;
    draw_encoders = Metal::EncoderRender | (kernels || indirect ? Metal::EncoderCompute : 0);
}

void Rasterizer::OrderAccesses() {
    // bbport: a command of the pass that touches the ranges of copies deferred to its end
    // (vk_shader_hle.h) has them run first: the pass ends there and reopens.
    if (scheduler.IsRendering()) {
        bool conflict = false;
        for (const auto& b : bound_buffers) {
            conflict = conflict || DeferredCopiesConflict(b.buffer, b.offset, b.size, b.is_written);
        }
        for (const auto& r : read_ranges) {
            conflict = conflict || DeferredCopiesConflict(r.buffer, r.offset, r.size, false);
        }
        if (conflict) {
            BbStats::deferred_copy_conflicts.fetch_add(1, std::memory_order_relaxed);
            scheduler.EndRendering();
            scheduler.ResumeRendering();
        }
    }
    // Checked now, right before the command is recorded: the uploads and copies recorded while
    // its resources were bound are among the accesses it is checked against.
    Metal::OrderRequest need;
    for (const auto& b : bound_buffers) {
        need |= runtime.IsBufferAccessed(b.buffer, b.offset, b.size, b.is_written);
    }
    for (const auto& r : read_ranges) {
        need |= runtime.IsBufferAccessed(r.buffer, r.offset, r.size);
    }
    runtime.FlushBarriers(need);
}

bool Rasterizer::IsComputeMetaClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Most of the time when a metadata is updated with a shader it gets cleared. It means
    // we can skip the whole dispatch and update the tracked state instead. Also, it is not
    // intended to be consumed and in such rare cases (e.g. HTile introspection, CRAA) we
    // will need its full emulation anyways.
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);

    // Assume if a shader reads metadata, it is a copy shader.
    for (const auto& desc : info.buffers) {
        const VAddr address = desc.GetSharp(info).base_address;
        if (!desc.IsSpecial() && !desc.is_written && texture_cache.IsMeta(address)) {
            return false;
        }
    }

    // Metadata surfaces are tiled and thus need address calculation to be written properly.
    // If a shader wants to encode HTILE, for example, from a depth image it will have to compute
    // proper tile address from dispatch invocation id. This address calculation contains an xor
    // operation so use it as a heuristic for metadata writes that are probably not clears.
    if (!info.has_bitwise_xor) {
        // Assume if a shader writes metadata without address calculation, it is a clear shader.
        for (const auto& desc : info.buffers) {
            const VAddr address = desc.GetSharp(info).base_address;
            if (!desc.IsSpecial() && desc.is_written && texture_cache.ClearMeta(address)) {
                // Assume all slices were updates
                LOG_TRACE(Render_Vulkan, "Metadata update skipped");
                return true;
            }
        }
    }
    return false;
}

bool Rasterizer::IsComputeImageCopy(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Ensure shader only has 2 bound buffers
    const auto& cs_pgm = CsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs_pgm.num_thread_x.full != 64 || info.buffers.size() != 2 || !info.images.empty()) {
        return false;
    }

    // Those 2 buffers must both be formatted. One must be source and another destination.
    const auto& desc0 = info.buffers[0];
    const auto& desc1 = info.buffers[1];
    if (!desc0.is_formatted || !desc1.is_formatted || desc0.is_written == desc1.is_written) {
        return false;
    }

    // Buffers must have the same size and each thread of the dispatch must copy 1 dword of data
    const AmdGpu::Buffer buf0 = desc0.GetSharp(info);
    const AmdGpu::Buffer buf1 = desc1.GetSharp(info);
    if (buf0.GetSize() != buf1.GetSize() || cs_pgm.dim_x != (buf0.GetSize() / 256)) {
        return false;
    }

    // Find images the buffer alias
    const auto image0_id = texture_cache.FindImageFromRange(buf0.base_address, buf0.GetSize());
    if (!image0_id) {
        return false;
    }
    const auto image1_id =
        texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id) {
        return false;
    }

    // Image copy must be valid
    VideoCore::Image& image0 = texture_cache.GetImage(image0_id);
    VideoCore::Image& image1 = texture_cache.GetImage(image1_id);
    if (image0.info.guest_size != image1.info.guest_size ||
        image0.info.pitch != image1.info.pitch || image0.info.guest_size != buf0.GetSize() ||
        image0.info.num_bits != image1.info.num_bits) {
        return false;
    }

    // Perform image copy
    VideoCore::Image& src_image = desc0.is_written ? image1 : image0;
    VideoCore::Image& dst_image = desc0.is_written ? image0 : image1;
    runtime.CopyColorAndDepth(&src_image, &dst_image);
    return true;
}

bool Rasterizer::IsComputeImageClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Ensure shader only has 2 bound buffers
    const auto& cs_pgm = CsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs_pgm.num_thread_x.full != 64 || info.buffers.size() != 2 || !info.images.empty()) {
        return false;
    }

    // From those 2 buffers, first must hold the clear vector and second the image being cleared
    const auto& desc0 = info.buffers[0];
    const auto& desc1 = info.buffers[1];
    if (desc0.is_formatted || !desc1.is_formatted || desc0.is_written || !desc1.is_written) {
        return false;
    }

    // First buffer must have size of vec4 and second the size of a single layer
    const AmdGpu::Buffer buf0 = desc0.GetSharp(info);
    const AmdGpu::Buffer buf1 = desc1.GetSharp(info);
    const u32 buf1_bpp = AmdGpu::NumBitsPerBlock(buf1.GetDataFmt());
    if (buf0.GetSize() != 16 || (cs_pgm.dim_x * 128ULL * (buf1_bpp / 8)) != buf1.GetSize()) {
        return false;
    }

    // Find image the buffer alias
    const auto image1_id =
        texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id) {
        return false;
    }

    // Image clear must be valid
    VideoCore::Image& image1 = texture_cache.GetImage(image1_id);
    if (image1.info.guest_size != buf1.GetSize() || image1.info.num_bits != buf1_bpp ||
        image1.info.props.is_depth) {
        return false;
    }

    // Perform image clear
    const float* values = reinterpret_cast<float*>(buf0.base_address);
    const vk::ClearValue clear = {
        .color = {.float32 = std::array<float, 4>{values[0], values[1], values[2], values[3]}},
    };
    const VideoCore::SubresourceRange range = {
        .base =
            {
                .level = 0,
                .layer = 0,
            },
        .extent = image1.info.resources,
    };
    runtime.ClearImage(&image1, range, clear);
    return true;
}

void Rasterizer::BindBuffers(const Shader::Info& stage, const PreparedStage* prepared,
                             Shader::Backend::Bindings& binding, Shader::PushData& push_data) {
    VideoCore::BufferCache::SetCurrentWriteTag(stage.pgm_hash);
    const u64 alignment = device.GetLimits().storage_alignment;
    const u64 arena_gen = buffer_cache.ArenasGeneration();
    const u64 tex_gen = texture_cache.RegistryGeneration();
    const u32 count = static_cast<u32>(stage.buffers.size());
    static const bool buffer_set_memo = EmulatorSettingsImpl::Flag("SOTC_BUFFER_SET_MEMO", true);
    const bool single_memo_on = buffer_set_memo && !FrameCapture::Active() &&
                                !FrameCapture::Tracing() &&
                                !BbToggle::Disabled(BbToggle::TextureBindingMemo);
    static const bool sotc_window = std::getenv("SOTC_LIMIT_UNBOUNDED_READS") != nullptr;
    const Metal::ReadStage stage_of_read =
        stage.sw_stage == Shader::SwStage::Fragment || stage.sw_stage == Shader::SwStage::Compute
            ? Metal::ReadStage::Late
            : Metal::ReadStage::Vertex;

    const auto bind_dynamic_slot = [&](const Shader::BufferResource& desc, const RingBinding* ring,
                                       Metal::Draw::Bound& element) -> bool {
        if (ring) {
            // Copied by the GPU command thread into the constant ring (read-only).
            if (!desc.IsSpecial()) {
                if (ring->size == 864 && gbuffer_draw &&
                    memory->IsValidGpuMapping(ring->address, 0)) {
                    camera_motion->OnConstants(reinterpret_cast<const float*>(ring->address));
                }
                push_data.AddOffset(binding.buffer, 0);
            }
            const Metal::BufferRef ring_ref = constant_ring->Handle();
            element = {.buffer = {ring_ref.buffer, ring_ref.offset + ring->offset},
                       .size = ring->size};
            return true;
        }
        if (!desc.IsSpecial()) {
            return false;
        }
        if (desc.buffer_type == Shader::BufferType::GdsBuffer) {
            const auto* gds_buf = buffer_cache.GetGdsBuffer();
            element = {.buffer = gds_buf->Ref(), .size = gds_buf->SizeBytes()};
        } else if (desc.buffer_type == Shader::BufferType::Flatbuf) {
            auto& stream_buffer = buffer_cache.GetStreamBuffer();
            const u32 ubo_size = stage.FlatUserData().size() * sizeof(u32);
            if (FrameCapture::Active()) {
                FrameCapture::Buffer(stage.pgm_hash, binding.buffer, 0,
                                     stage.FlatUserData().data(), ubo_size);
            }
            const auto flat = stage.FlatUserData();
            static const bool no_taa_history = std::getenv("SOTC_PROBE_TAA_NO_HISTORY") != nullptr;
            u64 offset;
            if (no_taa_history && stage.pgm_hash == 0xa402ddac && flat.size() > 42 &&
                SotcTaaCapturePending()) {
                std::vector<u32> copy(flat.begin(), flat.end());
                copy[42] &= ~1u;
                offset = stream_buffer.Copy(copy.data(), ubo_size, alignment);
                sotc_taa_history_overridden = true;
            } else {
                offset = stream_buffer.Copy(flat.data(), ubo_size, alignment);
            }
            element = {.buffer = stream_buffer.Ref(offset), .size = ubo_size};
        } else if (desc.buffer_type == Shader::BufferType::ClipPlanes) {
            // Permutations compiled without enabled planes never read the buffer, so the
            // declared binding is satisfied with a null descriptor instead of a copy.
            if (Regs().clipper_control.user_clip_plane_enable == 0) {
                element = NullBufferBinding();
            } else {
                auto& stream_buffer = buffer_cache.GetStreamBuffer();
                std::array<float, AmdGpu::NUM_CLIP_PLANES * 4> planes{};
                for (u32 i = 0; i < AmdGpu::NUM_CLIP_PLANES; ++i) {
                    const auto& plane = Regs().clip_user_data[i];
                    planes[i * 4 + 0] = std::bit_cast<float>(plane.data_x);
                    planes[i * 4 + 1] = std::bit_cast<float>(plane.data_y);
                    planes[i * 4 + 2] = std::bit_cast<float>(plane.data_z);
                    planes[i * 4 + 3] = std::bit_cast<float>(plane.data_w);
                }
                const u32 ubo_size = static_cast<u32>(sizeof(planes));
                const u64 offset = stream_buffer.Copy(planes.data(), ubo_size, alignment);
                element = {.buffer = stream_buffer.Ref(offset), .size = ubo_size};
            }
        } else if (desc.buffer_type == Shader::BufferType::BdaPagetable) {
            const auto* bda_buffer = buffer_cache.GetBdaPageTableBuffer();
            if (FrameCapture::Tracing()) {
                FrameCapture::Trace(
                    fmt::format("M {} {:08x}", u32(stage.sw_stage), u32(stage.pgm_hash)));
            }
            // bbport: direct memory access (BB_DIRECT_MEMORY_ACCESS=1) reads any guest
            // memory by address: the whole arena and the page table, for the ordering.
            NoteRead(bda_buffer, 0, bda_buffer->SizeBytes(), stage_of_read);
            for (const auto& chunk : buffer_cache.GetChunks()) {
                NoteRead(chunk.buffer, 0, chunk.buffer->SizeBytes(), stage_of_read);
            }
            element = {.buffer = bda_buffer->Ref(), .size = bda_buffer->SizeBytes()};
        } else if (desc.buffer_type == Shader::BufferType::FaultBuffer) {
            const auto* fault_buffer = buffer_cache.GetFaultBuffer();
            element = {.buffer = fault_buffer->Ref(), .size = fault_buffer->SizeBytes()};
        } else if (desc.buffer_type == Shader::BufferType::SharedMemory) {
            auto& lds_buffer = buffer_cache.GetStreamBuffer();
            const auto& cs_program = CsRegs();
            const auto lds_size = cs_program.SharedMemSize() * cs_program.NumWorkgroups();
            const auto [data, offset] = lds_buffer.Map(lds_size, alignment);
            std::memset(data, 0, lds_size);
            lds_buffer.Commit();
            element = {.buffer = lds_buffer.Ref(offset), .size = lds_size};
        } else {
            UNREACHABLE_MSG("Unexpected buffer type {}", u32(desc.buffer_type));
        }
        return true;
    };

    const auto resolve_regular_slot = [&](const Shader::BufferResource& desc,
                                          const AmdGpu::Buffer& vsharp,
                                          Metal::Draw::Bound& element,
                                          BufferSetEntry* cache_out,
                                          const BufferSetEntry* clamped_hint) {
        if (vsharp.base_address == 0 || vsharp.GetSize() == 0) {
            element = NullBufferBinding();
            if (cache_out) {
                *cache_out = {.kind = BufferSetEntry::Kind::Null};
            }
            return;
        }
        SingleBufferEntry* single_slot = nullptr;
        u64 single_key = 0;
        if (single_memo_on && !desc.is_written) {
            u64 w0, w1;
            std::memcpy(&w0, &vsharp, sizeof(u64));
            std::memcpy(&w1, reinterpret_cast<const u8*>(&vsharp) + sizeof(u64), sizeof(u64));
            single_key = (w0 * 0x9E3779B97F4A7C15ULL) ^ (w1 * 0xFF51AFD7ED558CCDULL);
            if (desc.is_formatted) {
                single_key ^= 0x517cc1b727220a95ULL;
            }
            single_key |= 1ULL;
            single_slot = &single_buffer_memo[single_key % single_buffer_memo.size()];
            if (single_slot->key == single_key && single_slot->arena_generation == arena_gen &&
                single_slot->mapped_epoch == mapped_ranges_epoch &&
                single_slot->entry.kind == BufferSetEntry::Kind::Arena &&
                single_slot->entry.is_formatted == desc.is_formatted &&
                (!single_slot->entry.is_formatted ||
                 single_slot->entry.tex_generation == tex_gen) &&
                std::memcmp(&single_slot->vsharp, &vsharp, sizeof(AmdGpu::Buffer)) == 0) {
                const auto& entry = single_slot->entry;
                const u64 cur_epoch =
                    entry.mgr
                        ? VideoCore::BufferCache::RegionCpuDirtySubEpoch(entry.mgr,
                                                                         entry.base_address,
                                                                         entry.size)
                        : buffer_cache.RangeCpuDirtyEpoch(entry.base_address, entry.size);
                if (cur_epoch == entry.cpu_epoch) {
                    if (SotcStageProfile::Enabled()) {
                        ++SotcStageProfile::stage_b.bb_single_hits;
                    }
                    if (entry.is_camera_864 && gbuffer_draw &&
                        memory->IsValidGpuMapping(entry.base_address, 0)) {
                        camera_motion->OnConstants(
                            reinterpret_cast<const float*>(entry.base_address));
                    }
                    runtime.NoteSubmissionUse(entry.buffer, entry.offset, entry.size);
                    push_data.AddOffset(binding.buffer, entry.adjust);
                    element = {.buffer = entry.buffer->Ref(entry.offset_aligned),
                               .size = entry.size + entry.adjust};
                    bound_buffers.emplace_back(entry.buffer, entry.offset, entry.size, false,
                                               stage_of_read, draw_encoders);
                    if (cache_out) {
                        *cache_out = entry;
                    }
                    return;
                }
            }
            if (SotcStageProfile::Enabled()) {
                ++SotcStageProfile::stage_b.bb_single_misses;
            }
        } else if (SotcStageProfile::Enabled() && desc.is_written) {
            ++SotcStageProfile::stage_b.bb_written_slots;
        }
        const bool is_camera_864 = vsharp.GetSize() == 864;
        if (is_camera_864 && gbuffer_draw && memory->IsValidGpuMapping(vsharp.base_address, 0)) {
            camera_motion->OnConstants(reinterpret_cast<const float*>(vsharp.base_address));
        }
        u64 size;
        if (clamped_hint && !desc.is_written) {
            size = clamped_hint->size;
        } else {
            const u64 clamp_s = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
            size = memory->ClampRangeSize(vsharp.base_address, vsharp.GetSize());
            if (SotcStageProfile::Enabled()) {
                SotcStageProfile::stage_b.cycles_bb_clamp += bbport::CpuCycles() - clamp_s;
            }
            // The SotC port uses a 64 MiB read window for unbounded guest descriptors.
            // Writable ranges must stay complete, including their GPU-to-CPU tracking.
            if (sotc_window && !desc.is_written &&
                (vsharp.GetSize() >= 0xffff0000ULL || size > (256ULL << 20))) {
                size = std::min<u64>(size, 64ULL << 20);
            }
            if (size != vsharp.GetSize()) {
                LOG_DEBUG(Render, "Clamped size from {} to {} for stage {:#x}",
                          vsharp.GetSize(), size, stage.pgm_hash);
            }
        }
        if ((sotc_producer_trace || sotc_share_tables || sotc_live_model_arm) && desc.is_written) {
            NoteSotcProducer(vsharp.base_address, size, stage.pgm_hash, scheduler.CurrentTick(),
                             stage.sw_stage == Shader::SwStage::Compute ? "compute SSBO"
                                                                        : "graphics SSBO");
        }
        if (sotc_material_tail_target && desc.is_written) {
            TraceSotcMaterialWrite("buffer", vsharp.base_address, size, stage.pgm_hash,
                                   scheduler.CurrentTick());
        }
        const u64 obt_s = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
        const auto [buffer, offset] = buffer_cache.ObtainBuffer(
            vsharp.base_address, size, desc.is_written, desc.is_formatted);
        if (SotcStageProfile::Enabled()) {
            SotcStageProfile::stage_b.cycles_bb_obtain += bbport::CpuCycles() - obt_s;
        }
        const u64 offset_aligned = Common::AlignDown(offset, alignment);
        const u64 adjust = offset - offset_aligned;
        if (adjust % 4 != 0) {
            LOG_WARNING(Render_Vulkan, "Buffer binding in shader {:#x} isn't dword aligned",
                        stage.pgm_hash);
        }
        push_data.AddOffset(binding.buffer, adjust);
        element = {.buffer = buffer->Ref(offset_aligned), .size = size + adjust};
        bound_buffers.emplace_back(buffer, offset, size, desc.is_written, stage_of_read,
                                   draw_encoders);
        if (desc.is_written) {
            SotcStageProfile::Scope prof_inval(SotcStageProfile::stage_b.cycles_bb_inval);
            // Raw storage-buffer writes can also make an aliased cached image stale.
            texture_cache.InvalidateMemoryFromGPU(vsharp.base_address, size, stage.pgm_hash);
        }
        if (!desc.is_written && (adjust % 4) == 0 &&
            buffer_cache.CoversInArena(vsharp.base_address, size, buffer) &&
            (!desc.is_formatted ||
             buffer_cache.TexelBufferPlainMiss(vsharp.base_address, static_cast<u32>(size)))) {
            const auto* mgr = buffer_cache.RegionManagerFor(vsharp.base_address, size);
            const BufferSetEntry resolved = {
                .kind = BufferSetEntry::Kind::Arena,
                .is_camera_864 = is_camera_864,
                .is_formatted = desc.is_formatted,
                .base_address = vsharp.base_address,
                .size = size,
                .buffer = buffer,
                .offset = offset,
                .offset_aligned = offset_aligned,
                .adjust = adjust,
                .mgr = mgr,
                .cpu_epoch = mgr
                                 ? VideoCore::BufferCache::RegionCpuDirtySubEpoch(
                                       mgr, vsharp.base_address, size)
                                 : buffer_cache.RangeCpuDirtyEpoch(vsharp.base_address, size),
                .tex_generation = desc.is_formatted ? tex_gen : 0,
            };
            if (single_slot) {
                *single_slot = {
                    .key = single_key,
                    .arena_generation = arena_gen,
                    .mapped_epoch = mapped_ranges_epoch,
                    .vsharp = vsharp,
                    .entry = resolved,
                };
            }
            if (cache_out) {
                *cache_out = resolved;
            }
        } else if (cache_out) {
            *cache_out = {
                .kind = BufferSetEntry::Kind::Fallback,
                .is_camera_864 = is_camera_864,
                .base_address = vsharp.base_address,
                .size = size,
            };
        }
    };

    const bool use_memo = buffer_set_memo && count > 0 && count <= BufferSet::MaxBuffers &&
                          !FrameCapture::Active() && !FrameCapture::Tracing() &&
                          !BbToggle::Disabled(BbToggle::TextureBindingMemo);
    if (use_memo) {
        std::array<const RingBinding*, BufferSet::MaxBuffers> rings{};
        u32 regular_mask = 0;
        u64 key = reinterpret_cast<u64>(&stage) * 0x9E3779B97F4A7C15ULL;
        for (u32 i = 0; i < count; ++i) {
            const auto& desc = stage.buffers[i];
            const RingBinding* ring = num_ring_stages ? FindRingBinding(stage, i) : nullptr;
            rings[i] = ring;
            if (!ring && !desc.IsSpecial()) {
                regular_mask |= (1u << i);
                const u64 sharp_s = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
                const auto vsharp = prepared ? prepared->buffer_sharps[i] : desc.GetSharp(stage);
                if (SotcStageProfile::Enabled()) {
                    SotcStageProfile::stage_b.cycles_bb_sharp += bbport::CpuCycles() - sharp_s;
                }
                temp_buf_sharps[i] = vsharp;
                u64 w0, w1;
                std::memcpy(&w0, &vsharp, sizeof(u64));
                std::memcpy(&w1, reinterpret_cast<const u8*>(&vsharp) + sizeof(u64), sizeof(u64));
                key = (key ^ w0) * 0x9E3779B97F4A7C15ULL;
                key = (key ^ w1) * 0xFF51AFD7ED558CCDULL;
            }
        }
        key ^= (u64(regular_mask) << 48) ^ count;
        key |= 1;
        auto& set = buffer_sets[key % buffer_sets.size()];
        bool match = set.key == key && set.stage == &stage && set.count == count &&
                     set.regular_mask == regular_mask && set.arena_generation == arena_gen &&
                     set.mapped_epoch == mapped_ranges_epoch;
        if (match) {
            for (u32 i = 0; i < count; ++i) {
                if ((regular_mask >> i) & 1u) {
                    if (std::memcmp(&set.sharps[i], &temp_buf_sharps[i], sizeof(AmdGpu::Buffer)) !=
                        0) {
                        match = false;
                        break;
                    }
                }
            }
        }
        if (match) {
            if (BbStats::enabled) {
                ++buffer_set_hits;
            }
            for (u32 i = 0; i < count; ++i) {
                const auto& desc = stage.buffers[i];
                auto& element = BoundAt(binding.unified++);
                if (SotcStageProfile::Enabled() && !rings[i] && !desc.IsSpecial()) {
                    ++SotcStageProfile::stage_b.bb_calls;
                    if (stage.sw_stage == Shader::SwStage::Compute) {
                        ++SotcStageProfile::stage_b.bb_compute_calls;
                    }
                }
                if (bind_dynamic_slot(desc, rings[i], element)) {
                    ++binding.buffer;
                    continue;
                }
                auto& entry = set.entries[i];
                if (entry.kind == BufferSetEntry::Kind::Null) {
                    element = NullBufferBinding();
                } else if (entry.kind == BufferSetEntry::Kind::Arena) {
                    const u64 cur_epoch =
                        entry.mgr
                            ? VideoCore::BufferCache::RegionCpuDirtySubEpoch(
                                  entry.mgr, entry.base_address, entry.size)
                            : buffer_cache.RangeCpuDirtyEpoch(entry.base_address, entry.size);
                    if ((!entry.is_formatted || entry.tex_generation == tex_gen) &&
                        cur_epoch == entry.cpu_epoch) {
                        if (BbStats::enabled) {
                            ++buffer_set_arena_hits;
                        }
                        if (entry.is_camera_864 && gbuffer_draw &&
                            memory->IsValidGpuMapping(entry.base_address, 0)) {
                            camera_motion->OnConstants(
                                reinterpret_cast<const float*>(entry.base_address));
                        }
                        runtime.NoteSubmissionUse(entry.buffer, entry.offset, entry.size);
                        push_data.AddOffset(binding.buffer, entry.adjust);
                        element = {.buffer = entry.buffer->Ref(entry.offset_aligned),
                                   .size = entry.size + entry.adjust};
                        bound_buffers.emplace_back(entry.buffer, entry.offset, entry.size, false,
                                                   stage_of_read, draw_encoders);
                    } else {
                        if (BbStats::enabled) {
                            ++buffer_set_epoch_misses;
                        }
                        resolve_regular_slot(desc, temp_buf_sharps[i], element, &entry, &entry);
                    }
                } else {
                    if (BbStats::enabled) {
                        ++buffer_set_fallback;
                    }
                    resolve_regular_slot(desc, temp_buf_sharps[i], element, nullptr, &entry);
                }
                ++binding.buffer;
            }
            return;
        }
        if (BbStats::enabled) {
            ++buffer_set_misses;
        }
        set.key = key;
        set.stage = &stage;
        set.arena_generation = arena_gen;
        set.mapped_epoch = mapped_ranges_epoch;
        set.count = count;
        set.regular_mask = regular_mask;
        for (u32 i = 0; i < count; ++i) {
            const auto& desc = stage.buffers[i];
            auto& element = BoundAt(binding.unified++);
            if (SotcStageProfile::Enabled() && !rings[i] && !desc.IsSpecial()) {
                ++SotcStageProfile::stage_b.bb_calls;
                if (stage.sw_stage == Shader::SwStage::Compute) {
                    ++SotcStageProfile::stage_b.bb_compute_calls;
                }
            }
            if (bind_dynamic_slot(desc, rings[i], element)) {
                set.entries[i] = {.kind = BufferSetEntry::Kind::Dynamic};
                ++binding.buffer;
                continue;
            }
            set.sharps[i] = temp_buf_sharps[i];
            resolve_regular_slot(desc, temp_buf_sharps[i], element, &set.entries[i], nullptr);
            ++binding.buffer;
        }
        return;
    }

    for (u32 buffer_index = 0; buffer_index < count; ++buffer_index) {
        const auto& desc = stage.buffers[buffer_index];
        auto& element = BoundAt(binding.unified++);
        const RingBinding* ring = num_ring_stages ? FindRingBinding(stage, buffer_index) : nullptr;
        if (bind_dynamic_slot(desc, ring, element)) {
            ++binding.buffer;
            continue;
        }
        const u64 sharp_s = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
        const auto vsharp =
            prepared ? prepared->buffer_sharps[buffer_index] : desc.GetSharp(stage);
        if (SotcStageProfile::Enabled()) {
            SotcStageProfile::stage_b.cycles_bb_sharp += bbport::CpuCycles() - sharp_s;
            ++SotcStageProfile::stage_b.bb_calls;
        }
        // Object motion research: the vertex shader buffers of G-buffer draws.
        if (FrameCapture::Active() && gbuffer_draw && stage.sw_stage == Shader::SwStage::Vertex &&
            vsharp.base_address != 0 && memory->IsValidGpuMapping(vsharp.base_address, 0)) {
            const auto* f = reinterpret_cast<const float*>(vsharp.base_address);
            char note[192];
            std::snprintf(note, sizeof(note),
                          "\n  gb vs %08x slot %u at %#llx size %u stride %u: %g %g %g %g",
                          u32(stage.pgm_hash), binding.buffer,
                          (unsigned long long)vsharp.base_address, u32(vsharp.GetSize()),
                          u32(vsharp.GetStride()), f[0], f[1], f[2], f[3]);
            FrameCapture::Note(note);
        }
        if (FrameCapture::Active() && vsharp.base_address != 0 && vsharp.GetSize() != 0 &&
            memory->IsValidGpuMapping(vsharp.base_address, 0)) {
            FrameCapture::Buffer(stage.pgm_hash, binding.buffer, vsharp.base_address,
                                 reinterpret_cast<const void*>(vsharp.base_address),
                                 memory->ClampRangeSize(vsharp.base_address, vsharp.GetSize()));
        }
        if (FrameCapture::Tracing() && vsharp.base_address != 0 && vsharp.GetSize() != 0) {
            const u64 size = memory->ClampRangeSize(vsharp.base_address, vsharp.GetSize());
            FrameCapture::Trace(fmt::format("B {} {:08x} {:#x} {} {}", u32(stage.sw_stage),
                                            u32(stage.pgm_hash), vsharp.base_address, size,
                                            desc.is_written ? 1 : 0));
        }
        resolve_regular_slot(desc, vsharp, element, nullptr, nullptr);
        ++binding.buffer;
    }
}

Rasterizer::ImageDescCacheEntry& Rasterizer::CachedImageDescEntry(const AmdGpu::Image& sharp,
                                                                   const Shader::ImageResource& res,
                                                                   u64 hash) {
    std::array<u64, 4> key;
    std::memcpy(key.data(), &sharp, sizeof(key));
    const u32 flags = u32(res.is_written) | u32(res.is_depth) << 1 | u32(res.is_array) << 2;
    // Two-way set associative: a frame binds a few thousand distinct T#s.
    auto* set = &image_desc_cache[(hash % (image_desc_cache.size() / 2)) * 2];
    const auto matches = [&](const ImageDescCacheEntry& e) {
        return e.flags == flags && e.sharp == key;
    };
    const bool disabled = BbToggle::Disabled(BbToggle::ImageDescCache);
    ImageDescCacheEntry* slot = nullptr;
    if (!disabled && matches(set[0])) {
        slot = &set[0];
    } else if (!disabled && matches(set[1])) {
        slot = &set[1];
    } else {
        // Replace the least recently used way that no binding of this call points at.
        slot = set[0].last_use <= set[1].last_use ? &set[0] : &set[1];
        if (slot->pinned == bind_epoch) {
            slot = slot == &set[0] ? &set[1] : &set[0];
        }
        if (slot->pinned == bind_epoch) {
            slot = &image_desc_overflow.emplace_back();
        }
    }
    slot->last_use = ++desc_use_counter;
    auto& entry = *slot;
    if (entry.flags != flags || entry.sharp != key ||
        BbToggle::Disabled(BbToggle::ImageDescCache)) {
        entry.desc = VideoCore::TextureCache::ImageDesc{sharp, res};
        entry.sharp = key;
        entry.flags = flags;
        entry.found_generation = ~0ULL;
        entry.found_id = {};
        entry.found_uid = 0;
        entry.found_exact = false;
        entry.view_memo = {};
    }
    return entry;
}

void Rasterizer::BindTextures(const Shader::Info& stage, const PreparedStage* prepared,
                              Shader::Backend::Bindings& binding, bool on_helper) {
    const u32 first_image_idx = image_infos.size();
    const bool report_lod = SotcLod::Enabled();
    TextureSet* set_slot = nullptr;
    const AmdGpu::Image* set_sharps = nullptr;
    const u64 bt_set_s = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
    const bool hit_set = !on_helper && BindTexturesFromSet(stage, prepared, set_slot, set_sharps);
    if (SotcStageProfile::Enabled()) {
        SotcStageProfile::stage_b.cycles_bt_set += bbport::CpuCycles() - bt_set_s;
    }
    if (hit_set) {
        // One element per image (no mip arrays in a memoized set).
        for (u32 i = 0; i < stage.images.size(); ++i) {
            BoundAt(binding.unified++) = image_infos[first_image_idx + i];
            if (report_lod && image_infos[first_image_idx + i].texture && set_sharps &&
                set_sharps[i].lod_hw_cnt_en) {
                SotcLod::Mark(set_sharps[i].counter_bank_id);
            }
        }
        SotcStageProfile::Scope prof_smp(SotcStageProfile::stage_b.cycles_bt_samplers);
        BindSamplers(stage, prepared, binding);
        return;
    }
    const u64 bt_look_s = SotcStageProfile::Enabled() ? bbport::CpuCycles() : 0;
    image_bindings.clear();
    image_binding_entries.clear();
    image_desc_overflow.clear();
    image_desc_storage.clear();
    ++bind_epoch;
    // To emulate storing to explicit mip levels, bind an array with each mip level.
    boost::container::small_vector<u32, 8> image_descriptor_array_sizes;
    // TextureSetMemo: what this call resolves, to remember when the set qualifies.
    std::array<TextureSetEntry, TextureSet::MaxImages> resolved{};
    bool set_ok = set_slot != nullptr;
    // SampleSceneProxies: bindings that may read a reduced scene proxy instead of the native
    // image (normalized sampling only; see Shader::ImageResource::needs_native).
    boost::container::small_vector<bool, 16> binding_proxy_ok;
    boost::container::small_vector<bool, 16> binding_exact;
    const bool sample_proxies = !BbToggle::Disabled(BbToggle::SampleSceneProxies) &&
                                !on_helper && scene_targets->Reduced();

    for (u32 image_index = 0; image_index < stage.images.size(); ++image_index) {
        const auto& image_desc = stage.images[image_index];
        const auto tsharp = set_sharps ? set_sharps[image_index]
                                       : (prepared ? prepared->image_sharps[image_index]
                                                   : image_desc.GetSharp(stage));
        // bbport: a hash lookup per texture per draw for a diagnostic only.
        static const bool warn_meta = std::getenv("BB_WARN_META_TEXTURE") != nullptr;
        if (warn_meta && texture_cache.IsMeta(tsharp.Address())) {
            LOG_WARNING(Render_Vulkan, "Unexpected metadata read by a shader (texture)");
        }

        const auto data_fmt = tsharp.GetDataFmt();
        const auto num_fmt = tsharp.GetNumberFmt();
        if (tsharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid) {
            image_bindings.emplace_back(VideoCore::ImageId{}, &image_desc_storage.emplace_back());
            image_binding_entries.push_back(nullptr);
            binding_proxy_ok.push_back(false);
            binding_exact.push_back(true);
            image_descriptor_array_sizes.push_back(1);
            continue;
        }

        if (!memory->IsValidGpuMapping(tsharp.Address(), 0) ||
            !IsKnownFormat(data_fmt, num_fmt)) {
            LOG_WARNING(Render_Vulkan,
                        "Rejecting invalid T# address={:#x}, pitch={}, width={}, "
                        "data_format={}, num_format={}",
                        tsharp.Address(), tsharp.pitch, tsharp.width, static_cast<u32>(data_fmt),
                        static_cast<u32>(num_fmt));
            image_bindings.emplace_back(VideoCore::ImageId{}, &image_desc_storage.emplace_back());
            image_binding_entries.push_back(nullptr);
            binding_proxy_ok.push_back(false);
            binding_exact.push_back(false);
            image_descriptor_array_sizes.push_back(1);
            continue;
        }
        if (report_lod && !image_desc.is_written && tsharp.lod_hw_cnt_en) {
            SotcLod::Mark(tsharp.counter_bank_id);
        }

        const Shader::MipStorageFallbackMode mip_fallback_mode = image_desc.mip_fallback_mode;
        // Same as image_desc.NumBindings(stage), without fetching the T# again.
        const u32 num_bindings =
            mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex
                ? static_cast<u32>(tsharp.last_level - tsharp.base_level + 1)
                : 1u;
        const bool proxy_candidate = sample_proxies && num_bindings == 1 &&
                                     !image_desc.needs_native && !image_desc.is_written &&
                                     mip_fallback_mode == Shader::MipStorageFallbackMode::None;

        auto& desc_entry =
            prepared ? CachedImageDescEntry(tsharp, image_desc, prepared->image_hashes[image_index])
                     : CachedImageDescEntry(tsharp, image_desc);
        // BB_SCENE_DEBUG: proxied scene targets this binding reads at the native size, and why.
        const auto debug_native = [&](const VideoCore::Image& image) {
            if (!scene_debug_frame || proxy_candidate || !image.scene_proxy) return;
            std::printf("Scene native read: %s %016llx %s %ux%u needs_native %d written %d "
                        "bindings %u mip_fallback %d\n",
                        stage.sw_stage == Shader::SwStage::Compute ? "cs" : "gfx",
                        (unsigned long long)stage.pgm_hash,
                        vk::to_string(image.info.pixel_format).c_str(), image.info.size.width,
                        image.info.size.height, int(image_desc.needs_native),
                        int(image_desc.is_written), num_bindings, int(mip_fallback_mode));
        };
        for (auto i = 0; i < num_bindings; i++) {
            // bbport: a plain binding (no mip override) of the same T# resolves to the same image
            // while no image was registered or unregistered, or while an exact match stays registered.
            const bool memo_hit =
                mip_fallback_mode == Shader::MipStorageFallbackMode::None &&
                !BbToggle::Disabled(BbToggle::TextureBindingMemo) &&
                (desc_entry.found_generation == texture_cache.RegistryGeneration() ||
                 (desc_entry.found_exact && desc_entry.found_id &&
                  texture_cache.GetImage(desc_entry.found_id).image_uid == desc_entry.found_uid &&
                  True(texture_cache.GetImage(desc_entry.found_id).flags &
                       VideoCore::ImageFlagBits::Registered)));
            if (memo_hit) {
                desc_entry.pinned = bind_epoch;
                auto& [image_id, _] =
                    image_bindings.emplace_back(desc_entry.found_id, &desc_entry.found_desc);
                image_binding_entries.push_back(&desc_entry);
                binding_proxy_ok.push_back(proxy_candidate);
                texture_cache.MarkFound(image_id);
                auto* image = &texture_cache.GetImage(image_id);
                bool exact = desc_entry.found_exact;
                if (auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
                    image_id = depth_image_id;
                    image = &texture_cache.GetImage(image_id);
                    exact = false;
                }
                binding_exact.push_back(exact);
                debug_native(*image);
                if (image->binding.is_bound) {
                    image->binding.force_general |= image_desc.is_written;
                }
                image->binding.is_bound = 1u;
                continue;
            }
            auto& desc = image_desc_storage.emplace_back(desc_entry.desc);
            auto& [image_id, _] = image_bindings.emplace_back(VideoCore::ImageId{}, &desc);
            image_binding_entries.push_back(nullptr);
            binding_proxy_ok.push_back(proxy_candidate);

            if (mip_fallback_mode == Shader::MipStorageFallbackMode::ConstantIndex) {
                ASSERT(num_bindings == 1);
                desc.view_info.range.base.level += image_desc.constant_mip_index;
                desc.view_info.range.extent.levels = 1;
            } else if (mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex) {
                desc.view_info.range.base.level += i;
                desc.view_info.range.extent.levels = 1;
            }

            const u64 generation = texture_cache.RegistryGeneration();
            image_id = texture_cache.FindImage(desc);
            auto* image = &texture_cache.GetImage(image_id);
            const bool is_exact_img =
                image_id && mip_fallback_mode == Shader::MipStorageFallbackMode::None &&
                desc.view_info.range.base.level == 0 &&
                desc.view_info.range.base.layer == 0 &&
                image->info.guest_address == desc.info.guest_address &&
                image->info.guest_size == desc.info.guest_size &&
                image->info.size == desc.info.size &&
                image->info.pixel_format == desc.info.pixel_format &&
                image->info.type == desc.info.type &&
                image->info.resources.levels == desc.info.resources.levels &&
                image->info.resources.layers == desc.info.resources.layers;
            if (mip_fallback_mode == Shader::MipStorageFallbackMode::None &&
                generation == texture_cache.RegistryGeneration() &&
                desc_entry.pinned != bind_epoch) {
                desc_entry.found_generation = generation;
                desc_entry.found_id = image_id;
                desc_entry.found_uid = image->image_uid;
                desc_entry.found_exact = is_exact_img;
                desc_entry.found_desc = desc;
                desc_entry.view_memo = {};
            }
            bool exact = is_exact_img;
            if (auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
                // If this image has an associated depth image, it's a stencil attachment.
                // Redirect the access to the actual depth-stencil buffer.
                image_id = depth_image_id;
                image = &texture_cache.GetImage(image_id);
                exact = false;
            }
            binding_exact.push_back(exact);
            debug_native(*image);
            if (image->binding.is_bound) {
                // The image is already bound. In case if it is about to be used as storage we
                // need to force general layout on it.
                image->binding.force_general |= image_desc.is_written;
            }
            image->binding.is_bound = 1u;
        }

        image_descriptor_array_sizes.push_back(num_bindings);
    }

    // bbport: a lazy usage upgrade replaces the image's texture. Every binding of this stage gets
    // its upgrade before any binding takes a texture: a dispatch that writes one mip and reads
    // another in a second pixel format must not write the replaced texture.
    if (!on_helper) {
        for (const auto& [image_id, desc_ptr] : image_bindings) {
            if (!image_id) {
                continue;
            }
            auto& image = texture_cache.GetImage(image_id);
            if (const u32 needed = image.NeededUsage(desc_ptr->view_info)) {
                runtime.UpgradeUsage(&image, needed);
            }
        }
    }

    // Second pass to re-bind images that were updated after binding
    for (u32 binding_index = 0; binding_index < image_bindings.size(); ++binding_index) {
        auto& [image_id, desc_ptr] = image_bindings[binding_index];
        auto* memo_entry = image_binding_entries[binding_index];
        const auto& desc = *desc_ptr;
        bool is_storage = desc.type == VideoCore::TextureCache::BindingType::Storage;
        if (!image_id) {
            image_infos.emplace_back(); // the null stand-in
            if (set_ok && binding_index < resolved.size()) {
                resolved[binding_index].exact = binding_exact[binding_index];
            }
        } else {
            if (auto& old_image = texture_cache.GetImage(image_id);
                old_image.binding.needs_rebind) {
                old_image.binding = {};
                auto& rebind_desc = image_desc_storage.emplace_back(desc);
                desc_ptr = &rebind_desc;
                image_id = texture_cache.FindImage(rebind_desc);
                memo_entry = nullptr;
                set_ok = false;
            }

            bound_images.emplace_back(image_id);

            auto& image = texture_cache.GetImage(image_id);
            auto& image_view = texture_cache.FindTexture(
                image_id, desc, memo_entry ? &memo_entry->view_memo : nullptr, !on_helper);
            const auto binding = image.binding;

            // bbport: a proxied scene image sampled with normalized coordinates reads the proxy:
            // no resample to the native size (the native image is not touched).
            if (binding_proxy_ok[binding_index] && !is_storage && !binding.force_general &&
                !binding.is_target &&
                !(upscaler->Enabled() && upscaler->RedirectsSampled(image_id))) {
                if (const auto proxy = scene_targets->SampleProxy(image, desc.view_info)) {
                    image.usage.texture = 1u;
                    image_infos.push_back({.texture = proxy->texture});
                    if (set_ok && binding_index < resolved.size()) {
                        resolved[binding_index] = {image_id, image.image_uid, proxy->texture,
                                                   image.backing, desc.view_info.range, true,
                                                   binding_exact[binding_index]};
                    }
                    ++proxy_samples;
                    continue;
                }
            }
            // The image is either bound as storage in a separate binding or bound as render
            // target in a feedback loop: read and written. Depth images are excluded because they
            // can't be bound as storage and a feedback loop doesn't make sense for them.
            const bool written =
                is_storage ||
                ((binding.force_general || binding.is_target) && !image.info.props.is_depth);
            static const bool post_writer_probe = std::getenv("SOTC_OBSERVE_POST") != nullptr;
            if (post_writer_probe && is_storage && stage.sw_stage == Shader::SwStage::Compute) {
                NoteSotcPostWriter(image.info.guest_address, stage.pgm_hash, scheduler.CurrentTick(),
                                   "compute image bind");
            }
            if (!on_helper && sotc_material_tail_target && written) {
                TraceSotcMaterialWrite(is_storage ? "storage-image" : "feedback-image", image.info.guest_address, image.info.guest_size,
                                       stage.pgm_hash, scheduler.CurrentTick(),
                                       stage.sw_stage == Shader::SwStage::Fragment ? &Regs() : nullptr);
            }
            AccessBoundImage(image, written, on_helper);
            image.usage.storage |= is_storage;
            image.usage.texture |= !is_storage;
            if (FrameCapture::Active()) {
                FrameCapture::Sampled(image.info, is_storage);
            }
            static const bool trace_surface_mips = [] {
                const char* value = std::getenv("SOTC_TRACE_SURFACE_MIPS");
                return value && std::string_view(value) == "1";
            }();
            if (trace_surface_mips && stage.sw_stage == Shader::SwStage::Compute &&
                (stage.pgm_hash == 0x62895529 || stage.pgm_hash == 0x7b9aa02b ||
                 stage.pgm_hash == 0xa3f16e0c)) {
                const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
                if (frame && frame % 60 == 0) {
                    static u64 sampled_frame{};
                    static u32 sampled_bindings{};
                    if (sampled_frame != frame) {
                        sampled_frame = frame;
                        sampled_bindings = 0;
                    }
                    const auto& range = image_view.info.range;
                    if (sampled_bindings++ < 64) {
                        std::printf("SotC surface view: frame=%llu cs=%08x slot=%zu address=%#llx "
                                    "depth=%u width=%u height=%u mip=%d levels=%d write=%d\n",
                                    static_cast<unsigned long long>(frame), u32(stage.pgm_hash),
                                    size_t(binding_index),
                                    static_cast<unsigned long long>(image.info.guest_address),
                                    image.info.size.depth, image.info.size.width,
                                    image.info.size.height, int(range.base.level),
                                    int(range.extent.levels), is_storage);
                    }
                }
            }

            void* texture = image_view.Texture();
            if (upscaler->Enabled()) {
                // bbport: the display pass reads the upscaled frame (scaled presets).
                upscaler->RedirectSampled(image_id, image_view.info, texture);
            }
            image_infos.push_back({.texture = texture});
            if (set_ok && binding_index < resolved.size()) {
                resolved[binding_index] = {image_id, image.image_uid, image_view.Texture(),
                                           image.backing, desc.view_info.range, false,
                                           binding_exact[binding_index]};
                set_ok = !is_storage && !binding.force_general && !binding.is_target;
            }
        }
    }
    if (set_ok && image_bindings.size() == stage.images.size()) {
        // Remember the set: the same T#s resolve the same way while no image is (un)registered.
        set_slot->generation = texture_cache.RegistryGeneration();
        set_slot->scene_generation = scene_targets->Generation();
        set_slot->count = static_cast<u32>(stage.images.size());
        bool all_exact = true;
        for (u32 i = 0; i < set_slot->count; ++i) {
            if (!resolved[i].exact) {
                all_exact = false;
                break;
            }
        }
        set_slot->all_exact = all_exact;
        std::copy_n(resolved.begin(), set_slot->count, set_slot->entries.begin());
    } else if (set_slot) {
        set_slot->key = 0;
        set_slot->all_exact = false;
    }

    // Each image is one binding; a mip array takes `array_size` consecutive elements.
    u32 image_info_idx = first_image_idx;
    for (u32 array_size : image_descriptor_array_sizes) {
        for (u32 element = 0; element < array_size; ++element) {
            BoundAt(binding.unified + element) = image_infos[image_info_idx + element];
        }
        image_info_idx += array_size;
        binding.unified += array_size;
    }

    if (SotcStageProfile::Enabled()) {
        SotcStageProfile::stage_b.cycles_bt_lookup += bbport::CpuCycles() - bt_look_s;
    }
    {
        SotcStageProfile::Scope prof_smp(SotcStageProfile::stage_b.cycles_bt_samplers);
        BindSamplers(stage, prepared, binding);
    }
}

// bbport: the PS4 build samples most scene textures with little or no anisotropic filtering.
// Behind the temporal upscaler the output shows the detail of the output's mip level, and
// surfaces seen at a grazing angle (stairs, floors, walls along the view) stay blurred.
// Mipmapped linear samplers of graphics draws get BB_ANISO (16; 0 = the game's) times.
void Rasterizer::ForceAnisotropy(AmdGpu::Sampler& sharp, bool is_depth) const {
    static const int forced = [this] {
        const char* value = std::getenv("BB_ANISO");
        int target = value ? std::atoi(value) : 16;
        if (target > 0) {
            const float max_aniso = device.GetLimits().max_anisotropy;
            if (max_aniso > 0.0f && target > static_cast<int>(max_aniso)) {
                target = static_cast<int>(max_aniso);
            }
        }
        return target;
    }();
    if (!is_depth && !pipeline_is_compute) {
        // The game's filters, once per kind: min filter, mip filter, ratio.
        static std::atomic<u64> seen{0};
        const u32 kind = u32(sharp.xy_min_filter.Value()) * 3 * 5 + u32(sharp.mip_filter.Value()) * 5 +
                         u32(sharp.max_aniso.Value());
        if (kind < 64 && !(seen.fetch_or(1ull << kind) & (1ull << kind))) {
            std::printf("Sampler: game uses min filter %u, mip filter %u, anisotropy %.0fx\n",
                        u32(sharp.xy_min_filter.Value()), u32(sharp.mip_filter.Value()),
                        sharp.MaxAniso());
        }
    }
    if (forced <= 1 || is_depth || pipeline_is_compute || BbToggle::Disabled(BbToggle::ForcedAniso) ||
        sharp.mip_filter == AmdGpu::MipFilter::None ||
        (sharp.xy_min_filter != AmdGpu::Filter::Bilinear &&
         sharp.xy_min_filter != AmdGpu::Filter::AnisoLinear)) {
        return;
    }
    const auto ratio = forced >= 16 ? AmdGpu::AnisoRatio::Sixteen
        : forced >= 8 ? AmdGpu::AnisoRatio::Eight
        : forced >= 4 ? AmdGpu::AnisoRatio::Four : AmdGpu::AnisoRatio::Two;
    if (AmdGpu::IsAnisoFilter(sharp.xy_min_filter) && sharp.MaxAniso() >= forced) {
        return;
    }
    sharp.xy_min_filter.Assign(AmdGpu::Filter::AnisoLinear);
    if (sharp.xy_mag_filter == AmdGpu::Filter::Bilinear) {
        sharp.xy_mag_filter.Assign(AmdGpu::Filter::AnisoLinear);
    }
    sharp.max_aniso.Assign(ratio);
}

void Rasterizer::BindSamplers(const Shader::Info& stage, const PreparedStage* prepared,
                              Shader::Backend::Bindings& binding) {
    const u64 tex_gen = texture_cache.RegistryGeneration();
    for (u32 sampler_index = 0; sampler_index < stage.samplers.size(); ++sampler_index) {
        const auto& sampler = stage.samplers[sampler_index];
        auto ssharp =
            prepared ? prepared->sampler_sharps[sampler_index] : sampler.GetSharp(stage);
        ForceAnisotropy(ssharp, sampler.is_depth);
        const float extra_lod_bias = sampler.is_depth ? 0.0f : sampler_lod_bias;
        const u32 bias_bits = std::bit_cast<u32>(extra_lod_bias);
        const u64 h = (ssharp.raw0 * 0x9E3779B97F4A7C15ULL) ^
                      (ssharp.raw1 * 0xBF58476D1CE4E5B9ULL) ^ u64(bias_bits) ^
                      u64(sampler.is_depth ? 1u : 0u);
        auto& entry = sampler_memo[(h ^ (h >> 32)) & (sampler_memo.size() - 1)];
        void* handle = nullptr;
        if (entry.valid && entry.generation == tex_gen && entry.raw0 == ssharp.raw0 &&
            entry.raw1 == ssharp.raw1 && entry.lod_bias_bits == bias_bits &&
            entry.is_depth == (sampler.is_depth ? 1 : 0)) {
            handle = entry.handle;
        } else {
            handle = texture_cache.GetSampler(ssharp, Regs().ta_bc_base, sampler.is_depth,
                                              extra_lod_bias);
            entry = {ssharp.raw0,
                     ssharp.raw1,
                     tex_gen,
                     bias_bits,
                     u8(sampler.is_depth ? 1 : 0),
                     1,
                     handle};
        }
        BoundAt(binding.unified++) = {.sampler = handle};
    }
}

Rasterizer::BeginSignature Rasterizer::MakeBeginSignature(const GraphicsPipeline* pipeline) const {
    const auto& key = pipeline->GetGraphicsKey();
    const auto& regs = Regs();
    BeginSignature sig;
    const u32 num_color = std::bit_width(key.mrt_mask);
    for (u32 cb = 0; cb < num_color && cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        sig.ids[cb] = cb_descs[cb].first;
        if (cb_descs[cb].first) {
            sig.views[cb] = cb_descs[cb].second.view_info;
        }
        sig.color_samples[cb] = key.color_samples[cb];
    }
    sig.ids[AmdGpu::NUM_COLOR_BUFFERS] = db_desc.first;
    if (db_desc.first) {
        sig.views[AmdGpu::NUM_COLOR_BUFFERS] = db_desc.second.view_info;
    }
    sig.mrt_mask = key.mrt_mask;
    sig.num_samples = key.num_samples;
    sig.motion = key.motion_vectors;
    sig.scene_started = scene_started;
    sig.raster_scaling = upscaler->RasterScaling();
    sig.upscaler_state = upscaler->RedirectState();
    sig.generation = texture_cache.RegistryGeneration();
    std::memcpy(&sig.depth_control, &regs.depth_control, sizeof(u32));
    sig.depth_valid = regs.depth_buffer.DepthValid();
    sig.stencil_valid = regs.depth_buffer.StencilValid();
    return sig;
}

bool Rasterizer::BindTexturesFromSet(const Shader::Info& stage, const PreparedStage* prepared,
                                     TextureSet*& slot, const AmdGpu::Image*& sharps_out) {
    sharps_out = prepared ? prepared->image_sharps : nullptr;
    const u32 count = static_cast<u32>(stage.images.size());
    if (count == 0 || count > TextureSet::MaxImages ||
        BbToggle::Disabled(BbToggle::TextureSetMemo) || FrameCapture::Active()) {
        return false;
    }
    for (const auto& image : stage.images) {
        if (image.is_written || image.mip_fallback_mode != Shader::MipStorageFallbackMode::None) {
            return false;
        }
    }
    const u64* hashes = prepared ? prepared->image_hashes : nullptr;
    if (!prepared) {
        for (u32 i = 0; i < count; ++i) {
            temp_tex_sharps[i] = stage.images[i].GetSharp(stage);
            temp_tex_hashes[i] = XXH3_64bits(&temp_tex_sharps[i], sizeof(AmdGpu::Image));
        }
        hashes = temp_tex_hashes.data();
        sharps_out = temp_tex_sharps.data();
    }
    u64 key = XXH3_64bits_withSeed(hashes, count * sizeof(u64),
                                   reinterpret_cast<u64>(&stage));
    key |= 1; // 0 marks an empty slot
    auto& set = texture_sets[key % texture_sets.size()];
    slot = &set;
    const u64 generation = texture_cache.RegistryGeneration();
    const bool match = set.key == key && set.stage == &stage && set.count == count &&
                       (set.generation == generation || set.all_exact) &&
                       set.scene_generation == scene_targets->Generation() &&
                       std::equal(set.hashes.begin(), set.hashes.begin() + count,
                                  hashes);
    if (!match) {
        const unsigned why =
            set.key != key || set.stage != &stage || set.count != count ? 0
            : (!set.all_exact && set.generation != generation)          ? 1
                                                                        : 3;
        ++texture_set_why[why];
        ++texture_set_misses;
        set.key = key;
        set.stage = &stage;
        set.count = 0;
        set.generation = ~0ull;
        set.all_exact = false;
        std::copy_n(hashes, count, set.hashes.begin());
        return false;
    }
    // Every image still has the backing its view belongs to and needs no refresh.
    for (u32 i = 0; i < count; ++i) {
        const auto& entry = set.entries[i];
        if (!entry.id) {
            continue;
        }
        const auto& image = texture_cache.GetImage(entry.id);
        // Proxy entries need a current proxy; native entries of a proxied image go through
        // BindTextures, which may sample the proxy instead.
        const bool proxies_on = !BbToggle::Disabled(BbToggle::SampleSceneProxies);
        if (image.image_uid != entry.uid ||
            !True(image.flags & VideoCore::ImageFlagBits::Registered) ||
            image.backing != entry.backing || image.binding.needs_rebind ||
            image.binding.is_target || !texture_cache.IsUpToDate(entry.id) ||
            (entry.proxy ? !proxies_on ||
                               !scene_targets->ProxyCurrent(image, entry.range.base.level,
                                                            entry.range.extent.levels)
                         : image.scene_proxy && proxies_on) ||
            (upscaler->Enabled() && upscaler->RedirectsSampled(entry.id))) {
            ++texture_set_why[2];
            ++texture_set_misses;
            set.generation = ~0ull;
            set.all_exact = false;
            return false;
        }
    }
    ++texture_set_hits;
    slot = nullptr;
    for (u32 i = 0; i < count; ++i) {
        const auto& entry = set.entries[i];
        if (!entry.id) {
            image_infos.emplace_back(); // the null stand-in
            continue;
        }
        texture_cache.MarkFound(entry.id);
        auto& image = texture_cache.GetImage(entry.id);
        image.binding.is_bound = 1u;
        bound_images.emplace_back(entry.id);
        image.usage.texture = 1u;
        if (entry.proxy) {
            scene_targets->PrepareSample(image, entry.range.base.level);
            image_infos.push_back({.texture = entry.texture});
            ++proxy_samples;
            continue;
        }
        runtime.AccessImage(&image, false);
        image_infos.push_back({.texture = entry.texture});
    }
    return true;
}

RenderState Rasterizer::BeginRendering(const GraphicsPipeline* pipeline) {
    // bbport: RenderStateMemo (see BeginMemo).
    const bool memo_on = !BbToggle::Disabled(BbToggle::RenderStateMemo) && !FrameCapture::Active();
    if (BbStats::enabled && ((begin_memo_hits + begin_memo_misses) & 0x3FFFF) == 0x3FFFF) {
        std::printf("Render state memo: %llu hits, %llu misses; texture sets: %llu hits, %llu "
                    "misses\n",
                    static_cast<unsigned long long>(begin_memo_hits),
                    static_cast<unsigned long long>(begin_memo_misses),
                    static_cast<unsigned long long>(texture_set_hits),
                    static_cast<unsigned long long>(texture_set_misses));
        std::printf("  texture set misses: other key %llu, generation %llu, image check %llu, "
                    "other %llu\n",
                    (unsigned long long)texture_set_why[0], (unsigned long long)texture_set_why[1],
                    (unsigned long long)texture_set_why[2], (unsigned long long)texture_set_why[3]);
        std::printf("  scene proxies sampled directly: %llu bindings\n",
                    static_cast<unsigned long long>(proxy_samples));
        std::printf("  buffer sets: %llu hits, %llu misses (arena_hits %llu, epoch_misses %llu, "
                    "fallback %llu)\n",
                    static_cast<unsigned long long>(buffer_set_hits),
                    static_cast<unsigned long long>(buffer_set_misses),
                    static_cast<unsigned long long>(buffer_set_arena_hits),
                    static_cast<unsigned long long>(buffer_set_epoch_misses),
                    static_cast<unsigned long long>(buffer_set_fallback));
        proxy_samples = 0;
        texture_set_why = {};
        begin_memo_hits = begin_memo_misses = texture_set_hits = texture_set_misses = 0;
        buffer_set_hits = buffer_set_misses = buffer_set_epoch_misses = buffer_set_fallback =
            buffer_set_arena_hits = 0;
    }
    BeginSignature signature;
    if (memo_on) {
        signature = MakeBeginSignature(pipeline);
        const auto& regs = Regs();
        bool usable = begin_memo.valid && scheduler.IsRenderingWith(begin_memo.state) &&
                      !regs.depth_render_control.depth_clear_enable &&
                      !regs.depth_render_control.stencil_clear_enable &&
                      signature == begin_memo.signature;
        for (const auto id : signature.ids) {
            if (usable && id) {
                const auto& image = texture_cache.GetImage(id);
                usable = !image.binding.is_bound && !image.binding.needs_rebind;
            }
        }
        if (usable) {
            ++begin_memo_hits;
            attachment_feedback_loop = false;
            push_data.scene_size = begin_memo.scene_size;
            target_scale = begin_memo.target_scale;
            return begin_memo.state;
        }
        ++begin_memo_misses;
    }
    begin_memo.valid = false;
    RenderState state = BeginRenderingFull(pipeline);
    if (memo_on && !attachment_feedback_loop) {
        bool clears = state.depth.clear || state.depth.clear_stencil;
        for (u32 i = 0; i < state.num_colors; ++i) {
            clears |= state.colors[i].clear;
        }
        if (!clears) {
            // Recomputed after the full path: it may have started the scene (scene_started).
            begin_memo = {true, MakeBeginSignature(pipeline), state, push_data.scene_size,
                          target_scale};
        }
    }
    return state;
}

RenderState Rasterizer::BeginRenderingFull(const GraphicsPipeline* pipeline) {
    attachment_feedback_loop = false;
    TemporalUpscaler::Target redirect{};
    bool color_redirected = false, depth_redirected = false;
    std::pair<u32, u32> guest_extent{1, 1};
    void* original_color = nullptr; ///< id<MTLTexture> of color 0 before the upscaler's redirect
    const auto& regs = Regs();
    const auto& key = pipeline->GetGraphicsKey();
    if (std::popcount(key.mrt_mask & 0x7f) >= 5 && db_desc.first &&
        scene_targets->EligibleScene(texture_cache.GetImage(db_desc.first))) scene_started = true;
    // A proxy attachment cannot represent MSAA or a feedback loop that reads the
    // same image through the guest's native descriptor during this draw.
    bool reduced = scene_started && upscaler->RasterScaling() && key.num_samples == 1;
    // BB_SCENE_DEBUG=<file>: once the file exists, why the passes of one frame keep the
    // native size (see NoteFrameStart).
    const bool debug_pass = scene_debug_frame && scene_started;
    std::string why;
    if (debug_pass) {
        why = fmt::format("pass vs {:08x} ps {:08x} mrt {:#x} samples {} raster_scaling {}:",
                          pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                          key.mrt_mask ? pipeline->GetStage(Shader::SwStage::Fragment).pgm_hash
                                       : 0,
                          key.mrt_mask, u32(key.num_samples), upscaler->RasterScaling());
    }
    // Only this pass's attachments: slots past the mask's width keep earlier passes' targets,
    // often the G-buffer images the lighting passes sample (bound), which kept those native.
    const u32 num_attachments = BbToggle::Disabled(BbToggle::SceneAttachmentsOnly)
                                    ? u32(cb_descs.size())
                                    : u32(std::bit_width(key.mrt_mask));
    // All attachments of a reduced pass share one proxy size (scene or half resolution).
    std::optional<SceneResolution::Size> pass_size;
    const auto same_size = [&](const VideoCore::Image& image, u32 level) {
        const auto proxy = scene_targets->ProxySize(image, level);
        if (!pass_size) pass_size = proxy;
        return *pass_size == proxy;
    };
    for (u32 cb = 0; cb < num_attachments; ++cb) {
        const auto& [id, desc] = cb_descs[cb];
        if (id) {
            const auto& image = texture_cache.GetImage(id);
            // Mip levels of eligible chains have their own proxies (SceneTargets::Get).
            if (!scene_targets->Eligible(image) || image.binding.is_bound ||
                image.binding.needs_rebind || desc.view_info.range.base.layer ||
                !same_size(image, desc.view_info.range.base.level)) reduced = false;
            if (debug_pass) {
                why += fmt::format(" [{} {}x{} eligible {} bound {} rebind {} level {} layer {}]",
                                   vk::to_string(image.info.pixel_format), image.info.size.width,
                                   image.info.size.height, scene_targets->Eligible(image),
                                   u32(image.binding.is_bound), u32(image.binding.needs_rebind),
                                   desc.view_info.range.base.level,
                                   desc.view_info.range.base.layer);
            }
        }
    }
    if (db_desc.first && (!scene_targets->Eligible(texture_cache.GetImage(db_desc.first)) ||
                          !same_size(texture_cache.GetImage(db_desc.first), 0))) {
        reduced = false;
    }
    if (debug_pass) {
        if (db_desc.first) {
            const auto& depth = texture_cache.GetImage(db_desc.first);
            why += fmt::format(" depth [{} {}x{} eligible {}]",
                               vk::to_string(depth.info.pixel_format), depth.info.size.width,
                               depth.info.size.height, scene_targets->Eligible(depth));
        }
        std::printf("Scene pass: reduced %d %s\n", reduced, why.c_str());
    }
    push_data.scene_size = reduced ? SceneResolution::Pack(scene_targets->Size()) : 0;
    if (BbStats::enabled) {
        BbStats::reduced_draws.fetch_add(reduced, std::memory_order_relaxed);
        BbStats::scene_draws.fetch_add(scene_started, std::memory_order_relaxed);
    }
    RenderState state;
    // Metal's largest render target (MoltenVK reported the same framebuffer limit).
    constexpr u32 MaxFramebufferSize = 16384;
    state.width = MaxFramebufferSize;
    state.height = MaxFramebufferSize;
    state.num_colors = std::bit_width(key.mrt_mask);
    for (auto cb = 0u; cb < state.num_colors; ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        if (!image_id) {
            state.colors[cb] = {};
            continue;
        }
        auto* image = &texture_cache.GetImage(image_id);
        if (image->binding.needs_rebind) {
            last_targets[cb].generation = ~0ULL; // FindImage may rewrite the description
            image_id = bound_images.emplace_back(texture_cache.FindImage(desc));
            image = &texture_cache.GetImage(image_id);
        }
        texture_cache.UpdateImage(image_id);
        runtime.SetBackingSamples(image, key.color_samples[cb]);
        const auto& image_view = texture_cache.FindRenderTarget(image_id, desc);
        const auto slice = image_view.info.range.base.layer;
        const auto mip = image_view.info.range.base.level;

        const auto& col_buf = regs.color_buffers[cb];
        const bool is_clear = texture_cache.IsMetaCleared(col_buf.CmaskAddress(), slice);
        texture_cache.TouchMeta(col_buf.CmaskAddress(), slice, false);

        if (reduced) {
            // The native image is resolved lazily when a shader/copy actually reads it.
        } else {
            if (image->binding.is_bound) {
                // Sampled by this draw too: a feedback loop.
                ASSERT_MSG(!image->binding.force_general,
                           "Having image both as storage and render target is unsupported");
                attachment_feedback_loop = true;
            }
            runtime.AccessImage(image, true);
        }

        state.width = std::min<u32>(state.width, std::max(image->info.size.width >> mip, 1u));
        state.height = std::min<u32>(state.height, std::max(image->info.size.height >> mip, 1u));

        // The view selects the level and slice (level and slice 0 of the view's texture).
        auto& attachment = state.colors[cb];
        attachment = {};
        attachment.texture = image_view.Texture();
        attachment.clear = is_clear;
        if (is_clear) {
            attachment.clear_value = LiverpoolToVK::ColorBufferClearValue(col_buf);
        }

        if (reduced) {
            const auto target = scene_targets->Attachment(image_id, desc.view_info);
            attachment.texture = target.texture;
        }
        image->usage.render_target = 1u;
        if (cb == 0 && upscaler->Enabled()) {
            color_redirected = upscaler->RedirectColor(image_id, desc.view_info, redirect);
            if (color_redirected) {
                guest_extent = {image->info.size.width, image->info.size.height};
                original_color = attachment.texture;
                attachment.texture = redirect.texture;
            }
        }
    }
    for (u32 cb = state.num_colors; cb < state.colors.size(); ++cb) {
        state.colors[cb] = {};
    }

    if (auto image_id = db_desc.first; image_id) {
        auto& desc = db_desc.second;
        const auto htile_address = regs.depth_htile_data_base.GetAddress();
        const auto& image_view = texture_cache.FindDepthTarget(image_id, desc);
        auto& image = texture_cache.GetImage(image_id);

        const auto slice = image_view.info.range.base.layer;
        const bool is_depth_clear =
            (regs.depth_render_control.depth_clear_enable && regs.depth_control.depth_enable &&
             regs.depth_control.depth_write_enable) ||
            texture_cache.IsMetaCleared(htile_address, slice);
        const bool is_stencil_clear = regs.depth_render_control.stencil_clear_enable;
        texture_cache.TouchMeta(htile_address, slice, false);
        ASSERT(desc.view_info.range.extent.levels == 1 && !image.binding.needs_rebind);

        // The pass reads and may write depth and stencil (as the Vulkan attachment access did).
        if (!reduced) {
            runtime.AccessImage(&image, true);
        }

        state.width = std::min<u32>(state.width, image.info.size.width);
        state.height = std::min<u32>(state.height, image.info.size.height);

        // The attachments match the pipeline's formats (PipelineCache::RefreshGraphicsKey): both
        // come from BoundDepthAttachment (vk_depth_attachment.h). A stencil without depth is
        // bound as the stencil attachment only.
        const DepthAttachment bound = BoundDepthAttachment(regs);
        auto& attachment = state.depth;
        attachment = {};
        attachment.texture = image_view.Texture();
        state.has_depth = bound.HasDepth();
        state.has_stencil = bound.HasStencil();
        state.stencil_only = state.has_stencil && !state.has_depth;
        if (state.has_depth) {
            attachment.clear = is_depth_clear;
            attachment.clear_value.depthStencil.depth = is_depth_clear ? regs.depth_clear : 0.0f;
        }
        if (state.has_stencil) {
            attachment.clear_stencil = is_stencil_clear;
            attachment.clear_value.depthStencil.stencil = is_stencil_clear ? regs.stencil_clear : 0u;
        }

        if (reduced) {
            const auto target = scene_targets->Attachment(image_id, desc.view_info);
            attachment.texture = target.texture;
        }
        image.usage.depth_target = true;
        if (upscaler->Enabled()) {
            TemporalUpscaler::Target depth_redirect;
            depth_redirected = upscaler->RedirectDepth(image_id, depth_redirect);
            if (depth_redirected) {
                guest_extent = {image.info.size.width, image.info.size.height};
                attachment.texture = depth_redirect.texture;
                redirect = depth_redirect;
            }
        }
    } else {
        state.depth = {};
        state.has_depth = state.has_stencil = state.stencil_only = false;
    }

    // bbport: a pass drawn into the upscaler's output-size images (UI, display pass): every
    // attachment must be redirected, viewports and scissors are scaled.
    target_scale = {1.0f, 1.0f};
    if (color_redirected || depth_redirected) {
        u32 color_targets = 0;
        for (u32 cb = 0; cb < state.num_colors; ++cb) {
            color_targets += state.colors[cb].texture ? 1 : 0;
        }
        const bool has_depth = bool(db_desc.first);
        if ((color_targets > 0 && !color_redirected) || (has_depth && !depth_redirected) ||
            color_targets > 1) {
            static u32 warned = 0;
            if (warned < 8) {
                ++warned;
                const auto describe = [&](VideoCore::ImageId id) {
                    if (!id) {
                        return std::string{"-"};
                    }
                    const auto& info = texture_cache.GetImage(id).info;
                    return fmt::format("{:#x} {}x{} {}", info.guest_address, info.size.width,
                                       info.size.height, vk::to_string(info.pixel_format));
                };
                std::printf("Upscaler: pass not redirected (color %s: %s, depth %s: %s, %u "
                            "targets)\n",
                            color_redirected ? "yes" : "no", describe(cb_descs[0].first).c_str(),
                            depth_redirected ? "yes" : "no", describe(db_desc.first).c_str(),
                            state.num_colors);
            }
            if (color_redirected) {
                state.colors[0].texture = original_color;
            }
            if (depth_redirected) {
                state.depth.texture =
                    texture_cache.FindDepthTarget(db_desc.first, db_desc.second).Texture();
            }
        } else {
            state.width = redirect.width;
            state.height = redirect.height;
            // The UI movie viewport is now 1920x1080 even when the scene is 960x540.
            // A native viewport (or native window-space UI vertices) must not be doubled
            // again. The final display copy still uses the guest render-size coordinates.
            const auto& viewport = regs.viewports[0];
            const bool native_coordinates = redirect.native_ui &&
                (UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2) ||
                 (regs.IsClipDisabled() && !regs.viewport_control.xscale_enable &&
                  !regs.viewport_control.yscale_enable));
            target_scale = UiComposition::Scale(guest_extent.first, guest_extent.second,
                                                redirect.width, redirect.height,
                                                native_coordinates);
        }
    }

    if (reduced) {
        // Half-resolution passes keep the scene's factor (proxy / native = scene / 1920).
        const auto size = scene_targets->Size();
        const auto proxy = pass_size.value_or(size);
        state.width = proxy.width;
        state.height = proxy.height;
        target_scale = {float(size.width) / 1920.0f, float(size.height) / 1080.0f};
    }
    if (FrameCapture::Active()) {
        std::array<const VideoCore::ImageInfo*, AmdGpu::NUM_COLOR_BUFFERS> colors{};
        for (u32 cb = 0; cb < state.num_colors; ++cb) {
            if (cb_descs[cb].first) {
                colors[cb] = &texture_cache.GetImage(cb_descs[cb].first).info;
            }
        }
        const auto* depth =
            db_desc.first ? &texture_cache.GetImage(db_desc.first).info : nullptr;
        FrameCapture::BeginPass(colors.data(), state.num_colors, depth);
    }
    // bbport: object motion vector attachment of G-buffer pipelines.
    if (key.motion_vectors) {
        object_motion->Attach(state, state.width, state.height);
    }
    // bbport: draws with no pixel shader and no attachments (vertex shaders that only write
    // memory) produce no fragments anyone can see, but the render area stayed at the device
    // maximum, 16384x16384: Apple's tiler walked ~260k tiles for each such pass, ~0.3 ms apiece,
    // ~6 ms per frame in the city (Metal System Trace, tools/pass_trace.py). A tiny area keeps the
    // vertex work and drops the tiling.
    if (state.num_colors == 0 && !state.has_depth && !state.has_stencil &&
        !pipeline->GetStages()[u32(Shader::SwStage::Fragment)] &&
        !BbToggle::Disabled(BbToggle::NoOutputPassArea)) {
        state.width = 16;
        state.height = 16;
    }
    return state;
}

void Rasterizer::Resolve() {
    const auto& mrt0_hint = CbExtent(0);
    const auto& mrt1_hint = CbExtent(1);
    VideoCore::TextureCache::ImageDesc mrt0_desc{Regs().color_buffers[0], mrt0_hint};
    VideoCore::TextureCache::ImageDesc mrt1_desc{Regs().color_buffers[1], mrt1_hint};
    auto& mrt0_image = texture_cache.GetImage(texture_cache.FindImage(mrt0_desc, true));
    auto& mrt1_image = texture_cache.GetImage(texture_cache.FindImage(mrt1_desc, true));

    ScopeMarkerBegin(fmt::format("Resolve:MRT0={:#x}:MRT1={:#x}",
                                 Regs().color_buffers[0].Address(),
                                 Regs().color_buffers[1].Address()));
    runtime.ResolveImage(&mrt0_image, &mrt1_image, mrt0_desc.view_info.range,
                         mrt1_desc.view_info.range);
    ScopeMarkerEnd();
}

void Rasterizer::DepthStencilCopy(bool is_depth, bool is_stencil) {
    auto& regs = Regs();

    auto read_desc = VideoCore::TextureCache::ImageDesc(
        regs.depth_buffer, regs.depth_view, regs.depth_control,
        regs.depth_htile_data_base.GetAddress(), DbExtent(), false);
    auto write_desc = VideoCore::TextureCache::ImageDesc(
        regs.depth_buffer, regs.depth_view, regs.depth_control,
        regs.depth_htile_data_base.GetAddress(), DbExtent(), true);

    auto& read_image = texture_cache.GetImage(texture_cache.FindImage(read_desc));
    auto& write_image = texture_cache.GetImage(texture_cache.FindImage(write_desc));

    VideoCore::SubresourceRange sub_range;
    sub_range.base.layer = Regs().depth_view.slice_start;
    sub_range.extent.layers = Regs().depth_view.NumSlices() - sub_range.base.layer;

    ScopeMarkerBegin(fmt::format(
        "DepthStencilCopy:DR={:#x}:SR={:#x}:DW={:#x}:SW={:#x}", regs.depth_buffer.DepthAddress(),
        regs.depth_buffer.StencilAddress(), regs.depth_buffer.DepthWriteAddress(),
        regs.depth_buffer.StencilWriteAddress()));

    runtime.CopyDepthStencil(&read_image, &write_image, sub_range);

    ScopeMarkerEnd();
}

void Rasterizer::FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds) {
    DrainDrawPipe();
    if (!is_gds) NoteSotcProducer(address, num_bytes, 0, scheduler.CurrentTick(), "PM4 fill");
    ASSERT_MSG(address % 4 == 0 && num_bytes % 4 == 0,
               "FillBuffer address and size must be a multiple of 4 bytes");
    if (!is_gds) {
        texture_cache.ClearMeta(address);
        if (num_bytes == 0) {
            return; // bbport: nothing to fill; no empty blit
        }
        if (!buffer_cache.IsRegionGpuModified(address, num_bytes)) {
            u32* buffer = std::bit_cast<u32*>(address);
            std::fill(buffer, buffer + (num_bytes / sizeof(u32)), value);
            return;
        }
    }
    const auto [buffer, offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (is_gds) {
            return {buffer_cache.GetGdsBuffer(), address};
        }
        VideoCore::BufferCache::SetCurrentWriteTag(0xF111B0FFULL);
        return buffer_cache.ObtainBuffer(address, num_bytes, true, false, true,
                                         BbArenaRuns::Caller::Fill);
    }();
    if (num_bytes == 0) {
        return; // GDS: nothing to fill
    }
    runtime.FillBuffer(*buffer, offset, num_bytes, value);
}

void Rasterizer::CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds) {
    DrainDrawPipe();
    if (!dst_gds) NoteSotcProducer(dst, num_bytes, 0, scheduler.CurrentTick(), "PM4 copy");
    if (num_bytes == 0) {
        return; // bbport: nothing to copy; no empty blit
    }
    if (!dst_gds && !buffer_cache.IsRegionGpuModified(dst, num_bytes)) {
        if (!src_gds && !buffer_cache.IsRegionGpuModified(src, num_bytes) &&
            !texture_cache.FindImageFromRange(src, num_bytes)) {
            // Both buffers were not transferred to GPU yet. Can safely copy in host memory.
            std::memcpy(std::bit_cast<void*>(dst), std::bit_cast<void*>(src), num_bytes);
            return;
        }
    }
    texture_cache.InvalidateMemoryFromGPU(dst, num_bytes);
    const auto* gds_buffer = buffer_cache.GetGdsBuffer();
    const auto [src_buffer, src_offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (src_gds) {
            return {gds_buffer, src};
        }
        return buffer_cache.ObtainBuffer(src, num_bytes, false, true, true,
                                         BbArenaRuns::Caller::Copy);
    }();
    const auto [dst_buffer, dst_offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (dst_gds) {
            return {gds_buffer, dst};
        }
        VideoCore::BufferCache::SetCurrentWriteTag(0xC09AB0FFULL);
        return buffer_cache.ObtainBuffer(dst, num_bytes, true, true, true,
                                         BbArenaRuns::Caller::Copy);
    }();
    const VideoCore::BufferCopy copy = {
        .src_offset = src_offset,
        .dst_offset = dst_offset,
        .size = num_bytes,
    };
    runtime.CopyBuffer(*src_buffer, *dst_buffer, std::span{&copy, 1});
}

u32 Rasterizer::ReadDataFromGds(u32 gds_offset) {
    DrainDrawPipe();
    auto* gds_buf = buffer_cache.GetGdsBuffer();
    u32 value;
    std::memcpy(&value, gds_buf->mapped_data.data() + gds_offset, sizeof(u32));
    return value;
}

bool Rasterizer::InvalidateMemory(VAddr addr, u64 size, bool assume_locks) {
    DrainDrawPipe();
    if (!IsMapped(addr, size)) {
        // Not GPU mapped memory, can skip invalidation logic entirely.
        return false;
    }
    buffer_cache.InvalidateMemory(addr, size, assume_locks);
    texture_cache.InvalidateMemory(addr, size);
    return true;
}

bool Rasterizer::OnWriteFault(VAddr addr, bool assume_locks) {
    DrainDrawPipe();
    if (!InvalidateMemory(addr, 8, assume_locks)) {
        return false;
    }
    buffer_cache.ExtendWriteFault(addr);
    return true;
}

bool Rasterizer::ReadMemory(VAddr addr, u64 size, bool assume_locks) {
    DrainDrawPipe();
    if (!IsMapped(addr, size)) {
        // Not GPU mapped memory, can skip invalidation logic entirely.
        return false;
    }
    buffer_cache.ReadMemory(addr, size, false, assume_locks);
    return true;
}

void Rasterizer::ProcessDownloadImages() {
    DrainDrawPipe();
    texture_cache.ProcessDownloadImages();
}

bool Rasterizer::IsMapped(VAddr addr, u64 size) {
    if (size == 0) {
        // There is no memory, so not mapped.
        return false;
    }
    if (static_cast<u64>(addr) > std::numeric_limits<u64>::max() - size) {
        // Memory range wrapped the address space, cannot be mapped.
        return false;
    }
    const auto range = decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);

    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    return boost::icl::contains(mapped_ranges, range);
}

void Rasterizer::MapMemory(VAddr addr, u64 size) {
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges += decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
        ++mapped_ranges_epoch;
    }
}

void Rasterizer::RegisterMemory(VAddr addr, u64 size) {
    page_manager.OnGpuMap(addr, size);
}

void Rasterizer::UnmapMemory(VAddr addr, u64 size) {
    DrainDrawPipe();
    buffer_cache.InvalidateMemory(addr, size);
    texture_cache.UnmapMemory(addr, size);
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges -= decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
        ++mapped_ranges_epoch;
    }
}

Metal::Draw::DrawState Rasterizer::UpdateDynamicState(const GraphicsPipeline* pipeline,
                                                      const bool is_indexed,
                                                      const RenderState& state) const {
    UpdateViewportScissorState();
    UpdateDepthStencilState();
    UpdatePrimitiveState(is_indexed);
    UpdateRasterizationState();
    UpdateColorBlendingState(pipeline);

    // The draw helper takes the whole state with each draw (DynamicState::CommitWith keeps it
    // current); tests of a depth or stencil aspect the pass lacks are off.
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetAttachments(state.has_depth, state.has_stencil);
    static const bool diagnose_tests = std::getenv("SOTC_DIAG_FRAGMENT_TESTS") != nullptr;
    const bool geometry_test = diagnose_tests && state.num_colors == 7 && state.colors[0].texture;
    if (geometry_test) {
        dynamic_state.SetDepthCompareOp(vk::CompareOp::eAlways);
        dynamic_state.SetStencilTestEnabled(false);
    }
    Metal::Draw::DrawState draw_state;
    dynamic_state.CommitWith(scheduler.GetDepthStencilCache(),
                             [&](const Metal::Draw::DrawState& s) { draw_state = s; });
    draw_state.target_width = state.width;
    draw_state.target_height = state.height;
    if (geometry_test) {
        draw_state.cull = Metal::CullMode::None;
        draw_state.cull_all = false;
    }
    return draw_state;
}

void Rasterizer::UpdateViewportScissorState() const {
    const auto& regs = Regs();

    const auto combined_scissor_value_tl = [](s16 scr, s16 win, s16 gen, s16 win_offset) {
        return std::max({scr, s16(win + win_offset), s16(gen + win_offset)});
    };
    const auto combined_scissor_value_br = [](s16 scr, s16 win, s16 gen, s16 win_offset) {
        return std::min({scr, s16(win + win_offset), s16(gen + win_offset)});
    };
    const bool enable_offset = !regs.window_scissor.window_offset_disable;

    AmdGpu::Scissor scsr{};
    scsr.top_left_x = combined_scissor_value_tl(
        regs.screen_scissor.top_left_x, s16(regs.window_scissor.top_left_x),
        s16(regs.generic_scissor.top_left_x),
        enable_offset ? regs.window_offset.window_x_offset : 0);
    scsr.top_left_y = combined_scissor_value_tl(
        regs.screen_scissor.top_left_y, s16(regs.window_scissor.top_left_y),
        s16(regs.generic_scissor.top_left_y),
        enable_offset ? regs.window_offset.window_y_offset : 0);
    scsr.bottom_right_x = combined_scissor_value_br(
        regs.screen_scissor.bottom_right_x, regs.window_scissor.bottom_right_x,
        regs.generic_scissor.bottom_right_x,
        enable_offset ? regs.window_offset.window_x_offset : 0);
    scsr.bottom_right_y = combined_scissor_value_br(
        regs.screen_scissor.bottom_right_y, regs.window_scissor.bottom_right_y,
        regs.generic_scissor.bottom_right_y,
        enable_offset ? regs.window_offset.window_y_offset : 0);

    boost::container::static_vector<vk::Viewport, AmdGpu::NUM_VIEWPORTS> viewports;
    boost::container::static_vector<vk::Rect2D, AmdGpu::NUM_VIEWPORTS> scissors;

    if (regs.polygon_control.enable_window_offset &&
        (regs.window_offset.window_x_offset != 0 || regs.window_offset.window_y_offset != 0)) {
        LOG_ERROR(Render_Vulkan,
                  "PA_SU_SC_MODE_CNTL.VTX_WINDOW_OFFSET_ENABLE support is not yet implemented.");
    }

    const auto& vp_ctl = regs.viewport_control;
    for (u32 i = 0; i < AmdGpu::NUM_VIEWPORTS; i++) {
        const auto& vp = regs.viewports[i];
        const auto& vp_d = regs.viewport_depths[i];
        if (vp.xscale == 0) {
            continue;
        }

        const auto zoffset = vp_ctl.zoffset_enable ? vp.zoffset : 0.f;
        const auto zscale = vp_ctl.zscale_enable ? vp.zscale : 1.f;

        vk::Viewport viewport{};

        // https://gitlab.freedesktop.org/mesa/mesa/-/blob/209a0ed/src/amd/vulkan/radv_pipeline_graphics.c#L688-689
        // https://gitlab.freedesktop.org/mesa/mesa/-/blob/209a0ed/src/amd/vulkan/radv_cmd_buffer.c#L3103-3109
        // When the clip space is ranged [-1...1], the zoffset is centered.
        // By reversing the above viewport calculations, we get the following:
        if (regs.clipper_control.clip_space == AmdGpu::ClipSpace::MinusWToW) {
            viewport.minDepth = zoffset - zscale;
            viewport.maxDepth = zoffset + zscale;
        } else {
            viewport.minDepth = zoffset;
            viewport.maxDepth = zoffset + zscale;
        }

        // Metal has no unrestricted depth range (nor had MoltenVK): restrict to [0, 1].
        viewport.minDepth = std::max(viewport.minDepth, 0.f);
        viewport.maxDepth = std::min(viewport.maxDepth, 1.f);

        if (regs.IsClipDisabled()) {
            // In case if clipping is disabled we patch the shader to convert vertex position
            // from screen space coordinates to NDC by defining a render space as full hardware
            // window range [0..16383, 0..16383] and setting the viewport to its size.
            viewport.x = 0.f;
            viewport.y = 0.f;
            // Metal's (and MoltenVK's) largest viewport is 16384.
            viewport.width = float(16_KB);
            viewport.height = float(16_KB);
        } else {
            const auto xoffset = vp_ctl.xoffset_enable ? vp.xoffset : 0.f;
            const auto xscale = vp_ctl.xscale_enable ? vp.xscale : 1.f;
            const auto yoffset = vp_ctl.yoffset_enable ? vp.yoffset : 0.f;
            const auto yscale = vp_ctl.yscale_enable ? vp.yscale : 1.f;

            // bbport: sub-pixel jitter of scene geometry for the temporal upscaler; the same
            // shift as jittering the projection.
            viewport.x = (xoffset - xscale) * target_scale[0] + draw_jitter[0];
            viewport.y = (yoffset - yscale) * target_scale[1] + draw_jitter[1];
            viewport.width = xscale * 2.0f * target_scale[0];
            viewport.height = yscale * 2.0f * target_scale[1];
        }

        viewports.push_back(viewport);

        auto vp_scsr = scsr;
        if (regs.mode_control.vport_scissor_enable) {
            vp_scsr.top_left_x =
                std::max(vp_scsr.top_left_x, s16(regs.viewport_scissors[i].top_left_x));
            vp_scsr.top_left_y =
                std::max(vp_scsr.top_left_y, s16(regs.viewport_scissors[i].top_left_y));
            vp_scsr.bottom_right_x = std::min(AmdGpu::Scissor::Clamp(vp_scsr.bottom_right_x),
                                              regs.viewport_scissors[i].bottom_right_x);
            vp_scsr.bottom_right_y = std::min(AmdGpu::Scissor::Clamp(vp_scsr.bottom_right_y),
                                              regs.viewport_scissors[i].bottom_right_y);
        }
        if (target_scale[0] != 1.0f || target_scale[1] != 1.0f) {
            const auto scale = [](s32 v, float f) { return s32(std::lround(float(v) * f)); };
            const s32 x0 = scale(vp_scsr.top_left_x, target_scale[0]);
            const s32 y0 = scale(vp_scsr.top_left_y, target_scale[1]);
            const s32 x1 = scale(vp_scsr.top_left_x + s32(vp_scsr.GetWidth()), target_scale[0]);
            const s32 y1 = scale(vp_scsr.top_left_y + s32(vp_scsr.GetHeight()), target_scale[1]);
            scissors.push_back({
                .offset = {x0, y0},
                .extent = {u32(std::max(x1 - x0, 0)), u32(std::max(y1 - y0, 0))},
            });
        } else {
            scissors.push_back({
                .offset = {vp_scsr.top_left_x, vp_scsr.top_left_y},
                .extent = {vp_scsr.GetWidth(), vp_scsr.GetHeight()},
            });
        }
    }

    if (viewports.empty()) {
        // Vulkan requires providing at least one viewport.
        constexpr vk::Viewport empty_viewport = {
            .x = -1.0f,
            .y = -1.0f,
            .width = 1.0f,
            .height = 1.0f,
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        constexpr vk::Rect2D empty_scissor = {
            .offset = {0, 0},
            .extent = {1, 1},
        };
        viewports.push_back(empty_viewport);
        scissors.push_back(empty_scissor);
    }

    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetViewports(viewports);
    dynamic_state.SetScissors(scissors);
}

void Rasterizer::UpdateDepthStencilState() const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();

    const auto depth_test_enabled =
        regs.depth_control.depth_enable && regs.depth_buffer.DepthValid();
    dynamic_state.SetDepthTestEnabled(depth_test_enabled);
    if (depth_test_enabled) {
        dynamic_state.SetDepthWriteEnabled(regs.depth_control.depth_write_enable &&
                                           !regs.depth_render_control.depth_clear_enable);
        dynamic_state.SetDepthCompareOp(LiverpoolToVK::CompareOp(regs.depth_control.depth_func));
    }

    const auto depth_bounds_test_enabled = regs.depth_control.depth_bounds_enable;
    dynamic_state.SetDepthBoundsTestEnabled(depth_bounds_test_enabled);
    if (depth_bounds_test_enabled) {
        dynamic_state.SetDepthBounds(regs.depth_bounds_min, regs.depth_bounds_max);
    }

    const auto depth_bias_enabled = regs.polygon_control.NeedsBias();
    dynamic_state.SetDepthBiasEnabled(depth_bias_enabled);
    if (depth_bias_enabled) {
        const bool front = regs.polygon_control.enable_polygon_offset_front;
        dynamic_state.SetDepthBias(
            front ? regs.poly_offset.front_offset : regs.poly_offset.back_offset,
            regs.poly_offset.depth_bias,
            (front ? regs.poly_offset.front_scale : regs.poly_offset.back_scale) / 16.f);
    }

    const auto stencil_test_enabled =
        regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid();
    dynamic_state.SetStencilTestEnabled(stencil_test_enabled);
    if (stencil_test_enabled) {
        const StencilOps front_ops{
            .fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_fail_front),
            .pass_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zpass_front),
            .depth_fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zfail_front),
            .compare_op = LiverpoolToVK::CompareOp(regs.depth_control.stencil_ref_func),
        };
        const StencilOps back_ops = regs.depth_control.backface_enable ? StencilOps{
            .fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_fail_back),
            .pass_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zpass_back),
            .depth_fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zfail_back),
            .compare_op = LiverpoolToVK::CompareOp(regs.depth_control.stencil_bf_func),
        } : front_ops;
        dynamic_state.SetStencilOps(front_ops, back_ops);

        const bool stencil_clear = regs.depth_render_control.stencil_clear_enable;
        const auto front = regs.stencil_ref_front;
        const auto back =
            regs.depth_control.backface_enable ? regs.stencil_ref_back : regs.stencil_ref_front;
        // GCN REPLACE_OP writes DB_STENCILREFMASK.STENCILOPVAL, so a face whose stencil ops
        // include ReplaceOp takes its Vulkan reference from op_val.
        const auto& sc = regs.stencil_control;
        const auto uses_op_val = [](AmdGpu::StencilFunc fail, AmdGpu::StencilFunc zpass,
                                    AmdGpu::StencilFunc zfail) {
            return fail == AmdGpu::StencilFunc::ReplaceOp ||
                   zpass == AmdGpu::StencilFunc::ReplaceOp ||
                   zfail == AmdGpu::StencilFunc::ReplaceOp;
        };
        const bool front_op =
            uses_op_val(sc.stencil_fail_front, sc.stencil_zpass_front, sc.stencil_zfail_front);
        const bool back_op =
            regs.depth_control.backface_enable
                ? uses_op_val(sc.stencil_fail_back, sc.stencil_zpass_back, sc.stencil_zfail_back)
                : front_op;
        const auto ref_conflict = [](AmdGpu::CompareFunc func, const AmdGpu::StencilRefMask& ref) {
            return func != AmdGpu::CompareFunc::Always && func != AmdGpu::CompareFunc::Never &&
                   ref.stencil_test_val != ref.stencil_op_val;
        };
        if ((front_op && ref_conflict(regs.depth_control.stencil_ref_func, front)) ||
            (back_op && regs.depth_control.backface_enable &&
             ref_conflict(regs.depth_control.stencil_bf_func, back))) {
            LOG_WARNING(Render_Vulkan, "Stencil test requires test_val while ReplaceOp requires "
                                       "op_val; the stencil test will use op_val");
        }
        dynamic_state.SetStencilReferences(front_op ? front.stencil_op_val : front.stencil_test_val,
                                           back_op ? back.stencil_op_val : back.stencil_test_val);
        dynamic_state.SetStencilWriteMasks(!stencil_clear ? front.stencil_write_mask : 0U,
                                           !stencil_clear ? back.stencil_write_mask : 0U);
        dynamic_state.SetStencilCompareMasks(front.stencil_mask, back.stencil_mask);
    }
}

void Rasterizer::UpdatePrimitiveState(const bool is_indexed) const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();

    const auto is_list_topology = [](const AmdGpu::PrimitiveType type) {
        const auto topology = LiverpoolToVK::PrimitiveType(type);
        return topology == vk::PrimitiveTopology::ePointList ||
               topology == vk::PrimitiveTopology::eLineList ||
               topology == vk::PrimitiveTopology::eTriangleList ||
               topology == vk::PrimitiveTopology::eLineListWithAdjacency ||
               topology == vk::PrimitiveTopology::eTriangleListWithAdjacency;
    };
    const auto is_patch_list_topology = [](const AmdGpu::PrimitiveType type) {
        // Quad and rect lists are emulated using tessellation.
        return type == AmdGpu::PrimitiveType::PatchPrimitive ||
               type == AmdGpu::PrimitiveType::QuadList || type == AmdGpu::PrimitiveType::RectList;
    };

    // What MoltenVK reported (VK_EXT_primitive_topology_list_restart): restart in lists, not in
    // patch lists.
    constexpr bool list_restart = true, patch_list_restart = false;
    const auto prim_restart =
        (regs.enable_primitive_restart & 1) != 0 &&
        (list_restart || !is_list_topology(regs.primitive_type)) &&
        (patch_list_restart || !is_patch_list_topology(regs.primitive_type));
    ASSERT_MSG(!is_indexed || !prim_restart || regs.primitive_restart_index == 0xFFFF ||
                   regs.primitive_restart_index == 0xFFFFFFFF,
               "Primitive restart index other than -1 is not supported yet");

    const auto cull_mode = LiverpoolToVK::IsPrimitiveCulled(regs.primitive_type)
                               ? LiverpoolToVK::CullMode(regs.polygon_control.CullingMode())
                               : vk::CullModeFlagBits::eNone;
    const auto front_face = LiverpoolToVK::FrontFace(regs.polygon_control.front_face);

    dynamic_state.SetPrimitiveRestartEnabled(prim_restart);
    dynamic_state.SetRasterizerDiscardEnabled(regs.clipper_control.dx_rasterization_kill);
    dynamic_state.SetCullMode(cull_mode);
    dynamic_state.SetFrontFace(front_face);
}

void Rasterizer::UpdateRasterizationState() const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetLineWidth(regs.line_control.Width());
}

void Rasterizer::UpdateColorBlendingState(const GraphicsPipeline* pipeline) const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetBlendConstants(regs.blend_constants);
    dynamic_state.SetColorWriteMasks(pipeline->GetGraphicsKey().write_masks);
    dynamic_state.SetAttachmentFeedbackLoopEnabled(attachment_feedback_loop);
}

void Rasterizer::ScopeMarkerBegin(const std::string_view& str, bool from_guest) {
    DrainDrawPipe();
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    scheduler.PushDebugGroup(std::string(str));
}

void Rasterizer::ScopeMarkerEnd(bool from_guest) {
    DrainDrawPipe();
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    scheduler.PopDebugGroup();
}

void Rasterizer::ScopedMarkerInsert(const std::string_view& str, bool from_guest) {
    DrainDrawPipe();
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    scheduler.InsertDebugLabel(std::string(str));
}

void Rasterizer::ScopedMarkerInsertColor(const std::string_view& str, const u32 color,
                                         bool from_guest) {
    DrainDrawPipe();
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    // Metal debug groups have no color.
    (void)color;
    scheduler.InsertDebugLabel(std::string(str));
}

std::thread::id Rasterizer::GetGpuCommandProcessorThread() {
    return liverpool->GetGpuCommandProcessorThread();
}

#ifdef __linux__
u32 Rasterizer::GetGpuCommandProcessorThreadId() {
    return liverpool->GetGpuCommandProcessorThreadId();
}
#endif

} // namespace Vulkan

namespace Vulkan {

// bbport: with BB_PASS_LOG=<file>, BB_PASS_LABELS=1 logs every render pass (size, targets,
// shaders) under its numbered command buffer, in recording order: the k-th render encoder of
// Metal command buffer "cb#N" in a Metal System Trace is the k-th pass logged for N
// (tools/pass_trace.py). BB_PASS_LABELS=2 also ends the pass after every draw, so each draw gets
// its own encoder (GPU time per draw; diagnostic only, the extra pass breaks cost time).
static int PassLabels() {
    static const int mode = [] {
        const char* env = std::getenv("BB_PASS_LABELS");
        return env ? std::atoi(env) : 0;
    }();
    return mode;
}

void Rasterizer::MarkPass(const GraphicsPipeline* pipeline, const RenderState& state) {
    const bool pass_labels = PassLabels() != 0 && BbPassLog::Enabled();
    auto* profiler = GpuProfiler::Get();
    if ((!profiler && !pass_labels) || !scheduler.WillBeginRendering(state)) {
        return;
    }
    if (pass_labels) {
        std::string targets;
        for (u32 cb = 0; cb < state.num_colors; ++cb) {
            targets += cb_descs[cb].first
                           ? vk::to_string(texture_cache.GetImage(cb_descs[cb].first).info.pixel_format)
                           : std::string{"-"};
            targets += ' ';
        }
        const auto* ps_stage = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        auto name = std::make_shared<std::string>(fmt::format(
            "pass {}x{} [{}] depth {} vs {:016x} ps {:016x}", state.width, state.height, targets,
            db_desc.first ? vk::to_string(texture_cache.GetImage(db_desc.first).info.pixel_format)
                          : std::string{"-"},
            pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash, ps_stage ? ps_stage->pgm_hash : 0));
        // Commands recorded now go into the submission that signals the current tick.
        scheduler.Record([name, tick = scheduler.CurrentTick()](Metal::Encoder& encoder) {
            BbPassLog::Pass(tick, *name);
            encoder.SetNextRenderPassLabel(*name);
        });
        if (!profiler) {
            return;
        }
    }
    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    std::array<u64, AmdGpu::NUM_COLOR_BUFFERS + 6> parts{};
    parts[0] = state.width | u64(state.height) << 32;
    parts[1] = vs.pgm_hash;
    parts[2] = ps ? ps->pgm_hash : 0;
    parts[3] = db_desc.first ? u64(texture_cache.GetImage(db_desc.first).info.pixel_format) : 0;
    for (u32 cb = 0; cb < state.num_colors && cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        parts[4 + cb] = cb_descs[cb].first
                            ? u64(texture_cache.GetImage(cb_descs[cb].first).info.pixel_format) + 1
                            : 0;
    }
    const u64 key = XXH3_64bits(parts.data(), sizeof(parts));
    profiler->MarkRender(key, [&] {
        std::string targets;
        for (u32 cb = 0; cb < state.num_colors; ++cb) {
            targets += cb_descs[cb].first
                           ? vk::to_string(texture_cache.GetImage(cb_descs[cb].first).info.pixel_format)
                           : std::string{"-"};
            targets += ' ';
        }
        return fmt::format("pass {}x{} [{}] depth {} vs {:016x} ps {:016x}", state.width,
                           state.height, targets,
                           db_desc.first ? vk::to_string(
                                               texture_cache.GetImage(db_desc.first).info.pixel_format)
                                         : std::string{"-"},
                           vs.pgm_hash, ps ? ps->pgm_hash : 0);
    });
}

void Rasterizer::NoteFrameStart() {
    if (auto* profiler = GpuProfiler::Get()) {
        profiler->BeginFrame();
    }
    const u64 frame = BbStats::gpu_frames.fetch_add(1, std::memory_order_relaxed) + 1;
    if (const char* path = DrawWorkloadLog()) {
        GetDrawWorkload().NextFrame(frame, path);
    }
    Metal::EncoderStatsFrame(); // BB_ENCODER_STATS
    // BB_BUFFER_STATS=1: how many earlier frames the GPU has not finished when the GPU thread
    // starts a frame — the lag that decides whether guest memory can be read in place.
    static const bool stats = [] {
        const char* value = std::getenv("BB_BUFFER_STATS");
        return value && value[0] == '1';
    }();
    if (!stats) {
        return;
    }
    static std::array<u64, 16> frame_ticks{};
    static std::array<u64, 17> lag_histogram{};
    u32 lag = 0;
    for (u32 back = 1; back < frame_ticks.size() && back < frame; ++back) {
        const u64 tick = frame_ticks[(frame - back) % frame_ticks.size()];
        if (tick && !scheduler.IsFree(tick)) {
            lag = back;
        }
    }
    ++lag_histogram[lag];
    frame_ticks[frame % frame_ticks.size()] = scheduler.CurrentTick();
    if (frame % 600 == 0) {
        std::printf("GPU lag at frame start (frames not finished: count):");
        for (u32 i = 0; i < lag_histogram.size(); ++i) {
            if (lag_histogram[i]) {
                std::printf(" %u:%llu", i, static_cast<unsigned long long>(lag_histogram[i]));
            }
        }
        std::printf("\n");
        lag_histogram = {};
    }
}

} // namespace Vulkan
