// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the Metal pipeline states of the game's pipelines (mtl_pipeline_build.h). Moved from
// the M1 shadow builder (mtl_shadow.mm Graphics/Compute), which followed Huax-1839's
// PipelineCache (TessellationShaders, GeometryShaders).

#import <Metal/Metal.h>

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <fmt/format.h>

#include "common/logging/log.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/renderer_metal/mtl_geometry.h"
#include "video_core/renderer_metal/mtl_pipeline_build.h"
#include "video_core/renderer_metal/mtl_spirv_geometry.h"
#include "video_core/renderer_metal/mtl_spirv_inputs.h"
#include "video_core/renderer_metal/mtl_spirv_pervertex.h"
#include "video_core/renderer_metal/mtl_spirv_rectlist.h"

namespace Metal {

namespace {
using Stage = ::Shader::SwStage;
using Kind = CompileVariant::Kind;
using Modules = std::span<const ShaderModule* const, Vulkan::MaxShaderStages>;

// Legacy env escape hatch: SOTC_SPLIT_PACKED=0 falls back to opt-in pairs only.
bool SplitPackedVaryingsEnabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("SOTC_SPLIT_PACKED");
        return !v || v[0] != '0';
    }();
    return enabled;
}

bool HwInterpEnabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("SOTC_HW_INTERP");
        return !v || v[0] != '0';
    }();
    return enabled;
}

bool UsePackedMaterialVaryings(u64 vertex, u64 fragment) {
    static const bool terrain = std::getenv("SOTC_PROBE_PACKED_TERRAIN") != nullptr;
    static const bool facade = std::getenv("SOTC_PROBE_PACKED_FACADE") != nullptr;
    return (terrain && vertex == 0xf98a78ea && fragment == 0xc7c25a9a) ||
           (facade && vertex == 0x15518672 && fragment == 0x78d8beef);
}

const ShaderModule* ModuleOf(Modules modules, Stage stage) {
    return modules[static_cast<u32>(stage)];
}
} // namespace

ShaderModule::ShaderModule(std::vector<u32> spirv_, u64 hash_, u64 guest_hash_)
    : spirv{std::move(spirv_)}, hash{hash_}, guest_hash{guest_hash_} {}

ShaderModule::~ShaderModule() = default;

PipelineFactory::PipelineFactory(Device& device, std::filesystem::path cache_dir)
    : compiler{device, std::move(cache_dir)}, psos{device, compiler.CacheDir()},
      pass_through{std::make_unique<Geometry::PassThroughCache>(device)} {}

PipelineFactory::~PipelineFactory() = default;

const CompiledShader* PipelineFactory::Plain(const ShaderModule& module, const char* what) {
    std::call_once(module.plain_once, [&] {
        auto result = compiler.Compile(module.spirv, module.hash, what);
        if (result.status == CompileStatus::Ok) {
            module.plain = std::move(result.shader);
        }
    });
    return module.plain.get();
}

const CompiledShader* PipelineFactory::RectVertex(const ShaderModule& module, std::string& error) {
    // RectList: the vertex shader rewritten to emit two triangles per rectangle (MoltenVK
    // emulated it with a tessellation control shader instead). Failures are remembered.
    std::call_once(module.rect_once, [&] {
        const auto rewrite = RewriteRectListVertex(module.spirv);
        if (!rewrite.ok) {
            LOG_WARNING(Render, "Rect list vertex shader {:#x} not rewritable: {}", module.hash,
                        rewrite.error);
            return;
        }
        auto result = compiler.Compile(rewrite.spirv, module.hash ^ 0x5265637443ull, "rect");
        if (result.status == CompileStatus::Ok) {
            module.rect = std::move(result.shader);
        }
    });
    if (!module.rect) {
        error = "the rect list vertex shader has no Metal form";
    }
    return module.rect.get();
}

const CompiledShader* PipelineFactory::Variant(const ShaderModule& module,
                                               const CompileVariant& variant) {
    std::scoped_lock lock{module.variant_mutex};
    for (const auto& [known, shader] : module.variants) {
        if (known == variant) {
            return shader.get();
        }
    }
    // A failed variant is remembered (null) like a compiled one.
    auto result = compiler.Compile(module.spirv, module.hash, "variant", variant);
    auto& made = module.variants.emplace_back(variant, std::move(result.shader));
    return made.second.get();
}

const CompiledShader* PipelineFactory::FragmentFor(const ShaderModule& fs_module,
                                                   const ShaderModule& vs_module,
                                                   std::string& error, bool early_fragment_tests) {
    const CompiledShader* fs = early_fragment_tests
        ? Variant(fs_module, {.early_fragment_tests = true})
        : Plain(fs_module, "fragment");
    if (!fs) {
        error = "the fragment shader did not compile";
        return nullptr;
    }
    const std::optional<u64> written = OutputLocations(vs_module.spirv);
    if (!written) {
        return fs; // outputs of unknown locations: assume they match
    }
    u64 unwritten = 0;
    for (const StageInput& input : fs->stage_inputs) {
        if (input.location < 64 && !(*written & (u64(1) << input.location))) {
            unwritten |= u64(1) << input.location;
        }
    }
    if (unwritten == 0) {
        return fs;
    }
    if (early_fragment_tests) {
        const auto* rewritten = Variant(fs_module, {.unwritten_locations = unwritten,
                                                    .early_fragment_tests = true});
        if (!rewritten) {
            error = "the early fragment shader with unwritten inputs zeroed did not compile";
        }
        return rewritten;
    }
    std::scoped_lock lock{fs_module.variant_mutex};
    for (const auto& [mask, shader] : fs_module.zeroed) {
        if (mask == unwritten) {
            if (!shader) {
                error = "the fragment shader with its unwritten inputs zeroed did not compile";
            }
            return shader.get();
        }
    }
    // A failed rewrite or compile is remembered (null) like a compiled one.
    auto& made = fs_module.zeroed.emplace_back(unwritten, nullptr);
    const auto rewrite = ZeroUnwrittenInputs(fs_module.spirv, unwritten);
    if (!rewrite.ok) {
        LOG_WARNING(Render, "Fragment shader {:#x}: inputs {:#x} not written by vertex shader "
                    "{:#x} and not rewritable: {}", fs_module.hash, unwritten, vs_module.hash,
                    rewrite.error);
    } else {
        auto result = compiler.Compile(rewrite.spirv, fs_module.hash ^ (unwritten * 0x9E3779B97F4A7C15ull),
                                       "fragment (unwritten inputs zeroed)");
        if (result.status == CompileStatus::Ok) {
            made.second = std::move(result.shader);
            LOG_INFO(Render, "Fragment shader {:#x}: inputs {:#x} not written by vertex shader "
                     "{:#x} read as zero", fs_module.hash, unwritten, vs_module.hash);
        }
    }
    if (!made.second) {
        error = "the fragment shader with its unwritten inputs zeroed did not compile";
    }
    return made.second.get();
}

GraphicsPsos PipelineFactory::BuildGraphics(const Vulkan::GraphicsPipelineKey& key,
                                            Modules modules,
                                            std::span<const VertexAttribute> attributes,
                                            bool clip_emulation_fragment) {
    GraphicsPsos result;
    @autoreleasepool { // pipeline-creation threads drain no pool of their own
        const bool tessellated = ModuleOf(modules, Stage::TessellationControl) ||
                                 ModuleOf(modules, Stage::TessellationEval);
        if (tessellated && ModuleOf(modules, Stage::Geometry)) {
            // LsHsEsGs: the evaluation shader is compiled as an export shader (ES ring, no
            // position), so it cannot be the post-tessellation vertex function; skip the draws.
            result.error = "tessellation with a geometry shader has no Metal path";
        } else if (tessellated) {
            result = TessellationPsos(key, modules, attributes);
        } else if (ModuleOf(modules, Stage::Geometry)) {
            result = GeometryPsos(key, modules, attributes);
        } else if (key.prim_type == AmdGpu::PrimitiveType::QuadList) {
            result.error = "quad lists have no Metal pipeline";
        } else if (clip_emulation_fragment) {
            result.error = "the clip-distance emulation fragment shader has no Metal form";
        } else if (const ShaderModule* vs_module = ModuleOf(modules, Stage::Vertex); !vs_module) {
            result.error = "no vertex shader";
        } else {
            const bool rect_list = key.prim_type == AmdGpu::PrimitiveType::RectList;
            const auto* fs_module = ModuleOf(modules, Stage::Fragment);
            const CompiledShader* vs = nullptr;
            const CompiledShader* fs = nullptr;
            u64 split_mask = 0;
            u32 byte_base = 0;
            u64 flat_mask = 0;
            u32 hw_base = 0;
            std::vector<HwInterpSlot> hw_slots;
            u64 unwritten = 0;
            bool legacy_split = false;
            if (!rect_list && fs_module) {
                if (SplitPackedVaryingsEnabled()) {
                    const PerVertexMaskInfo pv = InspectPerVertexInputs(fs_module->Spirv());
                    if (pv.ok && (pv.per_vertex_bitcast != 0 || pv.per_vertex_general != 0)) {
                        const std::optional<u64> written = OutputLocations(vs_module->Spirv());
                        if (written) {
                            unwritten = pv.all_inputs & ~*written;
                            const u32 vs_top =
                                *written ? static_cast<u32>(64 - std::countl_zero(*written)) : 0u;
                            const u32 candidate_base = std::max(vs_top, pv.top_input_loc);
                            if (HwInterpEnabled()) {
                                const HwInterpPlan plan = PlanPerVertexHwInterp(
                                    fs_module->Spirv(), *written, candidate_base);
                                if (plan.ok &&
                                    (!plan.hw_slots.empty() || plan.flat_locations != 0)) {
                                    const u64 fb_active =
                                        pv.per_vertex_bitcast & *written & plan.fallback_locations;
                                    const u32 hw_vecs =
                                        static_cast<u32>((plan.hw_slots.size() + 3) / 4);
                                    const u32 fb_base = candidate_base + hw_vecs;
                                    const u32 fb_needed =
                                        static_cast<u32>(std::popcount(fb_active)) * 4u;
                                    if (fb_base + fb_needed <= 31u) {
                                        flat_mask = plan.flat_locations;
                                        hw_base = plan.hw_base;
                                        hw_slots = std::move(plan.hw_slots);
                                        split_mask = fb_active;
                                        byte_base = fb_base;
                                    }
                                }
                            }
                            if (hw_slots.empty() && flat_mask == 0 && pv.per_vertex_bitcast != 0) {
                                const u64 active = pv.per_vertex_bitcast & *written;
                                const u32 needed = static_cast<u32>(std::popcount(active)) * 4u;
                                if (active != 0 && candidate_base + needed <= 31u) {
                                    split_mask = active;
                                    byte_base = candidate_base;
                                }
                            }
                        }
                    }
                } else if (UsePackedMaterialVaryings(vs_module->guest_hash,
                                                     fs_module->guest_hash)) {
                    legacy_split = true;
                }
            }
            if (legacy_split) {
                const CompileVariant packed{.split_packed_varyings = true};
                vs = Variant(*vs_module, packed);
                auto fragment = packed;
                fragment.early_fragment_tests = key.early_storage_fragment_tests;
                fs = Variant(*fs_module, fragment);
                if (!vs || !fs) {
                    result.error = "paired packed-varying shaders did not compile";
                }
            } else if (split_mask != 0 || flat_mask != 0 || !hw_slots.empty()) {
                vs = Variant(*vs_module, {.packed_locations = split_mask,
                                          .packed_byte_base = byte_base,
                                          .hw_interp_base = hw_base,
                                          .hw_slots = hw_slots});
                fs = Variant(*fs_module, {.packed_locations = split_mask,
                                          .packed_byte_base = byte_base,
                                          .flat_locations = flat_mask,
                                          .hw_interp_base = hw_base,
                                          .hw_slots = std::move(hw_slots),
                                          .unwritten_locations = unwritten,
                                          .early_fragment_tests = bool(key.early_storage_fragment_tests)});
                if (!vs || !fs) {
                    result.error = "paired packed-varying shaders did not compile";
                }
            } else {
                vs = rect_list ? RectVertex(*vs_module, result.error) : Plain(*vs_module, "vertex");
                if (!vs && result.error.empty()) {
                    result.error = "the vertex shader did not compile";
                }
                if (vs && fs_module) {
                    fs = FragmentFor(*fs_module, *vs_module, result.error,
                                     key.early_storage_fragment_tests);
                }
            }
            const bool ok = vs && (!fs_module || fs);
            if (ok) {
                result.render = psos.GetRenderPipeline(
                    key, vs, fs,
                    {.vertex_attributes = attributes, .rect_list_triangles = rect_list});
                result.rect_list = rect_list;
                if (!result.render) {
                    result.error = "the Metal pipeline state failed";
                }
            }
        }
    }
    return result;
}

GraphicsPsos PipelineFactory::TessellationPsos(const Vulkan::GraphicsPipelineKey& key,
                                               Modules modules,
                                               std::span<const VertexAttribute> attributes) {
    // The vertex shader as a kernel per index type, the control shader as a kernel, the
    // evaluation shader as the post-tessellation vertex function.
    GraphicsPsos result;
    const ShaderModule* vs_module = ModuleOf(modules, Stage::Vertex);
    const ShaderModule* tcs_module = ModuleOf(modules, Stage::TessellationControl);
    const ShaderModule* tes_module = ModuleOf(modules, Stage::TessellationEval);
    if (!vs_module || !tcs_module || !tes_module) {
        result.error = "a tessellation stage is missing";
        return result;
    }
    const auto tes_info = ReadTessellationInfo(tes_module->Spirv());
    const auto tcs_info = ReadTessellationInfo(tcs_module->Spirv());
    if ((tes_info.domain != TessDomain::Triangles && tes_info.domain != TessDomain::Quads) ||
        tes_info.point_mode) {
        result.error = "the tessellation domain or point mode is not possible in Metal";
        return result;
    }
    if (tcs_info.output_vertices == 0) {
        result.error = "the control shader declares no output vertices";
        return result;
    }
    TessellationInput input;
    input.vertex_attributes = attributes;
    bool ok = true;
    for (u32 index_type = 0; ok && index_type < 3; ++index_type) {
        input.vertex[index_type] =
            Variant(*vs_module, {.kind = Kind::TessVertex, .index_type = index_type});
        ok = input.vertex[index_type] != nullptr;
    }
    if (ok) {
        input.control = Variant(*tcs_module, {.kind = Kind::TessControl, .domain = tes_info.domain});
        input.eval = Variant(*tes_module,
                             {.kind = Kind::TessEval,
                              .output_vertices = tcs_info.output_vertices,
                              .patch_first = tcs_info.patch_first,
                              .patch_end = tcs_info.patch_end});
        ok = input.control && input.eval;
    }
    if (!ok) {
        result.error = "a tessellation shader variant did not compile";
        return result;
    }
    const CompiledShader* fs = nullptr;
    if (const ShaderModule* fs_module = ModuleOf(modules, Stage::Fragment)) {
        fs = Plain(*fs_module, "fragment");
        if (!fs) {
            result.error = "the fragment shader did not compile";
            return result;
        }
    }
    result.tessellation = psos.GetTessellationPipeline(key, input, fs);
    if (!result.tessellation) {
        result.error = "the tessellation pipeline states failed";
        return result;
    }
    result.render = result.tessellation->render;
    return result;
}

GraphicsPsos PipelineFactory::GeometryPsos(const Vulkan::GraphicsPipelineKey& key,
                                           Modules modules,
                                           std::span<const VertexAttribute> attributes) {
    // The export shader as a kernel per index type, the geometry shader as a kernel, a generated
    // pass-through vertex function (Metal has no geometry stage: always emulated).
    GraphicsPsos result;
    const ShaderModule* es_module = ModuleOf(modules, Stage::Vertex);
    const ShaderModule* gs_module = ModuleOf(modules, Stage::Geometry);
    if (!es_module || !gs_module) {
        result.error = "a geometry stage is missing";
        return result;
    }
    const auto analysis = AnalyzeGeometryShader(gs_module->Spirv());
    if (!analysis.ok) {
        result.error = analysis.error;
        return result;
    }
    const bool matches = (analysis.info.input == GsInputPrimitive::Points &&
                          key.prim_type == AmdGpu::PrimitiveType::PointList) ||
                         (analysis.info.input == GsInputPrimitive::Lines &&
                          key.prim_type == AmdGpu::PrimitiveType::LineList) ||
                         (analysis.info.input == GsInputPrimitive::Triangles &&
                          key.prim_type == AmdGpu::PrimitiveType::TriangleList);
    if (!matches) {
        result.error = "the primitive type differs from the geometry shader's input";
        return result;
    }
    GeometryPipelineInput input;
    input.vertex_attributes = attributes;
    bool ok = true;
    for (u32 index_type = 0; ok && index_type < 3; ++index_type) {
        input.es[index_type] =
            Variant(*es_module, {.kind = Kind::TessVertex, .index_type = index_type});
        ok = input.es[index_type] != nullptr;
    }
    if (ok) {
        CompileVariant variant{.kind = Kind::GeometryKernel};
        variant.es.stride = input.es[0]->tess_layout.output;
        variant.es.members = input.es[0]->tess_layout.members;
        input.gs = Variant(*gs_module, variant);
        ok = input.gs != nullptr;
    }
    if (!ok) {
        result.error = "a geometry shader variant did not compile";
        return result;
    }
    const CompiledShader* fs = nullptr;
    if (const ShaderModule* fs_module = ModuleOf(modules, Stage::Fragment)) {
        fs = Plain(*fs_module, "fragment");
        if (!fs) {
            result.error = "the fragment shader did not compile";
            return result;
        }
    }
    std::span<const StageInput> fs_inputs;
    if (fs) {
        fs_inputs = fs->stage_inputs;
    }
    input.pass_through = pass_through->Get(input.gs->geometry, fs_inputs,
                                           key.clip_space == AmdGpu::ClipSpace::MinusWToW,
                                           result.error);
    if (!input.pass_through) {
        if (result.error.empty()) {
            result.error = "the pass-through vertex function failed";
        }
        return result;
    }
    result.geometry = psos.GetGeometryPipeline(key, input, fs);
    if (!result.geometry) {
        result.error = "the geometry pipeline states failed";
        return result;
    }
    result.render = result.geometry->render;
    return result;
}

const ComputePipeline* PipelineFactory::BuildCompute(const Vulkan::ComputePipelineKey& key,
                                                     const ShaderModule& module,
                                                     std::string& error) {
    const ComputePipeline* pipeline = nullptr;
    @autoreleasepool { // pipeline-creation threads drain no pool of their own
        const CompiledShader* cs = Plain(module, "compute");
        pipeline = cs ? psos.GetComputePipeline(key, cs) : nullptr;
        if (!cs) {
            error = "the compute shader did not compile";
        } else if (!pipeline) {
            error = "the Metal pipeline state failed";
        }
    }
    return pipeline;
}

} // namespace Metal
