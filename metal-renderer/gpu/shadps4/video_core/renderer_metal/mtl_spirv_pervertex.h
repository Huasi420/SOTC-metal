// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: from Huax-1839/bloodborne-macos (ee3120a, GPL-2.0-or-later), renderer_metal/.

#pragma once

#include <span>
#include <string>
#include <vector>
#include "common/types.h"

namespace Metal {

/// Result of RewritePerVertexInputs.
struct PerVertexRewrite {
    bool ok{};               ///< false: `error` says why; `spirv` is empty
    std::vector<u32> spirv;  ///< the rewritten module (a copy of the input when it had none)
    std::string error;
    u32 flat_inputs{};          ///< inputs read only at vertex 0, turned into a Flat input
    u32 interpolated_inputs{};  ///< inputs reconstructed from barycentrics (see the .cpp)
};

/// Sub-32-bit channel extracted in FS from a packed PerVertexKHR component and linearly
/// interpolated with BaryCoordKHR. Promoted slots are unpacked once in VS and hardware-interpolated.
enum class HwSubKind : u8 { HalfLo, HalfHi, Byte0, Byte1, Byte2, Byte3 };

struct HwInterpSlot {
    u8 location{};   ///< guest attribute location (< 32)
    u8 component{};  ///< vec4 component (0..3)
    HwSubKind kind{};
    bool operator==(const HwInterpSlot&) const = default;
};

/// Parameterizes byte-split and direct hardware-interpolation transport across VS and FS.
struct PackedVaryingSpec {
    u64 locations{};  ///< bitmask of locations split into four 8-bit float interpolants
    u32 byte_base{4}; ///< first attribute location for the 4 * popcount(locations) byte slots
    u64 flat_locations{}; ///< PerVertexKHR locations kept as Flat vertex-0 inputs
    u32 hw_interp_base{}; ///< first smooth vec4 location for packed hw_slots
    std::vector<HwInterpSlot> hw_slots; ///< smooth float channels packed 4 per vec4 at hw_interp_base
    bool operator==(const PackedVaryingSpec&) const = default;
};

/// Result of PlanPerVertexHwInterp.
struct HwInterpPlan {
    bool ok{};
    u64 flat_locations{};        ///< PerVertexKHR locations whose reads only touch vertex 0
    u64 fallback_locations{};    ///< PerVertexKHR locations that must stay on byte-split fallback
    u32 hw_base{};               ///< first smooth vec4 location assigned to hw_slots
    std::vector<HwInterpSlot> hw_slots;
};

/// Plans direct hardware-interpolated promotion for PerVertexKHR fragment inputs backed by `written`.
HwInterpPlan PlanPerVertexHwInterp(std::span<const u32> spirv, u64 written_locations, u32 free_base);

/// Summary of fragment stage input locations and PerVertexKHR usage (pre-rewrite SPIR-V).
struct PerVertexMaskInfo {
    bool ok{};
    u64 all_inputs{};         ///< all non-builtin StageInput locations (< 64)
    u64 per_vertex_general{}; ///< PerVertexKHR inputs using vertex > 0 or whole-array load
    u64 per_vertex_bitcast{}; ///< subset of per_vertex_general feeding OpBitcast
    u32 top_input_loc{};      ///< max StageInput location + 1
};

/// True when the module has an Input variable decorated PerVertexKHR (cheap word scan).
bool HasPerVertexInputs(std::span<const u32> spirv);

/// Inspects a fragment SPIR-V module for StageInput locations and general PerVertexKHR uses.
PerVertexMaskInfo InspectPerVertexInputs(std::span<const u32> spirv);

/// MSL has no per-vertex fragment inputs, SPIRV-Cross refuses `PerVertexKHR`. Rewrites every such
/// fragment input `in T a_p[3]` into ordinary inputs plus a Private array that the entry point
/// fills at its start, so the shader body keeps indexing `a_p[i]`:
///   - only `a_p[0]` is read (the pull-model "P0" of V_INTERP_MOV; exact, bit patterns survive):
///     `in T a` decorated Flat (Metal's provoking vertex is the first vertex) and a_p[i] = a;
///   - otherwise: `in T a` (smooth) plus the BaryCoordKHR input; the three vertex values are
///     solved from A, dA/dx, dA/dy (OpDPdxFine/OpDPdyFine) and the barycentrics' b, db/dx, db/dy.
///     Derivatives of the quad make this exact at every pixel up to float rounding; a degenerate
///     system (collinear gradients, tiny triangle) falls back to a_p[i] = A (flat).
/// Fails for unexpected shapes (other decorations, pointers escaping into calls, no fragment
/// entry point, ...): the caller keeps reporting CompileStatus::PerVertexInput then.
PerVertexRewrite RewritePerVertexInputs(std::span<const u32> spirv, bool force_flat,
                                        PackedVaryingSpec packed);
PerVertexRewrite RewritePerVertexInputs(std::span<const u32> spirv, bool force_flat = false,
                                        bool split_packed = false);

/// Emits 4 byte-split float outputs at `packed.byte_base` for each location in `packed.locations`.
PerVertexRewrite RewritePackedVertexOutputs(std::span<const u32> spirv, PackedVaryingSpec packed);
PerVertexRewrite RewritePackedVertexOutputs(std::span<const u32> spirv);

} // namespace Metal
