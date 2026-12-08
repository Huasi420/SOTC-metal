// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: from Huax-1839/bloodborne-macos (ee3120a, GPL-2.0-or-later), renderer_metal/.

// Word-level SPIR-V rewrite of PerVertexKHR fragment inputs (pull-model interpolation of GCN
// v_interp_p0/p1/p2; the recompiler declares them as `in T fs_inN_p[3]` + PerVertexKHR). MSL has
// no per-vertex fragment inputs, so the module is changed before SPIRV-Cross sees it. The design
// and its limits are described at RewritePerVertexInputs (mtl_spirv_pervertex.h).
//
// Reconstruction (general case), all in the entry point's first block, before any branch (the
// derivatives need a uniform quad):
//   A      = value of the ordinary smooth input at the pixel = b0 v0 + b1 v1 + b2 v2
//   dA/dx  = db0/dx v0 + db1/dx v1 + db2/dx v2        (A is linear in v, so the derivative of A
//   dA/dy  = db0/dy v0 + db1/dy v1 + db2/dy v2         equals the combination of b's derivatives)
// i.e. M v = [A, dA/dx, dA/dy] with the rows of M = (b, db/dx, db/dy), b = BaryCoordKHR
// (perspective-correct). With r0 = b, r1 = db/dx, r2 = db/dy the inverse has the columns
// (r1 x r2, r2 x r0, r0 x r1) / det, det = r0 . (r1 x r2); since r1 and r2 sum to zero their cross
// product is n * (1,1,1) and det = n. The system is singular exactly when r1 and r2 are collinear
// (3 n^2 / (|r1|^2 |r2|^2) is the squared sine between them): below 1e-6 the vertices fall back
// to v_i = A. Precision: the derivatives are float differences of A, so the absolute error of
// v_i is about 6e-8 |A| times the triangle's size in pixels (the 1/|db/dx| amplification): 1e-5
// relative for a 100 px triangle, 1e-3 for 10000 px.

#include "video_core/renderer_metal/mtl_spirv_pervertex.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <spirv_cross/GLSL.std.450.h>
#include <spirv_cross/spirv.hpp>

namespace Metal {

namespace {

using Words = std::vector<u32>;

constexpr u32 kSpirv14 = 0x00010400;
constexpr const char* kBarycentricExtension = "SPV_KHR_fragment_shader_barycentric";

struct Inst {
    size_t pos;
    u32 op;
    u32 len;
};

u32 Header(u32 op, size_t len) {
    return static_cast<u32>(len << spv::WordCountShift) | op;
}

void Append(Words& out, u32 op, std::initializer_list<u32> operands) {
    out.push_back(Header(op, operands.size() + 1));
    out.insert(out.end(), operands.begin(), operands.end());
}

/// Index of the result id word of a type, constant, variable or undef instruction (0: none).
u32 DeclResultIndex(u32 op) {
    if (op >= spv::OpTypeVoid && op < spv::OpTypeForwardPointer) {
        return 1;
    }
    if (op >= spv::OpConstantTrue && op <= spv::OpSpecConstantOp) {
        return 2;
    }
    if (op == spv::OpVariable || op == spv::OpUndef) {
        return 2;
    }
    return 0;
}

/// Opcodes of the module section that starts the global declarations (after all annotations).
bool StartsDeclarations(u32 op) {
    return (op >= spv::OpTypeVoid && op <= spv::OpTypeForwardPointer) ||
           (op >= spv::OpConstantTrue && op <= spv::OpSpecConstantOp) || op == spv::OpVariable ||
           op == spv::OpUndef || op == spv::OpFunction;
}

struct PerVertexVar {
    u32 id{};
    u32 element{};      ///< T (scalar float or vector of float)
    u32 array_type{};   ///< T[3]
    u32 flat_ptr{};     ///< Input pointer to T
    u32 location{~0u};
    u32 component{~0u};
    bool only_vertex0{true};
    bool any_use{};
    std::array<u32, 4> bytes{};
    u32 packed_fallback{};
    u32 input{};        ///< the new ordinary input
};

class Rewriter {
public:
    explicit Rewriter(std::span<const u32> code_, bool force_flat_, PackedVaryingSpec packed_)
        : code{code_}, bound{code_[3]}, force_flat{force_flat_}, packed{packed_} {}

    PerVertexRewrite Run();
    PerVertexMaskInfo Inspect();
    HwInterpPlan PlanHw(u64 written_locations, u32 free_base);

private:
    [[noreturn]] void Fail(const std::string& message) const {
        throw std::runtime_error(message);
    }

    const u32* W(const Inst& inst) const {
        return &code[inst.pos];
    }

    u32 NewId() {
        return bound++;
    }

    // ---- declarations (types, constants) created on demand, appended behind the module's own ----

    u32 FindDecl(u32 op, std::span<const u32> operands, u32 skip_words) const {
        for (const auto& [id, w] : defs) {
            if ((w[0] & spv::OpCodeMask) == op && w.size() == skip_words + operands.size() &&
                std::equal(operands.begin(), operands.end(), w.begin() + skip_words)) {
                return id;
            }
        }
        return 0;
    }

    u32 Type(u32 op, std::initializer_list<u32> operands) {
        if (const u32 id = FindDecl(op, operands, 2)) {
            return id;
        }
        const u32 id = NewId();
        Words w{Header(op, operands.size() + 2), id};
        w.insert(w.end(), operands.begin(), operands.end());
        added.insert(added.end(), w.begin(), w.end());
        defs[id] = std::move(w);
        return id;
    }

    u32 Constant(u32 type, u32 value) {
        for (const auto& [id, w] : defs) {
            if ((w[0] & spv::OpCodeMask) == spv::OpConstant && w.size() == 4 && w[1] == type &&
                w[3] == value) {
                return id;
            }
        }
        const u32 id = NewId();
        Words w{Header(spv::OpConstant, 4), type, id, value};
        added.insert(added.end(), w.begin(), w.end());
        defs[id] = std::move(w);
        return id;
    }

    u32 Variable(u32 ptr_type, u32 storage_class) {
        const u32 id = NewId();
        Words w{Header(spv::OpVariable, 4), ptr_type, id, storage_class};
        added.insert(added.end(), w.begin(), w.end());
        defs[id] = std::move(w);
        return id;
    }

    u32 PointerType(u32 storage_class, u32 pointee) {
        return Type(spv::OpTypePointer, {storage_class, pointee});
    }

    bool IsDecl(u32 id, u32 op) const {
        const auto it = defs.find(id);
        return it != defs.end() && (it->second[0] & spv::OpCodeMask) == op;
    }

    // ---- passes ----

    void ParseInstructions();
    void CollectModule();
    void ValidateVars();
    void AnalyseUses();
    void CreateDeclarations();
    void BuildEntryCode();
    void Assemble();

    struct HwSlotKey {
        u8 location{};
        u8 component{};
        HwSubKind kind{};
        auto operator<=>(const HwSlotKey&) const = default;
    };

    struct HwRoot {
        size_t inst_idx{};
        u32 res_id{};
        u8 component{};
        HwSubKind kind{};
        float scale{1.0f};
    };

    struct FlatAc {
        size_t inst_idx{};
        u32 ac_id{};
        bool is_vector{};
    };

    struct SymVal {
        bool valid{};
        u32 source_var{};
        u8 comp{};
        HwSubKind kind{};
        std::array<double, 9> c{};
        std::array<double, 3> alpha{};

        bool IsScalarConst() const {
            return valid && source_var == 0 && alpha[1] == 0.0 && alpha[2] == 0.0;
        }
        bool IsConstInBary() const {
            return valid && alpha[1] == 0.0 && alpha[2] == 0.0 && c[1] == 0.0 && c[2] == 0.0 &&
                   c[4] == 0.0 && c[5] == 0.0 && c[7] == 0.0 && c[8] == 0.0;
        }
    };

    struct HwAnalysis {
        std::map<u32, std::vector<FlatAc>> flat_vars;  ///< only_vertex0 vars safe to promote flat
        std::map<u32, std::vector<HwRoot>> hw_vars;    ///< smooth vars safe to promote HW-interp
        std::map<u32, std::vector<size_t>> var_prunables;
        std::set<HwSlotKey> all_slots;
        std::vector<size_t> pure_bary_insts;
    };

    std::optional<u32> ConstU32(u32 id) const;
    std::optional<double> ConstF32(u32 id) const;
    bool IsIntType(u32 id, u32 width) const;
    bool IsFloatType(u32 id, u32 width) const;
    static u32 ResultIdOf(const Inst& inst, const u32* w);
    template <typename Fn>
    void ForEachInputOperand(const Inst& inst, const u32* w, Fn&& fn) const;
    void AnalyseHw(HwAnalysis& out) const;
    void PromoteHwAndPrune(const HwAnalysis& hw);
    void EmitHwRootReplacements();

    std::span<const u32> code;
    u32 bound;
    std::vector<Inst> insts;
    size_t first_function{};
    u32 version{};

    std::unordered_map<u32, Words> defs;  ///< declarations (original + created), by result id
    Words added;                          ///< created declarations, emitted before the first OpFunction
    Words annotations;                    ///< created decorations
    Words entry_code;                     ///< emitted at the start of the entry function

    // Module facts.
    u32 entry_function{};
    size_t entry_point_index{};  ///< insts index of the fragment OpEntryPoint
    u32 entry_points{};
    std::set<u32> capabilities;
    bool has_extension{};
    u32 bary_var{};              ///< existing or created BaryCoordKHR input
    bool bary_created{};
    std::map<u32, PerVertexVar> vars;  ///< by variable id
    std::map<u32, PerVertexVar> promoted_flat;
    std::map<u32, PerVertexVar> promoted_hw;
    std::vector<HwRoot> active_roots;
    std::vector<u32> hw_vec_vars;
    std::vector<bool> alive;
    std::vector<bool> prunable_inst;
    std::unordered_set<u32> dead_ids;
    std::unordered_map<size_t, Words> root_replacements;
    std::unordered_map<size_t, u32> flat_vector_ac;
    std::unordered_map<u32, u32> scalar_flat_ptr;
    u32 glsl_ext_id{};
    bool keep_bary{};
    std::unordered_map<u32, u32> decorated_builtin;  ///< id -> BuiltIn

    // Uses: pointer ids derived from the variables (access chains), mapped to their variable, and
    // the Private pointer types that replace their (Input) result types.
    std::unordered_map<u32, u32> derived;
    std::unordered_map<u32, u32> retype;  ///< result id of a derived access chain -> new type id
    std::unordered_map<u32, u32> private_pointers;  ///< Input pointer type -> Private pointer type

    Words result;
    std::vector<std::pair<u32, u32>> input_vars; ///< (var_id, ptr_type) for all StorageInput
    std::map<u32, std::vector<std::pair<u32, std::vector<u32>>>> all_decorations;
    bool force_flat{};
    PackedVaryingSpec packed{};
    bool need_general{};
    u32 flat_count{};
    u32 general_count{};

    bool IsSplitVar(const PerVertexVar& var) const {
        return packed.locations != 0 && !var.only_vertex0 && var.location < 64 &&
               (packed.locations & (u64(1) << var.location)) != 0;
    }
};

void Rewriter::ParseInstructions() {
    if (code.size() < 5 || code[0] != spv::MagicNumber) {
        Fail("not a SPIR-V module");
    }
    version = code[1];
    first_function = code.size();
    for (size_t i = 5; i < code.size();) {
        const u32 len = code[i] >> spv::WordCountShift;
        const u32 op = code[i] & spv::OpCodeMask;
        if (len == 0 || i + len > code.size()) {
            Fail("truncated instruction");
        }
        if (op == spv::OpFunction && first_function == code.size()) {
            first_function = insts.size();
        }
        insts.push_back({i, op, len});
        i += len;
    }
}

void Rewriter::CollectModule() {
    std::map<u32, std::vector<std::pair<u32, std::vector<u32>>>> decorations;
    for (size_t index = 0; index < first_function; ++index) {
        const Inst& inst = insts[index];
        const u32* w = W(inst);
        if (const u32 r = DeclResultIndex(inst.op); r != 0 && inst.len > r) {
            defs[w[r]] = Words(w, w + inst.len);
        }
        switch (inst.op) {
        case spv::OpCapability:
            capabilities.insert(w[1]);
            break;
        case spv::OpExtInstImport:
            if (inst.len >= 3 && std::strncmp(reinterpret_cast<const char*>(w + 2),
                                              "GLSL.std.450", (inst.len - 2) * 4) == 0) {
                glsl_ext_id = w[1];
            }
            break;
        case spv::OpExtension:
            has_extension |= std::strncmp(reinterpret_cast<const char*>(w + 1),
                                          kBarycentricExtension, (inst.len - 1) * 4) == 0;
            break;
        case spv::OpEntryPoint:
            ++entry_points;
            if (w[1] == spv::ExecutionModelFragment) {
                entry_function = w[2];
                entry_point_index = index;
            }
            break;
        case spv::OpDecorate:
            if (inst.len >= 3) {
                decorations[w[1]].push_back({w[2], std::vector<u32>(w + 3, w + inst.len)});
                if (w[2] == spv::DecorationBuiltIn && inst.len >= 4) {
                    decorated_builtin[w[1]] = w[3];
                }
            }
            break;
        case spv::OpVariable:
            if (inst.len >= 4 && w[3] == spv::StorageClassInput) {
                input_vars.emplace_back(w[2], w[1]);
            }
            break;
        default:
            break;
        }
    }
    all_decorations = decorations;
    if (entry_points != 1 || entry_function == 0) {
        Fail("expected exactly one fragment entry point");
    }
    for (const auto& [id, list] : decorations) {
        const bool per_vertex = std::any_of(list.begin(), list.end(), [](const auto& d) {
            return d.first == spv::DecorationPerVertexKHR;
        });
        if (!per_vertex) {
            continue;
        }
        PerVertexVar var;
        var.id = id;
        for (const auto& [decoration, operands] : list) {
            switch (decoration) {
            case spv::DecorationPerVertexKHR:
                break;
            case spv::DecorationLocation:
                var.location = operands.at(0);
                break;
            case spv::DecorationComponent:
                var.component = operands.at(0);
                break;
            default:
                Fail("PerVertexKHR input with an unsupported decoration " + std::to_string(decoration));
            }
        }
        vars[id] = var;
    }
    for (const auto& [id, builtin] : decorated_builtin) {
        if (builtin == spv::BuiltInBaryCoordKHR && IsDecl(id, spv::OpVariable)) {
            bary_var = id;
        }
    }
}

void Rewriter::ValidateVars() {
    for (auto& [id, var] : vars) {
        if (!IsDecl(id, spv::OpVariable) || defs[id][3] != spv::StorageClassInput) {
            Fail("PerVertexKHR decoration on something other than an Input variable");
        }
        const u32 pointer = defs[id][1];
        if (!IsDecl(pointer, spv::OpTypePointer) || !IsDecl(defs[pointer][3], spv::OpTypeArray)) {
            Fail("PerVertexKHR input is not an array");
        }
        var.array_type = defs[pointer][3];
        const Words& array = defs[var.array_type];
        const u32 length = array[3];
        if (!IsDecl(length, spv::OpConstant) || defs[length][3] != 3) {
            Fail("PerVertexKHR input array is not 3 long");
        }
        var.element = array[2];
        const auto is_float32 = [&](u32 type) {
            return IsDecl(type, spv::OpTypeFloat) && defs[type][2] == 32;
        };
        const bool scalar = is_float32(var.element);
        const bool vector = IsDecl(var.element, spv::OpTypeVector) && is_float32(defs[var.element][2]);
        if (!scalar && !vector) {
            Fail("PerVertexKHR input is not an array of 32-bit float scalars or vectors");
        }
        if (var.location == ~0u) {
            Fail("PerVertexKHR input without Location");
        }
    }
}

std::optional<u32> Rewriter::ConstU32(u32 id) const {
    const auto it = defs.find(id);
    if (it == defs.end()) {
        return std::nullopt;
    }
    const Words& w = it->second;
    const u32 op = w[0] & spv::OpCodeMask;
    if (op == spv::OpConstantNull && w.size() == 3 && IsIntType(w[1], 32)) {
        return 0u;
    }
    if (op == spv::OpConstant && w.size() == 4 && IsIntType(w[1], 32)) {
        return w[3];
    }
    return std::nullopt;
}

std::optional<double> Rewriter::ConstF32(u32 id) const {
    const auto it = defs.find(id);
    if (it == defs.end()) {
        return std::nullopt;
    }
    const Words& w = it->second;
    const u32 op = w[0] & spv::OpCodeMask;
    if (op == spv::OpConstantNull && w.size() == 3 && IsFloatType(w[1], 32)) {
        return 0.0;
    }
    if (op == spv::OpConstant && w.size() == 4 && IsFloatType(w[1], 32)) {
        return static_cast<double>(std::bit_cast<float>(w[3]));
    }
    return std::nullopt;
}

bool Rewriter::IsIntType(u32 id, u32 width) const {
    const auto it = defs.find(id);
    return it != defs.end() && (it->second[0] & spv::OpCodeMask) == spv::OpTypeInt &&
           it->second.size() >= 3 && it->second[2] == width;
}

bool Rewriter::IsFloatType(u32 id, u32 width) const {
    const auto it = defs.find(id);
    return it != defs.end() && (it->second[0] & spv::OpCodeMask) == spv::OpTypeFloat &&
           it->second.size() >= 3 && it->second[2] == width;
}

u32 Rewriter::ResultIdOf(const Inst& inst, const u32* w) {
    if (inst.len < 3) {
        return 0;
    }
    switch (inst.op) {
    case spv::OpFunction:
    case spv::OpFunctionParameter:
    case spv::OpVariable:
    case spv::OpLabel:
    case spv::OpBranch:
    case spv::OpBranchConditional:
    case spv::OpSwitch:
    case spv::OpReturn:
    case spv::OpReturnValue:
    case spv::OpKill:
    case spv::OpUnreachable:
    case spv::OpTerminateInvocation:
    case spv::OpDemoteToHelperInvocation:
    case spv::OpStore:
    case spv::OpCopyMemory:
    case spv::OpCopyMemorySized:
    case spv::OpControlBarrier:
    case spv::OpMemoryBarrier:
    case spv::OpSelectionMerge:
    case spv::OpLoopMerge:
    case spv::OpFunctionEnd:
    case spv::OpLine:
    case spv::OpNoLine:
    case spv::OpEmitVertex:
    case spv::OpEndPrimitive:
    case spv::OpEmitStreamVertex:
    case spv::OpEndStreamPrimitive:
    case spv::OpLifetimeStart:
    case spv::OpLifetimeStop:
    case spv::OpAtomicStore:
    case spv::OpImageWrite:
    case spv::OpMemoryNamedBarrier:
        return 0;
    default:
        return w[2];
    }
}

template <typename Fn>
void Rewriter::ForEachInputOperand(const Inst& inst, const u32* w, Fn&& fn) const {
    switch (inst.op) {
    case spv::OpNop:
    case spv::OpLabel:
    case spv::OpFunction:
    case spv::OpFunctionParameter:
    case spv::OpFunctionEnd:
    case spv::OpVariable:
    case spv::OpReturn:
    case spv::OpKill:
    case spv::OpUnreachable:
    case spv::OpTerminateInvocation:
    case spv::OpDemoteToHelperInvocation:
    case spv::OpLine:
    case spv::OpNoLine:
    case spv::OpEmitVertex:
    case spv::OpEndPrimitive:
    case spv::OpEmitStreamVertex:
    case spv::OpEndStreamPrimitive:
        return;
    case spv::OpBranch:
    case spv::OpSelectionMerge:
    case spv::OpLifetimeStart:
    case spv::OpLifetimeStop:
    case spv::OpReturnValue:
        if (inst.len >= 2) {
            fn(w[1]);
        }
        return;
    case spv::OpLoopMerge:
        if (inst.len >= 3) {
            fn(w[1]);
            fn(w[2]);
        }
        return;
    case spv::OpBranchConditional:
        if (inst.len >= 4) {
            fn(w[1]);
            fn(w[2]);
            fn(w[3]);
        }
        return;
    case spv::OpSwitch:
        if (inst.len >= 3) {
            fn(w[1]);
            fn(w[2]);
            const u32 step = 2u;  // 32-bit switch literals in guest shaders
            for (u32 i = 3; i + step - 1 < inst.len; i += step) {
                fn(w[i + step - 1]);
            }
        }
        return;
    case spv::OpLoad:
        if (inst.len >= 4) {
            fn(w[3]);
        }
        return;
    case spv::OpStore:
    case spv::OpCopyMemory:
        if (inst.len >= 3) {
            fn(w[1]);
            fn(w[2]);
        }
        return;
    case spv::OpCopyMemorySized:
        if (inst.len >= 4) {
            fn(w[1]);
            fn(w[2]);
            fn(w[3]);
        }
        return;
    case spv::OpCompositeExtract:
        if (inst.len >= 4) {
            fn(w[3]);
        }
        return;
    case spv::OpCompositeInsert:
    case spv::OpVectorShuffle:
        if (inst.len >= 5) {
            fn(w[3]);
            fn(w[4]);
        }
        return;
    case spv::OpExtInst:
        if (inst.len >= 4) {
            fn(w[3]);
        }
        for (u32 i = 5; i < inst.len; ++i) {
            fn(w[i]);
        }
        return;
    case spv::OpImageSampleImplicitLod:
    case spv::OpImageSampleExplicitLod:
    case spv::OpImageSampleProjImplicitLod:
    case spv::OpImageSampleProjExplicitLod:
    case spv::OpImageFetch:
    case spv::OpImageRead:
    case spv::OpImageQueryLod:
        if (inst.len >= 5) {
            fn(w[3]);
            fn(w[4]);
            for (u32 i = 6; i < inst.len; ++i) {  // w[5] is ImageOperands mask literal
                fn(w[i]);
            }
        }
        return;
    case spv::OpImageSampleDrefImplicitLod:
    case spv::OpImageSampleDrefExplicitLod:
    case spv::OpImageSampleProjDrefImplicitLod:
    case spv::OpImageSampleProjDrefExplicitLod:
    case spv::OpImageGather:
    case spv::OpImageDrefGather:
        if (inst.len >= 6) {
            fn(w[3]);
            fn(w[4]);
            fn(w[5]);
            for (u32 i = 7; i < inst.len; ++i) {  // w[6] is ImageOperands mask literal
                fn(w[i]);
            }
        }
        return;
    case spv::OpImageWrite:
        if (inst.len >= 4) {
            fn(w[1]);
            fn(w[2]);
            fn(w[3]);
            for (u32 i = 5; i < inst.len; ++i) {  // w[4] is ImageOperands mask literal
                fn(w[i]);
            }
        }
        return;
    default: {
        const u32 begin = ResultIdOf(inst, w) != 0 ? 3u : 1u;
        for (u32 i = begin; i < inst.len; ++i) {
            fn(w[i]);
        }
        return;
    }
    }
}

void Rewriter::AnalyseHw(HwAnalysis& out) const {
    std::unordered_map<u32, std::vector<size_t>> users;
    users.reserve(insts.size() - first_function);
    for (size_t idx = first_function; idx < insts.size(); ++idx) {
        const Inst& inst = insts[idx];
        const u32* w = W(inst);
        ForEachInputOperand(inst, w, [&](u32 op_id) {
            auto& vec = users[op_id];
            if (vec.empty() || vec.back() != idx) {
                vec.push_back(idx);
            }
        });
    }

    auto empty_users = [&](u32 id) -> const std::vector<size_t>& {
        static const std::vector<size_t> kEmpty;
        const auto it = users.find(id);
        return it != users.end() ? it->second : kEmpty;
    };

    std::unordered_map<u32, SymVal> sym;

    // 1. Track BaryCoordKHR reads (component 0/1/2).
    if (bary_var != 0) {
        auto add_bary = [&](u32 res_id, u32 comp) {
            SymVal sv;
            sv.valid = true;
            sv.source_var = 0;
            if (comp == 0) {
                sv.alpha = {1.0, -1.0, -1.0};
            } else if (comp == 1) {
                sv.alpha = {0.0, 1.0, 0.0};
            } else {
                sv.alpha = {0.0, 0.0, 1.0};
            }
            sym[res_id] = sv;
        };
        for (size_t idx : empty_users(bary_var)) {
            const Inst& inst = insts[idx];
            const u32* w = W(inst);
            if ((inst.op == spv::OpAccessChain || inst.op == spv::OpInBoundsAccessChain) &&
                inst.len == 5 && w[3] == bary_var) {
                const auto comp = ConstU32(w[4]);
                if (!comp || *comp >= 3u) {
                    continue;
                }
                const u32 ac_id = w[2];
                out.pure_bary_insts.push_back(idx);
                for (size_t u_idx : empty_users(ac_id)) {
                    const Inst& u = insts[u_idx];
                    const u32* uw = W(u);
                    if (u.op == spv::OpLoad && u.len >= 4 && uw[3] == ac_id &&
                        IsFloatType(uw[1], 32)) {
                        add_bary(uw[2], *comp);
                        out.pure_bary_insts.push_back(u_idx);
                    }
                }
            } else if (inst.op == spv::OpLoad && inst.len >= 4 && w[3] == bary_var) {
                const u32 vec_id = w[2];
                out.pure_bary_insts.push_back(idx);
                for (size_t u_idx : empty_users(vec_id)) {
                    const Inst& u = insts[u_idx];
                    const u32* uw = W(u);
                    if (u.op == spv::OpCompositeExtract && u.len == 5 && uw[3] == vec_id &&
                        uw[4] < 3u && IsFloatType(uw[1], 32)) {
                        add_bary(uw[2], uw[4]);
                        out.pure_bary_insts.push_back(u_idx);
                    }
                }
            }
        }
    }

    // 2. Inspect each PerVertexKHR variable for per-component Flat vertex-0 and HW-interp extracts.
    std::unordered_map<u32, std::unordered_set<size_t>> cand_owned_insts;
    std::unordered_map<u32, std::unordered_set<u32>> cand_owned_ids;
    std::unordered_map<u32, std::vector<FlatAc>> cand_flat_acs;
    std::unordered_map<u32, bool> cand_has_smooth;
    std::unordered_map<u32, bool> cand_clean;

    for (const auto& [var_id, var] : vars) {
        const bool is_vec = IsDecl(var.element, spv::OpTypeVector);
        const u32 vec_width = is_vec ? defs.at(var.element)[3] : 1u;
        if (var.only_vertex0) {
            std::vector<FlatAc> acs;
            bool ok = true;
            for (size_t idx : empty_users(var_id)) {
                const Inst& inst = insts[idx];
                const u32* w = W(inst);
                const u32 expected_len = is_vec ? 6u : 5u;
                if ((inst.op != spv::OpAccessChain && inst.op != spv::OpInBoundsAccessChain) ||
                    inst.len != expected_len || w[3] != var_id) {
                    ok = false;
                    break;
                }
                const auto vert = ConstU32(w[4]);
                if (!vert || *vert != 0u) {
                    ok = false;
                    break;
                }
                const u32 ac_id = w[2];
                for (size_t u_idx : empty_users(ac_id)) {
                    const Inst& u = insts[u_idx];
                    const u32* uw = W(u);
                    if (u.op != spv::OpLoad || u.len < 4 || uw[3] != ac_id) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    break;
                }
                acs.push_back({idx, ac_id, is_vec});
            }
            if (ok) {
                out.flat_vars.emplace(var_id, std::move(acs));
            }
            continue;
        }

        if (var.component != ~0u || var.location >= 32u) {
            continue;
        }

        const auto& var_users = empty_users(var_id);
        if (var_users.empty()) {
            continue;
        }

        struct AcEntry {
            size_t ac_idx{};
            u32 ac_id{};
            u32 vert{};
            u32 comp{};
        };
        std::array<std::vector<AcEntry>, 4> comp_acs;
        std::array<bool, 4> comp_vert0_only{true, true, true, true};
        bool ok = true;
        for (size_t ac_idx : var_users) {
            const Inst& ac_inst = insts[ac_idx];
            const u32* acw = W(ac_inst);
            const u32 expected_len = is_vec ? 6u : 5u;
            if ((ac_inst.op != spv::OpAccessChain && ac_inst.op != spv::OpInBoundsAccessChain) ||
                ac_inst.len != expected_len || acw[3] != var_id) {
                ok = false;
                break;
            }
            const auto vert = ConstU32(acw[4]);
            const auto comp = is_vec ? ConstU32(acw[5]) : std::optional<u32>(0u);
            if (!vert || *vert >= 3u || !comp || *comp >= vec_width) {
                ok = false;
                break;
            }
            comp_acs[*comp].push_back({ac_idx, acw[2], *vert, *comp});
            if (*vert != 0u) {
                comp_vert0_only[*comp] = false;
            }
        }
        if (!ok) {
            continue;
        }

        auto& o_insts = cand_owned_insts[var_id];
        auto& o_ids = cand_owned_ids[var_id];
        auto own = [&](size_t idx, u32 id) {
            o_insts.insert(idx);
            o_ids.insert(id);
        };

        auto match_half = [&](size_t u_idx, u32 expected_src, u32 vert, u32 comp, HwSubKind kind) {
            const Inst& u_inst = insts[u_idx];
            const u32* uw = W(u_inst);
            if (u_inst.op != spv::OpUConvert || u_inst.len != 4 || uw[3] != expected_src ||
                !IsIntType(uw[1], 16)) {
                return false;
            }
            const u32 u16_id = uw[2];
            const auto& u16_users = empty_users(u16_id);
            if (u16_users.empty()) {
                return false;
            }
            own(u_idx, u16_id);
            for (size_t h_idx : u16_users) {
                const Inst& h_inst = insts[h_idx];
                const u32* hw = W(h_inst);
                if (h_inst.op != spv::OpBitcast || h_inst.len != 4 || hw[3] != u16_id ||
                    !IsFloatType(hw[1], 16)) {
                    return false;
                }
                const u32 f16_id = hw[2];
                const auto& f16_users = empty_users(f16_id);
                if (f16_users.empty()) {
                    return false;
                }
                own(h_idx, f16_id);
                for (size_t f_idx : f16_users) {
                    const Inst& f_inst = insts[f_idx];
                    const u32* fw = W(f_inst);
                    if (f_inst.op != spv::OpFConvert || f_inst.len != 4 || fw[3] != f16_id ||
                        !IsFloatType(fw[1], 32)) {
                        return false;
                    }
                    own(f_idx, fw[2]);
                    SymVal leaf;
                    leaf.valid = true;
                    leaf.source_var = var_id;
                    leaf.comp = static_cast<u8>(comp);
                    leaf.kind = kind;
                    leaf.c[vert * 3] = 1.0;
                    sym[fw[2]] = leaf;
                }
            }
            return true;
        };

        auto match_utof = [&](size_t f_idx, u32 expected_src, u32 vert, u32 comp, HwSubKind kind) {
            const Inst& f_inst = insts[f_idx];
            const u32* fw = W(f_inst);
            if ((f_inst.op != spv::OpConvertUToF && f_inst.op != spv::OpConvertSToF) ||
                f_inst.len != 4 || fw[3] != expected_src || !IsFloatType(fw[1], 32)) {
                return false;
            }
            own(f_idx, fw[2]);
            SymVal leaf;
            leaf.valid = true;
            leaf.source_var = var_id;
            leaf.comp = static_cast<u8>(comp);
            leaf.kind = kind;
            leaf.c[vert * 3] = 1.0;
            sym[fw[2]] = leaf;
            return true;
        };

        auto match_byte_mask_utof = [&](size_t m_idx, u32 expected_src, u32 vert, u32 comp,
                                        HwSubKind kind) {
            const Inst& m_inst = insts[m_idx];
            const u32* mw = W(m_inst);
            if (m_inst.op != spv::OpBitwiseAnd || m_inst.len != 5 || !IsIntType(mw[1], 32)) {
                return false;
            }
            const auto c3 = ConstU32(mw[3]);
            const auto c4 = ConstU32(mw[4]);
            const bool match = (mw[3] == expected_src && c4 && *c4 == 255u) ||
                               (mw[4] == expected_src && c3 && *c3 == 255u);
            if (!match) {
                return false;
            }
            const u32 m_id = mw[2];
            const auto& m_users = empty_users(m_id);
            if (m_users.empty()) {
                return false;
            }
            own(m_idx, m_id);
            for (size_t f_idx : m_users) {
                if (!match_utof(f_idx, m_id, vert, comp, kind)) {
                    return false;
                }
            }
            return true;
        };

        auto match_bfu = [&](size_t bf_idx, u32 expected_src, u32 base_shift, u32 vert, u32 comp) {
            const Inst& bf_inst = insts[bf_idx];
            const u32* bfw = W(bf_inst);
            if (bf_inst.op != spv::OpBitFieldUExtract || bf_inst.len != 6 ||
                bfw[3] != expected_src || !IsIntType(bfw[1], 32)) {
                return false;
            }
            const auto off = ConstU32(bfw[4]);
            const auto cnt = ConstU32(bfw[5]);
            if (!off || !cnt) {
                return false;
            }
            const u32 total_off = base_shift + *off;
            const u32 bf_id = bfw[2];
            const auto& bf_users = empty_users(bf_id);
            if (bf_users.empty()) {
                return false;
            }
            own(bf_idx, bf_id);
            for (size_t u_idx : bf_users) {
                bool matched = false;
                if (*cnt == 8u &&
                    (total_off == 0u || total_off == 8u || total_off == 16u || total_off == 24u)) {
                    const HwSubKind bk = static_cast<HwSubKind>(
                        static_cast<u8>(HwSubKind::Byte0) + (total_off / 8u));
                    matched = match_utof(u_idx, bf_id, vert, comp, bk);
                } else if (*cnt == 16u && (total_off == 0u || total_off == 16u)) {
                    const HwSubKind hk =
                        (total_off == 0u) ? HwSubKind::HalfLo : HwSubKind::HalfHi;
                    matched = match_half(u_idx, bf_id, vert, comp, hk);
                }
                if (!matched) {
                    return false;
                }
            }
            return true;
        };

        for (u32 c = 0; c < vec_width && ok; ++c) {
            if (comp_acs[c].empty()) {
                continue;
            }
            if (comp_vert0_only[c]) {
                for (const AcEntry& ae : comp_acs[c]) {
                    for (size_t u_idx : empty_users(ae.ac_id)) {
                        const Inst& u = insts[u_idx];
                        const u32* uw = W(u);
                        if (u.op != spv::OpLoad || u.len < 4 || uw[3] != ae.ac_id) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        break;
                    }
                    cand_flat_acs[var_id].push_back({ae.ac_idx, ae.ac_id, is_vec});
                }
                continue;
            }

            cand_has_smooth[var_id] = true;
            for (const AcEntry& ae : comp_acs[c]) {
                const auto& ac_users = empty_users(ae.ac_id);
                if (ac_users.empty()) {
                    ok = false;
                    break;
                }
                own(ae.ac_idx, ae.ac_id);
                for (size_t ld_idx : ac_users) {
                    const Inst& ld_inst = insts[ld_idx];
                    const u32* ldw = W(ld_inst);
                    if (ld_inst.op != spv::OpLoad || ld_inst.len < 4 || ldw[3] != ae.ac_id ||
                        !IsFloatType(ldw[1], 32)) {
                        ok = false;
                        break;
                    }
                    const u32 ld_id = ldw[2];
                    const auto& ld_users = empty_users(ld_id);
                    if (ld_users.empty()) {
                        ok = false;
                        break;
                    }
                    own(ld_idx, ld_id);
                    for (size_t bc_idx : ld_users) {
                        const Inst& bc_inst = insts[bc_idx];
                        const u32* bcw = W(bc_inst);
                        if (bc_inst.op != spv::OpBitcast || bc_inst.len != 4 || bcw[3] != ld_id ||
                            !IsIntType(bcw[1], 32)) {
                            ok = false;
                            break;
                        }
                        const u32 bc_id = bcw[2];
                        const auto& bc_users = empty_users(bc_id);
                        if (bc_users.empty()) {
                            ok = false;
                            break;
                        }
                        own(bc_idx, bc_id);
                        for (size_t ex_idx : bc_users) {
                            const Inst& ex_inst = insts[ex_idx];
                            const u32* exw = W(ex_inst);
                            if (ex_inst.op == spv::OpUConvert) {
                                if (!match_half(ex_idx, bc_id, ae.vert, ae.comp,
                                                HwSubKind::HalfLo)) {
                                    ok = false;
                                    break;
                                }
                            } else if (ex_inst.op == spv::OpBitwiseAnd && ex_inst.len == 5 &&
                                       IsIntType(exw[1], 32)) {
                                const auto c3 = ConstU32(exw[3]);
                                const auto c4 = ConstU32(exw[4]);
                                const std::optional<u32> mask = (exw[3] == bc_id)   ? c4
                                                                : (exw[4] == bc_id) ? c3
                                                                                    : std::nullopt;
                                if (!mask || (*mask != 255u && *mask != 0xffffu)) {
                                    ok = false;
                                    break;
                                }
                                const u32 m_id = exw[2];
                                const auto& m_users = empty_users(m_id);
                                if (m_users.empty()) {
                                    ok = false;
                                    break;
                                }
                                own(ex_idx, m_id);
                                for (size_t u_idx : m_users) {
                                    const bool matched =
                                        (*mask == 255u)
                                            ? match_utof(u_idx, m_id, ae.vert, ae.comp,
                                                         HwSubKind::Byte0)
                                            : match_half(u_idx, m_id, ae.vert, ae.comp,
                                                         HwSubKind::HalfLo);
                                    if (!matched) {
                                        ok = false;
                                        break;
                                    }
                                }
                            } else if (ex_inst.op == spv::OpShiftRightLogical && ex_inst.len == 5 &&
                                       exw[3] == bc_id && IsIntType(exw[1], 32)) {
                                const auto sh = ConstU32(exw[4]);
                                if (!sh || *sh >= 32u) {
                                    ok = false;
                                    break;
                                }
                                const u32 s_id = exw[2];
                                const auto& s_users = empty_users(s_id);
                                if (s_users.empty()) {
                                    ok = false;
                                    break;
                                }
                                own(ex_idx, s_id);
                                for (size_t u_idx : s_users) {
                                    bool matched = false;
                                    if (insts[u_idx].op == spv::OpBitFieldUExtract) {
                                        matched = match_bfu(u_idx, s_id, *sh, ae.vert, ae.comp);
                                    } else if (*sh == 0u) {
                                        matched = match_byte_mask_utof(u_idx, s_id, ae.vert, ae.comp,
                                                                       HwSubKind::Byte0);
                                    } else if (*sh == 8u) {
                                        matched = match_byte_mask_utof(u_idx, s_id, ae.vert, ae.comp,
                                                                       HwSubKind::Byte1);
                                    } else if (*sh == 16u) {
                                        matched = match_half(u_idx, s_id, ae.vert, ae.comp,
                                                             HwSubKind::HalfHi) ||
                                                  match_byte_mask_utof(u_idx, s_id, ae.vert,
                                                                       ae.comp, HwSubKind::Byte2);
                                    } else if (*sh == 24u) {
                                        matched =
                                            match_utof(u_idx, s_id, ae.vert, ae.comp,
                                                       HwSubKind::Byte3) ||
                                            match_byte_mask_utof(u_idx, s_id, ae.vert, ae.comp,
                                                                 HwSubKind::Byte3);
                                    }
                                    if (!matched) {
                                        ok = false;
                                        break;
                                    }
                                }
                            } else if (ex_inst.op == spv::OpBitFieldUExtract) {
                                if (!match_bfu(ex_idx, bc_id, 0u, ae.vert, ae.comp)) {
                                    ok = false;
                                    break;
                                }
                            } else {
                                ok = false;
                            }
                            if (!ok) {
                                break;
                            }
                        }
                        if (!ok) {
                            break;
                        }
                    }
                    if (!ok) {
                        break;
                    }
                }
                if (!ok) {
                    break;
                }
            }
        }
        cand_clean[var_id] = ok;
    }

    // 3. Forward symbolic evaluation across arithmetic ops.
    auto get_sym = [&](u32 id) -> std::optional<SymVal> {
        if (const auto it = sym.find(id); it != sym.end()) {
            return it->second;
        }
        if (const auto c = ConstF32(id)) {
            SymVal sv;
            sv.valid = true;
            sv.source_var = 0;
            sv.alpha[0] = *c;
            return sv;
        }
        return std::nullopt;
    };

    auto sym_scale = [](const SymVal& a, double k) -> SymVal {
        SymVal r = a;
        for (double& x : r.c) {
            x *= k;
        }
        for (double& x : r.alpha) {
            x *= k;
        }
        return r;
    };

    auto sym_add = [](const SymVal& a, const SymVal& b, double sign) -> SymVal {
        SymVal r;
        if (a.source_var == 0 && b.source_var == 0) {
            r = a;
            for (size_t i = 0; i < 3; ++i) {
                r.alpha[i] += sign * b.alpha[i];
            }
            return r;
        }
        if (a.source_var != 0 && b.source_var == 0) {
            r = a;
            for (size_t i = 0; i < 3; ++i) {
                r.alpha[i] += sign * b.alpha[i];
            }
            return r;
        }
        if (a.source_var == 0 && b.source_var != 0) {
            r.valid = true;
            r.source_var = b.source_var;
            r.comp = b.comp;
            r.kind = b.kind;
            for (size_t i = 0; i < 9; ++i) {
                r.c[i] = sign * b.c[i];
            }
            for (size_t i = 0; i < 3; ++i) {
                r.alpha[i] = a.alpha[i] + sign * b.alpha[i];
            }
            return r;
        }
        if (a.source_var == b.source_var && a.comp == b.comp && a.kind == b.kind) {
            r = a;
            for (size_t i = 0; i < 9; ++i) {
                r.c[i] += sign * b.c[i];
            }
            for (size_t i = 0; i < 3; ++i) {
                r.alpha[i] += sign * b.alpha[i];
            }
            return r;
        }
        return {};
    };

    auto sym_mul = [&](const SymVal& a, const SymVal& b) -> SymVal {
        if (a.IsScalarConst()) {
            return sym_scale(b, a.alpha[0]);
        }
        if (b.IsScalarConst()) {
            return sym_scale(a, b.alpha[0]);
        }
        auto mul_pure_chan = [](const SymVal& pure, const SymVal& chan) -> SymVal {
            SymVal r;
            r.valid = true;
            r.source_var = chan.source_var;
            r.comp = chan.comp;
            r.kind = chan.kind;
            for (int v = 0; v < 3; ++v) {
                const double cv = chan.c[v * 3];
                r.c[v * 3 + 0] = cv * pure.alpha[0];
                r.c[v * 3 + 1] = cv * pure.alpha[1];
                r.c[v * 3 + 2] = cv * pure.alpha[2];
            }
            r.alpha = {chan.alpha[0] * pure.alpha[0], chan.alpha[0] * pure.alpha[1],
                       chan.alpha[0] * pure.alpha[2]};
            return r;
        };
        if (a.source_var == 0 && b.source_var != 0 && b.IsConstInBary()) {
            return mul_pure_chan(a, b);
        }
        if (b.source_var == 0 && a.source_var != 0 && a.IsConstInBary()) {
            return mul_pure_chan(b, a);
        }
        return {};
    };

    auto matches_root = [](const SymVal& sv, double& scale_out) -> bool {
        if (!sv.valid || sv.source_var == 0) {
            return false;
        }
        const double k = sv.c[0];
        if (!std::isfinite(k) || std::abs(k) <= 1e-12) {
            return false;
        }
        const double tol = 1e-5 * std::abs(k);
        const auto near = [&](double x, double target) { return std::abs(x - target) <= tol; };
        if (!near(sv.c[1], -k) || !near(sv.c[2], -k) || !near(sv.c[3], 0.0) ||
            !near(sv.c[4], k) || !near(sv.c[5], 0.0) || !near(sv.c[6], 0.0) ||
            !near(sv.c[7], 0.0) || !near(sv.c[8], k) || !near(sv.alpha[0], 0.0) ||
            !near(sv.alpha[1], 0.0) || !near(sv.alpha[2], 0.0)) {
            return false;
        }
        scale_out = k;
        return true;
    };

    std::unordered_map<u32, std::vector<HwRoot>> cand_roots;
    std::unordered_map<u32, std::unordered_set<size_t>> cand_root_insts;

    for (size_t idx = first_function; idx < insts.size(); ++idx) {
        const Inst& inst = insts[idx];
        const u32* w = W(inst);
        const u32 res = ResultIdOf(inst, w);
        if (res == 0 || sym.contains(res) || !IsFloatType(w[1], 32)) {
            continue;
        }
        SymVal sv;
        if (inst.op == spv::OpCopyObject && inst.len == 4) {
            if (const auto a = get_sym(w[3])) {
                sv = *a;
            }
        } else if (inst.op == spv::OpFNegate && inst.len == 4) {
            if (const auto a = get_sym(w[3])) {
                sv = sym_scale(*a, -1.0);
            }
        } else if ((inst.op == spv::OpFAdd || inst.op == spv::OpFSub) && inst.len == 5) {
            const auto a = get_sym(w[3]);
            const auto b = get_sym(w[4]);
            if (a && b) {
                sv = sym_add(*a, *b, inst.op == spv::OpFAdd ? 1.0 : -1.0);
            }
        } else if (inst.op == spv::OpFMul && inst.len == 5) {
            const auto a = get_sym(w[3]);
            const auto b = get_sym(w[4]);
            if (a && b) {
                sv = sym_mul(*a, *b);
            }
        } else if (inst.op == spv::OpExtInst && glsl_ext_id != 0 && inst.len == 8 &&
                   w[3] == glsl_ext_id && w[4] == GLSLstd450Fma) {
            const auto a = get_sym(w[5]);
            const auto b = get_sym(w[6]);
            const auto c = get_sym(w[7]);
            if (a && b && c) {
                const SymVal ab = sym_mul(*a, *b);
                if (ab.valid) {
                    sv = sym_add(ab, *c, 1.0);
                }
            }
        }
        if (!sv.valid) {
            continue;
        }
        if (sv.source_var == 0) {
            sym[res] = sv;
            out.pure_bary_insts.push_back(idx);
            continue;
        }
        if (!cand_clean[sv.source_var]) {
            continue;
        }
        double scale = 1.0;
        if (matches_root(sv, scale)) {
            cand_roots[sv.source_var].push_back(
                {idx, res, sv.comp, sv.kind, static_cast<float>(scale)});
            cand_root_insts[sv.source_var].insert(idx);
        } else {
            sym[res] = sv;
            cand_owned_insts[sv.source_var].insert(idx);
            cand_owned_ids[sv.source_var].insert(res);
        }
    }

    // 4. Verify zero escaping uses of any pre-root SSA node owned by each smooth candidate.
    for (const auto& [var_id, var] : vars) {
        if (!cand_clean[var_id]) {
            continue;
        }
        if (cand_has_smooth[var_id]) {
            const auto r_it = cand_roots.find(var_id);
            if (r_it == cand_roots.end() || r_it->second.empty()) {
                continue;
            }
            const auto& o_insts = cand_owned_insts[var_id];
            const auto& o_ids = cand_owned_ids[var_id];
            const auto& r_insts = cand_root_insts[var_id];
            bool ok = true;
            for (u32 id : o_ids) {
                for (size_t u_idx : empty_users(id)) {
                    if (!o_insts.contains(u_idx) && !r_insts.contains(u_idx)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    break;
                }
            }
            if (!ok) {
                continue;
            }
            out.hw_vars[var_id] = r_it->second;
            out.var_prunables[var_id].assign(o_insts.begin(), o_insts.end());
            for (const HwRoot& root : r_it->second) {
                out.all_slots.insert({static_cast<u8>(var.location), root.component, root.kind});
            }
        }
        if (const auto f_it = cand_flat_acs.find(var_id);
            f_it != cand_flat_acs.end() && !f_it->second.empty()) {
            out.flat_vars.emplace(var_id, f_it->second);
        }
    }
}

void Rewriter::PromoteHwAndPrune(const HwAnalysis& hw) {
    prunable_inst.assign(insts.size(), false);
    alive.assign(insts.size(), true);

    std::unordered_map<HwSlotKey, u32,
                       decltype([](const HwSlotKey& k) {
                           return (static_cast<size_t>(k.location) << 16) ^
                                  (static_cast<size_t>(k.component) << 8) ^
                                  static_cast<size_t>(k.kind);
                       })>
        slot_index;
    for (size_t i = 0; i < packed.hw_slots.size(); ++i) {
        const HwInterpSlot& s = packed.hw_slots[i];
        slot_index.emplace(HwSlotKey{s.location, s.component, s.kind}, static_cast<u32>(i));
    }

    std::vector<u32> vars_to_promote;
    for (const auto& [var_id, var] : vars) {
        const auto f_it = hw.flat_vars.find(var_id);
        const auto h_it = hw.hw_vars.find(var_id);
        const bool has_flat = f_it != hw.flat_vars.end();
        const bool has_hw = h_it != hw.hw_vars.end();
        if (!has_flat && !has_hw) {
            continue;
        }
        if (has_flat &&
            (var.location >= 64u || (packed.flat_locations & (u64(1) << var.location)) == 0)) {
            continue;
        }
        if (has_hw) {
            bool all_present = !h_it->second.empty();
            for (const HwRoot& r : h_it->second) {
                if (!slot_index.contains({static_cast<u8>(var.location), r.component, r.kind})) {
                    all_present = false;
                    break;
                }
            }
            if (!all_present) {
                continue;
            }
        }
        vars_to_promote.push_back(var_id);
    }

    for (u32 var_id : vars_to_promote) {
        const PerVertexVar moved = vars.at(var_id);
        vars.erase(var_id);
        if (const auto f_it = hw.flat_vars.find(var_id); f_it != hw.flat_vars.end()) {
            promoted_flat.emplace(var_id, moved);
            for (const FlatAc& ac : f_it->second) {
                if (ac.is_vector) {
                    flat_vector_ac[ac.inst_idx] = var_id;
                } else {
                    scalar_flat_ptr[ac.ac_id] = var_id;
                    alive[ac.inst_idx] = false;
                    dead_ids.insert(ac.ac_id);
                }
            }
        } else {
            promoted_hw.emplace(var_id, moved);
        }
        if (const auto h_it = hw.hw_vars.find(var_id); h_it != hw.hw_vars.end()) {
            const u8 loc = static_cast<u8>(moved.location);
            for (const HwRoot& r : h_it->second) {
                active_roots.push_back(r);
                active_roots.back().component =
                    static_cast<u8>(slot_index.at({loc, r.component, r.kind}));
            }
            if (const auto p_it = hw.var_prunables.find(var_id); p_it != hw.var_prunables.end()) {
                for (size_t p_idx : p_it->second) {
                    prunable_inst[p_idx] = true;
                }
            }
        }
    }

    // Also allow DCE of unused Pure barycentric access/arithmetic instructions.
    for (size_t idx : hw.pure_bary_insts) {
        prunable_inst[idx] = true;
    }

    // Recompute fallback/remaining var counts & derived pointers for only remaining `vars`.
    flat_count = static_cast<u32>(promoted_flat.size());
    general_count = 0;
    for (const auto& [id, var] : vars) {
        (var.only_vertex0 ? flat_count : general_count)++;
    }
    need_general = general_count != 0;

    std::unordered_set<size_t> replaced_root_insts;
    replaced_root_insts.reserve(active_roots.size());
    for (const HwRoot& r : active_roots) {
        replaced_root_insts.insert(r.inst_idx);
    }

    // Iterative DCE over prunable instructions only.
    for (bool changed = true; changed;) {
        changed = false;
        std::unordered_set<u32> used_ids;
        used_ids.reserve(insts.size() - first_function);
        for (size_t idx = first_function; idx < insts.size(); ++idx) {
            if (!alive[idx] || replaced_root_insts.contains(idx)) {
                continue;
            }
            const Inst& inst = insts[idx];
            const u32* w = W(inst);
            ForEachInputOperand(inst, w, [&](u32 op_id) { used_ids.insert(op_id); });
        }
        for (size_t idx = first_function; idx < insts.size(); ++idx) {
            if (!alive[idx] || !prunable_inst[idx]) {
                continue;
            }
            const u32 res = ResultIdOf(insts[idx], W(insts[idx]));
            if (res != 0 && !used_ids.contains(res)) {
                alive[idx] = false;
                dead_ids.insert(res);
                changed = true;
            }
        }
    }

    // Check if any surviving function instruction still uses bary_var.
    bool bary_used = false;
    if (bary_var != 0) {
        for (size_t idx = first_function; idx < insts.size(); ++idx) {
            if (!alive[idx] || replaced_root_insts.contains(idx)) {
                continue;
            }
            const Inst& inst = insts[idx];
            const u32* w = W(inst);
            ForEachInputOperand(inst, w, [&](u32 op_id) {
                if (op_id == bary_var) {
                    bary_used = true;
                }
            });
            if (bary_used) {
                break;
            }
        }
    }
    keep_bary = need_general || bary_used;
}

void Rewriter::EmitHwRootReplacements() {
    if (active_roots.empty()) {
        return;
    }
    const u32 f32 = Type(spv::OpTypeFloat, {32});
    const u32 uint_t = Type(spv::OpTypeInt, {32, 0});
    const u32 f32_input_ptr = PointerType(spv::StorageClassInput, f32);
    for (const HwRoot& root : active_roots) {
        const u32 slot_idx = static_cast<u32>(root.component);
        const u32 hw_var = hw_vec_vars.at(slot_idx / 4u);
        const u32 lane = Constant(uint_t, slot_idx % 4u);
        const u32 ptr_id = NewId();
        Words w;
        Append(w, spv::OpAccessChain, {f32_input_ptr, ptr_id, hw_var, lane});
        if (std::abs(root.scale - 1.0f) < 1e-6f) {
            Append(w, spv::OpLoad, {f32, root.res_id, ptr_id});
        } else {
            const u32 raw_id = NewId();
            const u32 scale_const = Constant(f32, std::bit_cast<u32>(root.scale));
            Append(w, spv::OpLoad, {f32, raw_id, ptr_id});
            Append(w, spv::OpFMul, {f32, root.res_id, raw_id, scale_const});
        }
        root_replacements.emplace(root.inst_idx, std::move(w));
    }
}

void Rewriter::AnalyseUses() {
    for (const auto& [id, var] : vars) {
        derived[id] = id;
    }
    // Pointer chains rooted at a variable (also chains of chains), until nothing changes.
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t index = first_function; index < insts.size(); ++index) {
            const Inst& inst = insts[index];
            if ((inst.op == spv::OpAccessChain || inst.op == spv::OpInBoundsAccessChain) &&
                inst.len >= 4) {
                const u32* w = W(inst);
                const auto base = derived.find(w[3]);
                if (base != derived.end() && !derived.count(w[2])) {
                    derived[w[2]] = base->second;
                    changed = true;
                }
            }
        }
    }
    for (size_t index = first_function; index < insts.size(); ++index) {
        const Inst& inst = insts[index];
        const u32* w = W(inst);
        switch (inst.op) {
        case spv::OpAccessChain:
        case spv::OpInBoundsAccessChain: {
            if (inst.len < 4 || !derived.count(w[3])) {
                break;
            }
            const u32 result_type = w[1];
            if (!IsDecl(result_type, spv::OpTypePointer) ||
                defs[result_type][2] != spv::StorageClassInput) {
                Fail("access chain into a PerVertexKHR input with an unexpected result type");
            }
            auto cached = private_pointers.find(result_type);
            if (cached == private_pointers.end()) {
                cached = private_pointers
                             .emplace(result_type,
                                      PointerType(spv::StorageClassPrivate, defs[result_type][3]))
                             .first;
            }
            retype[w[2]] = cached->second;
            if (const auto var = vars.find(w[3]); var != vars.end()) {
                var->second.any_use = true;
                // Vertex index: the first index, a constant 0 keeps the input flat.
                bool zero = false;
                if (inst.len >= 5 && IsDecl(w[4], spv::OpConstant) && defs[w[4]].size() == 4) {
                    zero = IsDecl(defs[w[4]][1], spv::OpTypeInt) && defs[w[4]][3] == 0;
                }
                var->second.only_vertex0 &= zero;
            }
            break;
        }
        case spv::OpLoad:
            if (inst.len >= 4) {
                if (const auto var = vars.find(w[3]); var != vars.end()) {
                    var->second.any_use = true;
                    var->second.only_vertex0 = false;  // the whole array
                }
            }
            break;
        case spv::OpLabel:
        case spv::OpFunction:
        case spv::OpFunctionEnd:
            break;
        default: {
            // Any other instruction mentioning one of the pointers (a call, a store, a copy):
            // beyond what this rewrite handles. (False positives only cost the fallback.)
            for (u32 i = 1; i < inst.len; ++i) {
                if (derived.count(w[i])) {
                    Fail("PerVertexKHR input pointer used by " + std::to_string(inst.op));
                }
            }
            break;
        }
        }
    }
    for (auto& [id, var] : vars) {
        if (!var.any_use || force_flat) {
            var.only_vertex0 = true;
        }
        (var.only_vertex0 ? flat_count : general_count)++;
    }
    need_general = general_count != 0;
}

void Rewriter::CreateDeclarations() {
    const u32 f32 = Type(spv::OpTypeFloat, {32});
    const u32 vec3 = Type(spv::OpTypeVector, {f32, 3});
    const u32 vec4 = Type(spv::OpTypeVector, {f32, 4});
    for (auto& [id, var] : promoted_flat) {
        const u32 input_ptr = PointerType(spv::StorageClassInput, var.element);
        var.input = Variable(input_ptr, spv::StorageClassInput);
        Append(annotations, spv::OpDecorate, {var.input, spv::DecorationLocation, var.location});
        if (var.component != ~0u) {
            Append(annotations, spv::OpDecorate, {var.input, spv::DecorationComponent, var.component});
        }
        Append(annotations, spv::OpDecorate, {var.input, spv::DecorationFlat});
    }
    if (!active_roots.empty()) {
        const u32 vec4_ptr = PointerType(spv::StorageClassInput, vec4);
        const u32 num_vecs = static_cast<u32>((packed.hw_slots.size() + 3) / 4);
        hw_vec_vars.reserve(num_vecs);
        for (u32 v = 0; v < num_vecs; ++v) {
            const u32 hw_id = Variable(vec4_ptr, spv::StorageClassInput);
            hw_vec_vars.push_back(hw_id);
            Append(annotations, spv::OpDecorate,
                   {hw_id, spv::DecorationLocation, packed.hw_interp_base + v});
        }
    }
    // The new ordinary inputs, the Private arrays (the old variables), the barycentric input.
    for (auto& [id, var] : vars) {
        const u32 input_ptr = PointerType(spv::StorageClassInput, var.element);
        if (IsSplitVar(var)) {
            if (var.component != ~0u) {
                Fail("paired packed interpolation does not support Component decoration");
            }
            var.packed_fallback = Variable(input_ptr, spv::StorageClassInput);
            Append(annotations, spv::OpDecorate, {var.packed_fallback, spv::DecorationLocation,
                                                 var.location});
            Append(annotations, spv::OpDecorate, {var.packed_fallback, spv::DecorationFlat});
            const u32 slot =
                static_cast<u32>(std::popcount(packed.locations & ((u64(1) << var.location) - 1)));
            for (u32 byte = 0; byte < var.bytes.size(); ++byte) {
                var.bytes[byte] = Variable(input_ptr, spv::StorageClassInput);
                Append(annotations, spv::OpDecorate, {var.bytes[byte], spv::DecorationLocation,
                                                     packed.byte_base + 4 * slot + byte});
            }
            continue;
        }
        var.input = Variable(input_ptr, spv::StorageClassInput);
        Append(annotations, spv::OpDecorate, {var.input, spv::DecorationLocation, var.location});
        if (var.component != ~0u) {
            Append(annotations, spv::OpDecorate, {var.input, spv::DecorationComponent, var.component});
        }
        if (var.only_vertex0) {
            Append(annotations, spv::OpDecorate, {var.input, spv::DecorationFlat});
        }
    }
    if (keep_bary && bary_var == 0) {
        bary_var = Variable(PointerType(spv::StorageClassInput, vec3), spv::StorageClassInput);
        bary_created = true;
        Append(annotations, spv::OpDecorate,
               {bary_var, spv::DecorationBuiltIn, spv::BuiltInBaryCoordKHR});
    } else if (keep_bary) {
        const u32 pointer = defs[bary_var][1];
        const u32 pointee = defs[pointer][3];
        if (!IsDecl(pointee, spv::OpTypeVector) || defs[pointee][2] != f32 ||
            defs[pointee][3] != 3) {
            Fail("existing BaryCoordKHR input is not a vec3");
        }
    }
    // The old variables become Private arrays; their definitions move behind the new types.
    for (auto& [id, var] : vars) {
        const u32 private_ptr = PointerType(spv::StorageClassPrivate, var.array_type);
        const u32 var_id = id;
        added.insert(added.end(), {Header(spv::OpVariable, 4), private_ptr, var_id,
                                   static_cast<u32>(spv::StorageClassPrivate)});
    }
}

void Rewriter::BuildEntryCode() {
    Words& out = entry_code;
    const auto emit = [&](u32 op, u32 type, std::initializer_list<u32> operands) {
        const u32 id = NewId();
        out.push_back(Header(op, operands.size() + 3));
        out.push_back(type);
        out.push_back(id);
        out.insert(out.end(), operands.begin(), operands.end());
        return id;
    };

    const u32 f32 = Type(spv::OpTypeFloat, {32});
    const u32 vec3 = Type(spv::OpTypeVector, {f32, 3});
    const u32 bool_type = Type(spv::OpTypeBool, {});
    std::array<std::array<u32, 3>, 3> coef{};  // coef[k][i]: weight of y_k in vertex i
    u32 good{};

    if (need_general) {
        const u32 b = emit(spv::OpLoad, vec3, {bary_var});
        const u32 db_x = emit(spv::OpDPdxFine, vec3, {b});
        const u32 db_y = emit(spv::OpDPdyFine, vec3, {b});
        const auto extract = [&](u32 v) {
            return std::array<u32, 3>{emit(spv::OpCompositeExtract, f32, {v, 0}),
                                      emit(spv::OpCompositeExtract, f32, {v, 1}),
                                      emit(spv::OpCompositeExtract, f32, {v, 2})};
        };
        const auto r0 = extract(b);
        const auto r1 = extract(db_x);
        const auto r2 = extract(db_y);
        const auto cross = [&](const std::array<u32, 3>& a, const std::array<u32, 3>& c) {
            const auto component = [&](int i, int j) {  // a_i c_j - a_j c_i
                const u32 p = emit(spv::OpFMul, f32, {a[i], c[j]});
                const u32 q = emit(spv::OpFMul, f32, {a[j], c[i]});
                return emit(spv::OpFSub, f32, {p, q});
            };
            return std::array<u32, 3>{component(1, 2), component(2, 0), component(0, 1)};
        };
        const auto c0 = cross(r1, r2);
        const auto c1 = cross(r2, r0);
        const auto c2 = cross(r0, r1);
        const std::array<std::array<u32, 3>, 3> cols{c0, c1, c2};
        // det = r0 . c0
        const u32 d0 = emit(spv::OpFMul, f32, {r0[0], c0[0]});
        const u32 d1 = emit(spv::OpFMul, f32, {r0[1], c0[1]});
        const u32 d2 = emit(spv::OpFMul, f32, {r0[2], c0[2]});
        const u32 det = emit(spv::OpFAdd, f32, {emit(spv::OpFAdd, f32, {d0, d1}), d2});
        // Well-conditioned when 3 det^2 / (|r1|^2 |r2|^2) (the squared sine of the angle between
        // the gradients) is above 1e-6; NaN and zero compare false.
        const u32 dot1 = emit(spv::OpDot, f32, {db_x, db_x});
        const u32 dot2 = emit(spv::OpDot, f32, {db_y, db_y});
        const u32 zero = Constant(f32, std::bit_cast<u32>(0.0f));
        const u32 one = Constant(f32, std::bit_cast<u32>(1.0f));
        const u32 three = Constant(f32, std::bit_cast<u32>(3.0f));
        const u32 threshold = Constant(f32, std::bit_cast<u32>(1e-6f));
        const u32 lhs = emit(spv::OpFMul, f32, {emit(spv::OpFMul, f32, {det, det}), three});
        const u32 rhs =
            emit(spv::OpFMul, f32, {emit(spv::OpFMul, f32, {dot1, dot2}), threshold});
        good = emit(spv::OpFOrdGreaterThan, bool_type, {lhs, rhs});
        const u32 rdet = emit(spv::OpFDiv, f32, {one, det});
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < 3; ++i) {
                const u32 scaled = emit(spv::OpFMul, f32, {cols[k][i], rdet});
                coef[k][i] = emit(spv::OpSelect, f32, {good, scaled, k == 0 ? one : zero});
            }
        }
    }

    for (const auto& [id, var] : vars) {
        const auto reconstruct = [&](u32 input) {
            const u32 a = emit(spv::OpLoad, var.element, {input});
            std::array<u32, 3> vertices{a, a, a};
            if (var.only_vertex0) {
                return vertices;
            }
            const u32 dx = emit(spv::OpDPdxFine, var.element, {a});
            const u32 dy = emit(spv::OpDPdyFine, var.element, {a});
            const bool vector = IsDecl(var.element, spv::OpTypeVector);
            const auto scale = [&](u32 value, u32 factor) {
                return emit(vector ? static_cast<u32>(spv::OpVectorTimesScalar)
                                   : static_cast<u32>(spv::OpFMul), var.element, {value, factor});
            };
            for (int i = 0; i < 3; ++i) {
                const u32 s0 = scale(a, coef[0][i]);
                const u32 s1 = scale(dx, coef[1][i]);
                const u32 s2 = scale(dy, coef[2][i]);
                vertices[i] = emit(spv::OpFAdd, var.element,
                                   {emit(spv::OpFAdd, var.element, {s0, s1}), s2});
            }
            return vertices;
        };
        std::array<u32, 3> vertices{};
        if (var.input) {
            vertices = reconstruct(var.input);
        } else {
            const bool vector = IsDecl(var.element, spv::OpTypeVector);
            const u32 width = vector ? defs[var.element][3] : 1u;
            const u32 uint = Type(spv::OpTypeInt, {32, 0});
            const u32 uint_w = vector ? Type(spv::OpTypeVector, {uint, width}) : uint;
            const u32 bool_w = vector ? Type(spv::OpTypeVector, {bool_type, width}) : bool_type;
            const auto splat = [&](u32 scalar_val, u32 vec_t) {
                if (!vector) {
                    return scalar_val;
                }
                if (width == 2) {
                    return emit(spv::OpCompositeConstruct, vec_t, {scalar_val, scalar_val});
                }
                if (width == 3) {
                    return emit(spv::OpCompositeConstruct, vec_t,
                                {scalar_val, scalar_val, scalar_val});
                }
                return emit(spv::OpCompositeConstruct, vec_t,
                            {scalar_val, scalar_val, scalar_val, scalar_val});
            };
            const u32 half_w = splat(Constant(f32, std::bit_cast<u32>(0.5f)), var.element);
            const u32 mask_w = splat(Constant(uint, 255), uint_w);
            std::array<u32, 3> packed_bits{};
            for (u32 byte = 0; byte < var.bytes.size(); ++byte) {
                const auto channels = reconstruct(var.bytes[byte]);
                const u32 shift_w = splat(Constant(uint, byte * 8), uint_w);
                for (size_t i = 0; i < packed_bits.size(); ++i) {
                    const u32 rounded = emit(spv::OpFAdd, var.element, {channels[i], half_w});
                    const u32 integer = emit(spv::OpConvertFToU, uint_w, {rounded});
                    const u32 masked = emit(spv::OpBitwiseAnd, uint_w, {integer, mask_w});
                    const u32 bits = emit(spv::OpShiftLeftLogical, uint_w, {masked, shift_w});
                    packed_bits[i] =
                        byte ? emit(spv::OpBitwiseOr, uint_w, {packed_bits[i], bits}) : bits;
                }
            }
            // Averaging the bytes independently in a degenerate triangle can invent a
            // completely unrelated half-float pair. Fall back to one coherent vertex word.
            const u32 use_reconstructed = splat(good, bool_w);
            const u32 fallback = emit(spv::OpLoad, var.element, {var.packed_fallback});
            for (size_t i = 0; i < vertices.size(); ++i) {
                const u32 reconstructed = emit(spv::OpBitcast, var.element, {packed_bits[i]});
                vertices[i] = emit(spv::OpSelect, var.element,
                                   {use_reconstructed, reconstructed, fallback});
            }
        }
        const u32 array = emit(spv::OpCompositeConstruct, var.array_type,
                               {vertices[0], vertices[1], vertices[2]});
        Append(out, spv::OpStore, {id, array});
    }
}

void Rewriter::Assemble() {
    // Final layout. `out` is the result; the sections are the original order with insertions.
    Words out;
    out.reserve(code.size() + added.size() + entry_code.size() + 64);
    out.insert(out.end(), code.begin(), code.begin() + 5);
    out[3] = bound;

    const bool general_capabilities = need_general;
    const bool drop_bary_global = !keep_bary && bary_var != 0;
    bool capabilities_done = false, extension_done = false, annotations_done = false;
    bool declarations_done = false;
    bool in_entry_function = false, entry_code_done = false;

    const auto want_capabilities = [&] {
        if (!capabilities_done) {
            capabilities_done = true;
            if (general_capabilities) {
                if (!capabilities.count(spv::CapabilityFragmentBarycentricKHR)) {
                    Append(out, spv::OpCapability, {spv::CapabilityFragmentBarycentricKHR});
                }
                if (!capabilities.count(spv::CapabilityDerivativeControl)) {
                    Append(out, spv::OpCapability, {spv::CapabilityDerivativeControl});
                }
            }
        }
    };
    const auto want_extension = [&] {
        if (!extension_done) {
            extension_done = true;
            if (general_capabilities && !has_extension) {
                const size_t chars = std::strlen(kBarycentricExtension) + 1;
                const size_t words = (chars + 3) / 4;
                out.push_back(Header(spv::OpExtension, words + 1));
                const size_t at = out.size();
                out.resize(at + words, 0);
                std::memcpy(&out[at], kBarycentricExtension, chars);
            }
        }
    };

    for (size_t index = 0; index < insts.size(); ++index) {
        const Inst& inst = insts[index];
        const u32* w = W(inst);
        const u32 op = inst.op;
        if (op == spv::OpCapability && drop_bary_global && inst.len >= 2 &&
            w[1] == spv::CapabilityFragmentBarycentricKHR) {
            continue;
        }
        if (op == spv::OpExtension && drop_bary_global &&
            std::strncmp(reinterpret_cast<const char*>(w + 1), kBarycentricExtension,
                         (inst.len - 1) * 4) == 0) {
            continue;
        }
        if (op != spv::OpCapability) {
            want_capabilities();
        }
        if (op == spv::OpExtInstImport || op == spv::OpMemoryModel) {
            want_extension();
        }
        if (!annotations_done && StartsDeclarations(op)) {
            annotations_done = true;
            out.insert(out.end(), annotations.begin(), annotations.end());
        }
        if (op == spv::OpFunction && !declarations_done) {
            declarations_done = true;
            out.insert(out.end(), added.begin(), added.end());
        }

        if ((op == spv::OpName || op == spv::OpMemberName) &&
            (dead_ids.contains(w[1]) || promoted_flat.contains(w[1]) ||
             promoted_hw.contains(w[1]) || (drop_bary_global && w[1] == bary_var))) {
            continue;
        }
        if (op == spv::OpDecorate &&
            (dead_ids.contains(w[1]) || promoted_flat.contains(w[1]) ||
             promoted_hw.contains(w[1]) || (drop_bary_global && w[1] == bary_var))) {
            continue;
        }
        if (op == spv::OpDecorate && vars.count(w[1]) &&
            (w[2] == spv::DecorationPerVertexKHR || w[2] == spv::DecorationLocation ||
             w[2] == spv::DecorationComponent)) {
            continue;
        }
        if (op == spv::OpVariable && index < first_function &&
            (vars.count(w[2]) || promoted_flat.contains(w[2]) || promoted_hw.contains(w[2]) ||
             (drop_bary_global && w[2] == bary_var))) {
            continue;
        }
        if (op == spv::OpEntryPoint && index == entry_point_index) {
            // [hdr, model, function, name..., interface...]
            size_t name_end = 3;
            while (name_end < inst.len) {
                const u32 word = w[name_end++];
                if ((word & 0xff) == 0 || (word & 0xff00) == 0 || (word & 0xff0000) == 0 ||
                    (word & 0xff000000) == 0) {
                    break;
                }
            }
            Words entry(w, w + name_end);
            for (size_t i = name_end; i < inst.len; ++i) {
                const u32 iface_id = w[i];
                if (promoted_flat.contains(iface_id) || promoted_hw.contains(iface_id) ||
                    (drop_bary_global && iface_id == bary_var)) {
                    continue;
                }
                if (version >= kSpirv14 || !vars.count(iface_id)) {
                    entry.push_back(iface_id);  // 1.4+ lists Private globals too
                }
            }
            for (const auto& [id, var] : promoted_flat) {
                entry.push_back(var.input);
            }
            entry.insert(entry.end(), hw_vec_vars.begin(), hw_vec_vars.end());
            for (const auto& [id, var] : vars) {
                if (var.input) {
                    entry.push_back(var.input);
                } else {
                    entry.push_back(var.packed_fallback);
                    entry.insert(entry.end(), var.bytes.begin(), var.bytes.end());
                }
            }
            if (bary_created && keep_bary) {
                entry.push_back(bary_var);
            }
            entry[0] = Header(spv::OpEntryPoint, entry.size());
            out.insert(out.end(), entry.begin(), entry.end());
            continue;
        }

        if (index >= first_function) {
            if (!alive.empty() && !alive[index]) {
                continue;
            }
            if (const auto rep = root_replacements.find(index); rep != root_replacements.end()) {
                out.insert(out.end(), rep->second.begin(), rep->second.end());
                continue;
            }
            if (const auto fvec = flat_vector_ac.find(index); fvec != flat_vector_ac.end()) {
                const u32 flat_var = promoted_flat.at(fvec->second).input;
                Append(out, op, {w[1], w[2], flat_var, w[5]});
                continue;
            }
            if (op == spv::OpLoad && inst.len >= 4) {
                if (const auto sit = scalar_flat_ptr.find(w[3]); sit != scalar_flat_ptr.end()) {
                    const u32 flat_var = promoted_flat.at(sit->second).input;
                    const size_t at = out.size();
                    out.insert(out.end(), w, w + inst.len);
                    out[at + 3] = flat_var;
                    continue;
                }
            }
        }

        if ((op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain) && index > first_function) {
            if (const auto it = retype.find(w[2]); it != retype.end()) {
                out.insert(out.end(), w, w + inst.len);
                out[out.size() - inst.len + 1] = it->second;
                continue;
            }
        }

        if (op == spv::OpFunction) {
            in_entry_function = w[2] == entry_function;
        }
        const bool after_variables = in_entry_function && !entry_code_done &&
                                     op != spv::OpFunction && op != spv::OpFunctionParameter &&
                                     op != spv::OpLabel && op != spv::OpVariable;
        if (after_variables) {
            entry_code_done = true;
            out.insert(out.end(), entry_code.begin(), entry_code.end());
        }
        out.insert(out.end(), w, w + inst.len);
    }
    if (!entry_code_done) {
        Fail("entry function not found");
    }
    result = std::move(out);
}

PerVertexMaskInfo Rewriter::Inspect() {
    ParseInstructions();
    CollectModule();
    PerVertexMaskInfo info;
    if (entry_points != 1 || entry_function == 0) {
        return info;
    }
    for (const auto& [var_id, ptr_type] : input_vars) {
        if (decorated_builtin.count(var_id)) {
            continue;
        }
        const auto dec_it = all_decorations.find(var_id);
        if (dec_it == all_decorations.end()) {
            continue;
        }
        u32 loc = ~0u;
        for (const auto& [dec, ops] : dec_it->second) {
            if (dec == spv::DecorationLocation && !ops.empty()) {
                loc = ops[0];
            }
        }
        if (loc == ~0u) {
            continue;
        }
        u32 count = 1;
        if (!vars.count(var_id) && IsDecl(ptr_type, spv::OpTypePointer)) {
            const u32 pointee = defs[ptr_type][3];
            if (IsDecl(pointee, spv::OpTypeArray)) {
                const u32 len_id = defs[pointee][3];
                if (IsDecl(len_id, spv::OpConstant) && defs[len_id].size() >= 4) {
                    count = defs[len_id][3];
                }
            }
        }
        for (u32 i = 0; i < count && loc + i < 64; ++i) {
            info.all_inputs |= u64(1) << (loc + i);
        }
        info.top_input_loc = std::max(info.top_input_loc, loc + count);
    }
    if (vars.empty()) {
        info.ok = true;
        return info;
    }
    ValidateVars();
    AnalyseUses();

    std::unordered_map<u32, u64> val_locs;
    for (const auto& [id, var] : vars) {
        if (var.any_use && !var.only_vertex0 && var.location < 64) {
            const u64 bit = u64(1) << var.location;
            info.per_vertex_general |= bit;
            val_locs[id] = bit;
        }
    }
    if (info.per_vertex_general != 0) {
        for (bool changed = true; changed;) {
            changed = false;
            const auto add = [&](u32 res, u64 mask) {
                if (!mask) {
                    return;
                }
                u64& cur = val_locs[res];
                if ((cur | mask) != cur) {
                    cur |= mask;
                    changed = true;
                }
            };
            const auto get = [&](u32 id) -> u64 {
                const auto it = val_locs.find(id);
                return it != val_locs.end() ? it->second : 0ULL;
            };
            for (size_t index = first_function; index < insts.size(); ++index) {
                const Inst& inst = insts[index];
                const u32* w = W(inst);
                switch (inst.op) {
                case spv::OpAccessChain:
                case spv::OpInBoundsAccessChain:
                case spv::OpLoad:
                case spv::OpCompositeExtract:
                case spv::OpCopyObject:
                    if (inst.len >= 4) {
                        add(w[2], get(w[3]));
                    }
                    break;
                case spv::OpCompositeInsert:
                    if (inst.len >= 5) {
                        add(w[2], get(w[3]) | get(w[4]));
                    }
                    break;
                case spv::OpVectorShuffle:
                    if (inst.len >= 5) {
                        add(w[2], get(w[3]) | get(w[4]));
                    }
                    break;
                case spv::OpSelect:
                    if (inst.len >= 6) {
                        add(w[2], get(w[4]) | get(w[5]));
                    }
                    break;
                case spv::OpPhi:
                    for (u32 j = 3; j + 1 < inst.len; j += 2) {
                        add(w[2], get(w[j]));
                    }
                    break;
                case spv::OpBitcast:
                    if (inst.len >= 4) {
                        info.per_vertex_bitcast |= get(w[3]);
                    }
                    break;
                default:
                    break;
                }
            }
        }
    }
    info.ok = true;
    return info;
}

PerVertexRewrite Rewriter::Run() {
    ParseInstructions();
    CollectModule();
    PerVertexRewrite rewrite;
    if (vars.empty()) {
        rewrite.ok = true;
        rewrite.spirv.assign(code.begin(), code.end());
        return rewrite;
    }
    ValidateVars();
    AnalyseUses();
    keep_bary = need_general;
    if (!force_flat && (packed.flat_locations != 0 || !packed.hw_slots.empty())) {
        HwAnalysis hw;
        AnalyseHw(hw);
        PromoteHwAndPrune(hw);
    }
    CreateDeclarations();
    EmitHwRootReplacements();
    BuildEntryCode();
    Assemble();
    rewrite.ok = true;
    rewrite.spirv = std::move(result);
    rewrite.flat_inputs = flat_count;
    rewrite.interpolated_inputs = general_count;
    return rewrite;
}

HwInterpPlan Rewriter::PlanHw(u64 written_locations, u32 free_base) {
    ParseInstructions();
    CollectModule();
    HwInterpPlan plan;
    plan.hw_base = free_base;
    if (entry_points != 1 || entry_function == 0) {
        return plan;
    }
    if (vars.empty()) {
        plan.ok = true;
        return plan;
    }
    ValidateVars();
    AnalyseUses();
    HwAnalysis hw;
    AnalyseHw(hw);

    std::set<HwSlotKey> selected_slots;
    for (const auto& [var_id, var] : vars) {
        if (var.location >= 32u || (written_locations & (u64(1) << var.location)) == 0) {
            if (var.location >= 32u && var.location < 64u &&
                (written_locations & (u64(1) << var.location)) != 0 && !var.only_vertex0) {
                plan.fallback_locations |= u64(1) << var.location;
            }
            continue;
        }
        const u64 bit = u64(1) << var.location;
        const bool has_flat = hw.flat_vars.contains(var_id);
        const auto hw_it = hw.hw_vars.find(var_id);
        const bool has_hw = hw_it != hw.hw_vars.end();
        if (has_flat) {
            plan.flat_locations |= bit;
        }
        if (has_hw) {
            for (const HwRoot& r : hw_it->second) {
                selected_slots.insert({static_cast<u8>(var.location), r.component, r.kind});
            }
        }
        if (!has_flat && !has_hw && !var.only_vertex0) {
            plan.fallback_locations |= bit;
        }
    }
    plan.hw_slots.reserve(selected_slots.size());
    for (const HwSlotKey& k : selected_slots) {
        plan.hw_slots.push_back({k.location, k.component, k.kind});
    }
    plan.ok = true;
    return plan;
}

} // namespace

bool HasPerVertexInputs(std::span<const u32> spirv) {
    if (spirv.size() < 5 || spirv[0] != spv::MagicNumber) {
        return false;
    }
    for (size_t i = 5; i < spirv.size();) {
        const u32 len = spirv[i] >> spv::WordCountShift;
        if (len == 0 || i + len > spirv.size()) {
            return false;
        }
        if ((spirv[i] & spv::OpCodeMask) == spv::OpDecorate && len >= 3 &&
            spirv[i + 2] == spv::DecorationPerVertexKHR) {
            return true;
        }
        i += len;
    }
    return false;
}

PerVertexMaskInfo InspectPerVertexInputs(std::span<const u32> spirv) {
    PerVertexMaskInfo failure;
    try {
        if (spirv.size() < 5 || spirv[0] != spv::MagicNumber) {
            return failure;
        }
        return Rewriter{spirv, false, {}}.Inspect();
    } catch (...) {
        return failure;
    }
}

HwInterpPlan PlanPerVertexHwInterp(std::span<const u32> spirv, u64 written_locations, u32 free_base) {
    HwInterpPlan failure;
    failure.hw_base = free_base;
    try {
        if (spirv.size() < 5 || spirv[0] != spv::MagicNumber) {
            return failure;
        }
        return Rewriter{spirv, false, {}}.PlanHw(written_locations, free_base);
    } catch (...) {
        return failure;
    }
}

PerVertexRewrite RewritePerVertexInputs(std::span<const u32> spirv, bool force_flat,
                                        PackedVaryingSpec packed) {
    PerVertexRewrite failure;
    try {
        if (spirv.size() < 5) {
            throw std::runtime_error("not a SPIR-V module");
        }
        return Rewriter{spirv, force_flat, packed}.Run();
    } catch (const std::exception& e) {
        failure.error = e.what();
    }
    return failure;
}

PerVertexRewrite RewritePerVertexInputs(std::span<const u32> spirv, bool force_flat,
                                        bool split_packed) {
    return RewritePerVertexInputs(
        spirv, force_flat, PackedVaryingSpec{split_packed ? 0xfULL : 0ULL, 4u});
}

PerVertexRewrite RewritePackedVertexOutputs(std::span<const u32> spirv, PackedVaryingSpec packed) {
    PerVertexRewrite result;
    if (spirv.size() < 5 || spirv[0] != spv::MagicNumber) {
        result.error = "invalid vertex SPIR-V";
        return result;
    }
    if (packed.locations == 0 && packed.hw_slots.empty()) {
        result.ok = true;
        result.spirv.assign(spirv.begin(), spirv.end());
        return result;
    }
    std::vector<Inst> instructions;
    for (size_t pos = 5; pos < spirv.size();) {
        const u32 len = spirv[pos] >> spv::WordCountShift;
        if (!len || pos + len > spirv.size()) {
            result.error = "invalid vertex instruction length";
            return result;
        }
        instructions.push_back({pos, spirv[pos] & spv::OpCodeMask, len});
        pos += len;
    }
    u32 bound = spirv[3];
    std::map<u32, u32> locations, output_pointers, output_vars;
    std::set<u32> builtins;
    u32 vertex_entry = 0;
    u32 glsl_ext = 0;
    u32 uint = 0, sint = 0, float_type = 0;
    std::array<u32, 5> float_vecs{};
    std::array<u32, 5> uint_vecs{};
    std::array<u32, 5> sint_vecs{};
    for (const auto& op : instructions) {
        const u32* w = spirv.data() + op.pos;
        switch (op.op) {
        case spv::OpExtInstImport:
            if (op.len >= 3 && std::strncmp(reinterpret_cast<const char*>(w + 2),
                                             "GLSL.std.450", (op.len - 2) * 4) == 0) {
                glsl_ext = w[1];
            }
            break;
        case spv::OpEntryPoint:
            if (w[1] == spv::ExecutionModelVertex) vertex_entry = w[2];
            break;
        case spv::OpDecorate:
            if (w[2] == spv::DecorationLocation && op.len >= 4) locations.emplace(w[1], w[3]);
            if (w[2] == spv::DecorationBuiltIn) builtins.insert(w[1]);
            break;
        case spv::OpTypeInt:
            if (w[2] == 32 && w[3] == 0) uint = w[1];
            if (w[2] == 32 && w[3] == 1) sint = w[1];
            break;
        case spv::OpTypeFloat:
            if (w[2] == 32) float_type = w[1];
            break;
        case spv::OpTypeVector:
            if (w[3] >= 2 && w[3] <= 4) {
                if (w[2] == uint) uint_vecs[w[3]] = w[1];
                if (w[2] == sint) sint_vecs[w[3]] = w[1];
                if (w[2] == float_type) float_vecs[w[3]] = w[1];
            }
            break;
        case spv::OpTypePointer:
            if (w[2] == spv::StorageClassOutput) output_pointers.emplace(w[1], w[3]);
            break;
        case spv::OpVariable:
            if (w[3] == spv::StorageClassOutput) output_vars.emplace(w[2], w[1]);
            break;
        default:
            break;
        }
    }
    if (!vertex_entry || !float_type) {
        result.error = "missing vertex entry point or float32 type";
        return result;
    }

    struct SplitOut {
        u32 loc{};
        u32 orig_var{};
        u32 orig_ptr{};
        u32 pointee{};
        u32 width{};
        std::array<u32, 4> byte_vars{};
    };
    struct HwOutVar {
        u32 loc{};
        u32 orig_var{};
        u32 pointee{};
        u32 elem_type{};
        u32 width{};
        bool is_uint{};
    };
    std::vector<SplitOut> split_outs;
    std::unordered_map<u32, HwOutVar> hw_out_vars;
    std::map<u32, u32> loc_to_var;
    for (const auto& [id, loc] : locations) {
        if (!output_vars.contains(id) || builtins.contains(id)) continue;
        if (!loc_to_var.emplace(loc, id).second) {
            result.error = "duplicate vertex output location";
            return result;
        }
    }
    for (u32 loc = 0; loc < 64; ++loc) {
        if ((packed.locations & (u64(1) << loc)) == 0) continue;
        const auto var_it = loc_to_var.find(loc);
        if (var_it == loc_to_var.end()) {
            result.error = "missing requested vertex output location";
            return result;
        }
        const u32 orig_var = var_it->second;
        const u32 orig_ptr = output_vars.at(orig_var);
        const u32 pointee = output_pointers.at(orig_ptr);
        u32 width = 0;
        if (pointee == float_type) {
            width = 1;
        } else {
            for (u32 w = 2; w <= 4; ++w) {
                if (pointee == float_vecs[w]) {
                    width = w;
                    break;
                }
            }
        }
        if (width == 0) {
            result.error = "packed vertex output must be float or float vector";
            return result;
        }
        split_outs.push_back({loc, orig_var, orig_ptr, pointee, width, {}});
    }

    bool need_half = false;
    bool need_byte = false;
    for (const HwInterpSlot& slot : packed.hw_slots) {
        if (slot.kind == HwSubKind::HalfLo || slot.kind == HwSubKind::HalfHi) {
            need_half = true;
        } else {
            need_byte = true;
        }
        if (hw_out_vars.contains(slot.location)) continue;
        const auto var_it = loc_to_var.find(slot.location);
        if (var_it == loc_to_var.end()) {
            result.error = "missing requested vertex output location for hw_interp";
            return result;
        }
        const u32 orig_var = var_it->second;
        const u32 orig_ptr = output_vars.at(orig_var);
        const u32 pointee = output_pointers.at(orig_ptr);
        u32 width = 0;
        u32 elem_type = 0;
        bool is_uint = false;
        if (pointee == float_type) {
            width = 1;
            elem_type = float_type;
        } else if (pointee == uint) {
            width = 1;
            elem_type = uint;
            is_uint = true;
        } else if (pointee == sint) {
            width = 1;
            elem_type = sint;
        } else {
            for (u32 w = 2; w <= 4; ++w) {
                if (pointee == float_vecs[w]) {
                    width = w;
                    elem_type = float_type;
                    break;
                }
                if (pointee == uint_vecs[w]) {
                    width = w;
                    elem_type = uint;
                    is_uint = true;
                    break;
                }
                if (pointee == sint_vecs[w]) {
                    width = w;
                    elem_type = sint;
                    break;
                }
            }
        }
        if (width == 0) {
            result.error = "hw_interp vertex output must be 32-bit scalar or vector";
            return result;
        }
        hw_out_vars.emplace(slot.location, HwOutVar{slot.location, orig_var, pointee, elem_type,
                                                    width, is_uint});
    }

    Words type_decls, declarations, decorations;
    const bool need_new_glsl = need_half && glsl_ext == 0;
    if (need_new_glsl) {
        glsl_ext = bound++;
    }
    if (!uint) {
        uint = bound++;
        Append(type_decls, spv::OpTypeInt, {uint, 32, 0});
    }
    uint_vecs[1] = uint;
    for (const auto& s : split_outs) {
        if (s.width > 1 && !uint_vecs[s.width]) {
            uint_vecs[s.width] = bound++;
            Append(type_decls, spv::OpTypeVector, {uint_vecs[s.width], uint, s.width});
        }
    }
    if (need_half && !float_vecs[2]) {
        float_vecs[2] = bound++;
        Append(type_decls, spv::OpTypeVector, {float_vecs[2], float_type, 2});
    }
    u32 float_vec4_out_ptr = 0;
    if (!packed.hw_slots.empty()) {
        if (!float_vecs[4]) {
            float_vecs[4] = bound++;
            Append(type_decls, spv::OpTypeVector, {float_vecs[4], float_type, 4});
        }
        for (const auto& [ptr_id, pointee] : output_pointers) {
            if (pointee == float_vecs[4]) {
                float_vec4_out_ptr = ptr_id;
                break;
            }
        }
        if (!float_vec4_out_ptr) {
            float_vec4_out_ptr = bound++;
            Append(type_decls, spv::OpTypePointer,
                   {float_vec4_out_ptr, spv::StorageClassOutput, float_vecs[4]});
        }
    }

    struct WidthConsts {
        u32 mask{};
        std::array<u32, 4> shifts{};
    };
    std::array<WidthConsts, 5> width_consts{};
    const auto get_width_consts = [&](u32 width) -> const WidthConsts& {
        auto& wc = width_consts[width];
        if (wc.mask != 0) return wc;
        const auto make_c = [&](u32 value) {
            const u32 scalar = bound++;
            Append(declarations, spv::OpConstant, {uint, scalar, value});
            if (width == 1) return scalar;
            const u32 vec = bound++;
            if (width == 2) {
                Append(declarations, spv::OpConstantComposite, {uint_vecs[2], vec, scalar, scalar});
            } else if (width == 3) {
                Append(declarations, spv::OpConstantComposite,
                       {uint_vecs[3], vec, scalar, scalar, scalar});
            } else {
                Append(declarations, spv::OpConstantComposite,
                       {uint_vecs[4], vec, scalar, scalar, scalar, scalar});
            }
            return vec;
        };
        wc.mask = make_c(255);
        wc.shifts = {make_c(0), make_c(8), make_c(16), make_c(24)};
        return wc;
    };

    std::vector<u32> added_outputs;
    added_outputs.reserve(split_outs.size() * 4 + (packed.hw_slots.size() + 3) / 4);
    for (auto& s : split_outs) {
        get_width_consts(s.width);
        const u32 slot =
            static_cast<u32>(std::popcount(packed.locations & ((u64(1) << s.loc) - 1)));
        for (u32 byte = 0; byte < 4; ++byte) {
            const u32 out_id = s.byte_vars[byte] = bound++;
            added_outputs.push_back(out_id);
            Append(declarations, spv::OpVariable, {s.orig_ptr, out_id, spv::StorageClassOutput});
            Append(decorations, spv::OpDecorate,
                   {out_id, spv::DecorationLocation, packed.byte_base + 4 * slot + byte});
        }
    }

    u32 zero_f32 = 0;
    std::vector<u32> hw_vec_vars;
    if (!packed.hw_slots.empty()) {
        if (need_byte) {
            get_width_consts(1);
        }
        zero_f32 = bound++;
        Append(declarations, spv::OpConstant, {float_type, zero_f32, 0u});
        const u32 num_vecs = static_cast<u32>((packed.hw_slots.size() + 3) / 4);
        hw_vec_vars.reserve(num_vecs);
        for (u32 v = 0; v < num_vecs; ++v) {
            const u32 out_id = bound++;
            hw_vec_vars.push_back(out_id);
            added_outputs.push_back(out_id);
            Append(declarations, spv::OpVariable,
                   {float_vec4_out_ptr, out_id, spv::StorageClassOutput});
            Append(decorations, spv::OpDecorate,
                   {out_id, spv::DecorationLocation, packed.hw_interp_base + v});
        }
    }

    const auto emit_stores = [&](Words& out) {
        const auto emit = [&](u32 opcode, u32 type, std::initializer_list<u32> operands) {
            const u32 id = bound++;
            out.push_back(Header(opcode, operands.size() + 3));
            out.push_back(type);
            out.push_back(id);
            out.insert(out.end(), operands.begin(), operands.end());
            return id;
        };
        for (const auto& s : split_outs) {
            const auto& wc = width_consts[s.width];
            const u32 uint_t = uint_vecs[s.width];
            const u32 value = emit(spv::OpLoad, s.pointee, {s.orig_var});
            const u32 word = emit(spv::OpBitcast, uint_t, {value});
            for (u32 byte = 0; byte < 4; ++byte) {
                const u32 shifted = emit(spv::OpShiftRightLogical, uint_t, {word, wc.shifts[byte]});
                const u32 bval = emit(spv::OpBitwiseAnd, uint_t, {shifted, wc.mask});
                const u32 numeric = emit(spv::OpConvertUToF, s.pointee, {bval});
                Append(out, spv::OpStore, {s.byte_vars[byte], numeric});
            }
        }
        if (!packed.hw_slots.empty()) {
            std::unordered_map<u32, u32> loaded_loc;
            std::unordered_map<u32, u32> word_comp;
            std::unordered_map<u32, u32> unpacked_half;
            std::vector<u32> lane_vals;
            lane_vals.reserve(packed.hw_slots.size());
            for (const HwInterpSlot& slot : packed.hw_slots) {
                const HwOutVar& hv = hw_out_vars.at(slot.location);
                if (slot.component >= hv.width) {
                    lane_vals.push_back(zero_f32);
                    continue;
                }
                const u32 key = (u32(slot.location) << 8) | u32(slot.component);
                auto w_it = word_comp.find(key);
                if (w_it == word_comp.end()) {
                    auto l_it = loaded_loc.find(slot.location);
                    if (l_it == loaded_loc.end()) {
                        const u32 ld = emit(spv::OpLoad, hv.pointee, {hv.orig_var});
                        l_it = loaded_loc.emplace(slot.location, ld).first;
                    }
                    const u32 comp_val =
                        (hv.width == 1)
                            ? l_it->second
                            : emit(spv::OpCompositeExtract, hv.elem_type,
                                   {l_it->second, u32(slot.component)});
                    const u32 bits =
                        hv.is_uint ? comp_val : emit(spv::OpBitcast, uint, {comp_val});
                    w_it = word_comp.emplace(key, bits).first;
                }
                const u32 word = w_it->second;
                if (slot.kind == HwSubKind::HalfLo || slot.kind == HwSubKind::HalfHi) {
                    auto h_it = unpacked_half.find(key);
                    if (h_it == unpacked_half.end()) {
                        const u32 pair = emit(
                            spv::OpExtInst, float_vecs[2],
                            {glsl_ext, static_cast<u32>(GLSLstd450UnpackHalf2x16), word});
                        h_it = unpacked_half.emplace(key, pair).first;
                    }
                    const u32 half_idx = (slot.kind == HwSubKind::HalfLo) ? 0u : 1u;
                    lane_vals.push_back(
                        emit(spv::OpCompositeExtract, float_type, {h_it->second, half_idx}));
                } else {
                    const u32 b =
                        static_cast<u32>(slot.kind) - static_cast<u32>(HwSubKind::Byte0);
                    const auto& wc = width_consts[1];
                    const u32 shifted =
                        (b == 0u) ? word
                                  : emit(spv::OpShiftRightLogical, uint, {word, wc.shifts[b]});
                    const u32 masked =
                        (b == 3u) ? shifted : emit(spv::OpBitwiseAnd, uint, {shifted, wc.mask});
                    lane_vals.push_back(emit(spv::OpConvertUToF, float_type, {masked}));
                }
            }
            for (size_t v = 0; v < hw_vec_vars.size(); ++v) {
                const size_t base = v * 4;
                const u32 x = lane_vals[base];
                const u32 y = (base + 1 < lane_vals.size()) ? lane_vals[base + 1] : zero_f32;
                const u32 z = (base + 2 < lane_vals.size()) ? lane_vals[base + 2] : zero_f32;
                const u32 w_lane = (base + 3 < lane_vals.size()) ? lane_vals[base + 3] : zero_f32;
                const u32 vec_id = emit(spv::OpCompositeConstruct, float_vecs[4],
                                        {x, y, z, w_lane});
                Append(out, spv::OpStore, {hw_vec_vars[v], vec_id});
            }
        }
    };

    Words patched(spirv.begin(), spirv.begin() + 5);
    bool glsl_imported = !need_new_glsl;
    bool annotated = false, declared = false, in_vertex_main = false;
    bool encoded = false;
    for (const auto& op : instructions) {
        const u32* w = spirv.data() + op.pos;
        if (!glsl_imported && op.op == spv::OpMemoryModel) {
            glsl_imported = true;
            static constexpr char kGlslName[] = "GLSL.std.450";
            const size_t words = (sizeof(kGlslName) + 3) / 4;
            patched.push_back(Header(spv::OpExtInstImport, 2 + words));
            patched.push_back(glsl_ext);
            const size_t at = patched.size();
            patched.resize(at + words, 0);
            std::memcpy(&patched[at], kGlslName, sizeof(kGlslName));
        }
        if (!annotated && StartsDeclarations(op.op)) {
            annotated = true;
            patched.insert(patched.end(), decorations.begin(), decorations.end());
        }
        if (op.op == spv::OpEntryPoint && w[1] == spv::ExecutionModelVertex) {
            patched.push_back(Header(spv::OpEntryPoint, op.len + added_outputs.size()));
            patched.insert(patched.end(), w + 1, w + op.len);
            patched.insert(patched.end(), added_outputs.begin(), added_outputs.end());
            continue;
        }
        if (op.op == spv::OpFunction) {
            in_vertex_main = w[2] == vertex_entry;
            if (!declared) {
                declared = true;
                patched.insert(patched.end(), type_decls.begin(), type_decls.end());
                patched.insert(patched.end(), declarations.begin(), declarations.end());
            }
        }
        if (op.op == spv::OpReturn && in_vertex_main) {
            emit_stores(patched);
            encoded = true;
        }
        if (op.op == spv::OpFunctionEnd) in_vertex_main = false;
        patched.insert(patched.end(), w, w + op.len);
    }
    if (!encoded) {
        result.error = "vertex entry return missing";
        return result;
    }
    patched[3] = bound;
    result.ok = true;
    result.spirv = std::move(patched);
    return result;
}

PerVertexRewrite RewritePackedVertexOutputs(std::span<const u32> spirv) {
    return RewritePackedVertexOutputs(spirv, PackedVaryingSpec{0xfULL, 4u});
}

} // namespace Metal
