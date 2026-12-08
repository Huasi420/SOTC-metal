// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <boost/container/small_vector.hpp>

#include "common/logging/log.h"
#include "core/emulator_settings.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/opcodes.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/ir/reg.h"

namespace Shader::Optimization {
namespace {

// Upper bound for dynamic SMRD constant tables promoted to BufferType::Guest on platforms
// without direct memory access (Metal). Clamped at bind time by memory->ClampRangeSize.
constexpr u32 kDynamicReadConstSizeBytes = 0x40000;

bool IsFlatSharpSource(const IR::Value& value) {
    if (value.IsImmediate()) {
        return true;
    }
    const IR::Inst* inst = value.Inst();
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetUserData:
        return true;
    case IR::Opcode::ReadConst:
        return inst->Flags<u32>() != 0;
    case IR::Opcode::ReadConstBuffer:
        return inst->Flags<IR::BufferInstInfo>().flatbuf_off_dw != 0;
    default:
        return false;
    }
}

bool IsCarryTerm(const IR::Value& value) {
    if (value.IsImmediate()) {
        return value.U32() <= 1u;
    }
    const IR::Inst* inst = value.Inst();
    if (inst->GetOpcode() == IR::Opcode::SelectU32) {
        return inst->Arg(1).IsImmediate() && inst->Arg(1).U32() <= 1u &&
               inst->Arg(2).IsImmediate() && inst->Arg(2).U32() <= 1u;
    }
    return false;
}

bool ResolveLoChain(const IR::Value& value, int depth, IR::Value& out_root,
                    boost::container::small_vector<IR::Value, 4>& out_deltas) {
    if (IsFlatSharpSource(value)) {
        out_root = value;
        return true;
    }
    if (value.IsImmediate() || depth >= 8) {
        return false;
    }
    const IR::Inst* inst = value.Inst();
    if (inst->GetOpcode() == IR::Opcode::ReadFirstLane) {
        return ResolveLoChain(inst->Arg(0), depth + 1, out_root, out_deltas);
    }
    if (inst->GetOpcode() == IR::Opcode::IAdd32) {
        for (size_t side = 0; side < 2; ++side) {
            const size_t prev_len = out_deltas.size();
            if (ResolveLoChain(inst->Arg(side), depth + 1, out_root, out_deltas)) {
                out_deltas.push_back(inst->Arg(1 - side));
                return true;
            }
            out_deltas.resize(prev_len);
        }
    }
    return false;
}

bool ResolveHiRoot(const IR::Value& value, int depth, IR::Value& out_root) {
    if (IsFlatSharpSource(value)) {
        out_root = value;
        return true;
    }
    if (value.IsImmediate() || depth >= 8) {
        return false;
    }
    const IR::Inst* inst = value.Inst();
    if (inst->GetOpcode() == IR::Opcode::ReadFirstLane) {
        return ResolveHiRoot(inst->Arg(0), depth + 1, out_root);
    }
    if (inst->GetOpcode() == IR::Opcode::IAdd32) {
        for (size_t side = 0; side < 2; ++side) {
            if (IsCarryTerm(inst->Arg(1 - side)) &&
                ResolveHiRoot(inst->Arg(side), depth + 1, out_root)) {
                return true;
            }
        }
    }
    return false;
}

bool ExtractBasePair(IR::IREmitter& ir, const IR::Value& base_val, IR::U32& io_offset_dw,
                     IR::Value& out_lo, IR::Value& out_hi) {
    if (base_val.IsImmediate()) {
        return false;
    }
    const IR::Inst* inst = base_val.Inst();
    if (inst->GetOpcode() == IR::Opcode::CompositeConstructU32x2) {
        boost::container::small_vector<IR::Value, 4> deltas;
        if (ResolveLoChain(inst->Arg(0), 0, out_lo, deltas) &&
            ResolveHiRoot(inst->Arg(1), 0, out_hi)) {
            if (!deltas.empty()) {
                IR::U32 byte_delta = IR::U32{deltas[0]};
                for (size_t i = 1; i < deltas.size(); ++i) {
                    byte_delta = ir.IAdd(byte_delta, IR::U32{deltas[i]});
                }
                const IR::U32 dw_delta = ir.ShiftRightLogical(byte_delta, ir.Imm32(2u));
                io_offset_dw = ir.IAdd(io_offset_dw, dw_delta);
            }
            return true;
        }
        return false;
    }
    if (inst->GetOpcode() == IR::Opcode::UnpackUint2x32) {
        const IR::Value src = inst->Arg(0);
        if (!src.IsImmediate() && src.Inst()->GetOpcode() == IR::Opcode::PackUint2x32) {
            return ExtractBasePair(ir, src.Inst()->Arg(0), io_offset_dw, out_lo, out_hi);
        }
    }
    return false;
}

bool TryResolveDynamicReadConst(IR::IREmitter& ir, const IR::Value& base_val,
                                IR::U32& io_offset_dw, IR::Value& out_lo, IR::Value& out_hi) {
    if (ExtractBasePair(ir, base_val, io_offset_dw, out_lo, out_hi)) {
        return true;
    }
    // Unwrap dynamic 64-bit byte-offset additions onto a flattened constant base pointer:
    // base = UnpackUint2x32(IAdd64(PackUint2x32(root), delta_bytes))
    if (base_val.IsImmediate()) {
        return false;
    }
    const IR::Inst* unpack = base_val.Inst();
    if (unpack->GetOpcode() != IR::Opcode::UnpackUint2x32 || unpack->Arg(0).IsImmediate()) {
        return false;
    }
    const IR::Inst* add64 = unpack->Arg(0).Inst();
    if (add64->GetOpcode() != IR::Opcode::IAdd64) {
        return false;
    }
    for (size_t side = 0; side < 2; ++side) {
        const IR::Value ptr64 = add64->Arg(side);
        const IR::Value delta64 = add64->Arg(1 - side);
        if (ptr64.IsImmediate() || ptr64.Inst()->GetOpcode() != IR::Opcode::PackUint2x32) {
            continue;
        }
        if (ExtractBasePair(ir, ptr64.Inst()->Arg(0), io_offset_dw, out_lo, out_hi)) {
            const IR::U32 delta_dw =
                IR::U32{ir.UConvert(32, ir.ShiftRightLogical(IR::U64{delta64}, ir.Imm32(2u)))};
            io_offset_dw = ir.IAdd(io_offset_dw, delta_dw);
            return true;
        }
    }
    return false;
}

} // namespace

void PromoteDynamicReadConstPass(IR::Program& program, ResourceDiscoveryList& resources) {
    if (EmulatorSettings.IsDirectMemoryAccessEnabled()) {
        return;
    }

    for (IR::Block* block : program.blocks) {
        for (auto it = block->begin(); it != block->end();) {
            IR::Inst& inst = *it++;
            if (inst.GetOpcode() != IR::Opcode::ReadConst || inst.Flags<u32>() != 0) {
                continue;
            }

            IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
            IR::Value lo{};
            IR::Value hi{};
            IR::U32 offset_dw = IR::U32{inst.Arg(1)};
            if (!TryResolveDynamicReadConst(ir, inst.Arg(0), offset_dw, lo, hi)) {
                const IR::Value arg0 = inst.Arg(0);
                u32 lo_op = 0xFFFFu;
                u32 hi_op = 0xFFFFu;
                if (!arg0.IsImmediate() &&
                    arg0.Inst()->GetOpcode() == IR::Opcode::CompositeConstructU32x2) {
                    const auto a0 = arg0.Inst()->Arg(0);
                    const auto a1 = arg0.Inst()->Arg(1);
                    lo_op = a0.IsImmediate() ? 0xFFFFu : static_cast<u32>(a0.Inst()->GetOpcode());
                    hi_op = a1.IsImmediate() ? 0xFFFFu : static_cast<u32>(a1.Inst()->GetOpcode());
                }
                LOG_ERROR(Render_Recompiler,
                          "Shader {:#x}: dynamic ReadConst base cannot be promoted (op={}, "
                          "lo_op={}, hi_op={})",
                          program.info.pgm_hash,
                          arg0.IsImmediate() ? 0xFFFFu : static_cast<u32>(arg0.Inst()->GetOpcode()),
                          lo_op, hi_op);
                continue;
            }

            const IR::Value vsharp =
                ir.CompositeConstruct(lo, hi, ir.Imm32(kDynamicReadConstSizeBytes), ir.Imm32(0u));
            const IR::U32 replacement = ir.ReadConstBuffer(vsharp, offset_dw, {});
            inst.ReplaceUsesWithAndRemove(replacement);

            ResourceDiscovery disc{};
            disc.user = replacement.Inst();
            disc.sharps[0].num_dwords = 4;
            disc.sharps[0].dwords[0] = lo;
            disc.sharps[0].dwords[1] = hi;
            disc.sharps[0].dwords[2] = ir.Imm32(kDynamicReadConstSizeBytes);
            disc.sharps[0].dwords[3] = ir.Imm32(0u);
            disc.sharps[0].post_op = SharpFetchPostOp::None;
            // Clear upper word bits [31:8] so stride/swizzle fields never taint the 40-bit VA.
            disc.sharps[0].post_op_data.dw1_mask = 0xFFu;
            resources.push_back(std::move(disc));
        }
    }
}

} // namespace Shader::Optimization
