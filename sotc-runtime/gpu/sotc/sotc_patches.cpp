// SPDX-License-Identifier: GPL-2.0-or-later
// sotc: CPU patches for Shadow of the Colossus, applied to the mapped eboot before it runs.
//  - SSE4a (EXTRQ/INSERTQ/MOVNTSS/MOVNTSD) on CPUs without it (Intel): the 4-byte forms are
//    relocated with the instructions after them, the longer forms jump to a trampoline.
//  - Selective red-zone protection for three functions that keep live data below rsp while
//    touching memory the GPU page tracker may fault on (Windows exception dispatch writes
//    below rsp).
//  - rdtsc redirected to a host clock when the cores disagree on the TSC (src/compat_win.c).
// The first two come from the shadPS4 SotC fork (cpu_patches.cpp, module.cpp).
#include <algorithm>
#ifdef __APPLE__
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include "common/signal_context.h"
#endif
#include <vector>
#include "common/logging/log.h"
#include "core/signals.h"
#include "cpu_patches.h"
#include "dwarf.h"
#include "sotc_patches.h"

#ifdef __APPLE__
namespace {
struct Sse4aTrapSite {
    std::atomic<uint64_t> pc{};
    std::atomic<uint64_t> count{};
};

static_assert(std::atomic<uint64_t>::is_always_lock_free);
std::array<Sse4aTrapSite, 512> sse4a_traps;
std::atomic<uint64_t> sse4a_untracked{};
uintptr_t sse4a_trace_base{}; // Set by the loader before any guest code runs.

void RecordSse4aTrap(uint64_t pc) {
    // This runs inside SIGILL. Use a fixed table and lock-free operations only.
    const size_t first = ((pc ^ (pc >> 9)) * 0x9e3779b97f4a7c15ull) >> 55;
    for (size_t step = 0; step < 16; ++step) {
        auto& slot = sse4a_traps[(first + step) % sse4a_traps.size()];
        uint64_t found = slot.pc.load(std::memory_order_relaxed);
        if (found == 0 && slot.pc.compare_exchange_strong(found, pc, std::memory_order_relaxed)) {
            found = pc;
        }
        if (found == pc) {
            slot.count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    sse4a_untracked.fetch_add(1, std::memory_order_relaxed);
}
} // namespace

extern "C" void sotc_report_sse4a_traps(void) {
    if (!sse4a_trace_base) return;
    static unsigned flips{};
    if (++flips % 60 != 0) return;
    struct Count { uint64_t pc; uint64_t hits; };
    std::array<Count, 8> top{};
    static std::array<uint64_t, sse4a_traps.size()> prior{};
    uint64_t total{};
    for (size_t i = 0; i < sse4a_traps.size(); ++i) {
        const auto& slot = sse4a_traps[i];
        const uint64_t current = slot.count.load(std::memory_order_relaxed);
        const uint64_t hits = current - prior[i];
        prior[i] = current;
        total += hits;
        if (hits <= top.back().hits) continue;
        top.back() = {slot.pc.load(std::memory_order_relaxed), hits};
        for (size_t n = top.size() - 1; n && top[n].hits > top[n - 1].hits; --n) {
            std::swap(top[n], top[n - 1]);
        }
    }
    const auto untracked = sse4a_untracked.exchange(0, std::memory_order_relaxed);
    std::printf("SotC SSE4a traps: flips=%u traps=%llu untracked=%llu sites", flips,
                static_cast<unsigned long long>(total + untracked),
                static_cast<unsigned long long>(untracked));
    for (const auto& site : top) {
        if (!site.hits) break;
        std::printf(" +%#llx=%llu", static_cast<unsigned long long>(site.pc - sse4a_trace_base),
                    static_cast<unsigned long long>(site.hits));
    }
    std::putchar('\n');
}
#endif

extern "C" int sotc_patch_eboot(const SotcPatchRequest* request, SotcPatchResult* result) {
    *result = {};
    result->needs_sse4a = Core::NeedsSse4aEmulation() ? 1 : 0;
    result->needs_bmi = Core::NeedsBmiEmulation() ? 1 : 0;
    Core::RegisterPatchModule(request->image, request->module_size, request->trampoline,
                              request->trampoline_size);
    const auto base = reinterpret_cast<uintptr_t>(request->image);
#ifdef __APPLE__
    const char* trace_sse4a = std::getenv("SOTC_TRACE_SSE4A");
    if (trace_sse4a && trace_sse4a[0] == '1') sse4a_trace_base = base;
#endif

    std::vector<uintptr_t> function_starts;
    // sotc: each table is decoded on its own and appended. DecodeEHHdrTable starts by clearing
    // its output, so decoding the modules' tables into the same vector (0.76) kept only the last
    // module's functions: the eboot's 55790 were lost, its red-zone functions were never found and
    // SSE4a was emulated without the red-zone protection (Intel CPUs: the hero falling through the
    // floor, a crash at the title screen with frame generation off).
    const auto add_table = [&](uint64_t offset, uint64_t size) {
        const uintptr_t hdr_start = base + offset;
        const uintptr_t hdr_end = hdr_start + size;
        Dwarf::EHHeaderInfo info;
        std::vector<uintptr_t> starts;
        if (!Dwarf::DecodeEHHdr(hdr_start, hdr_end, info) ||
            !Dwarf::DecodeEHHdrTable(info, hdr_end, starts)) {
            return false;
        }
        function_starts.insert(function_starts.end(), starts.begin(), starts.end());
        return true;
    };
    if (request->eh_frame_hdr_size && !add_table(request->eh_frame_hdr, request->eh_frame_hdr_size)) {
        return -1;
    }
    // sotc: the linked modules' code (libc, Fios2, the user's audio modules) is only patched for
    // BMI1/LZCNT/MOVBE; a table that does not decode leaves that module to the linear sweep.
    for (uint32_t i = 0; i < request->module_table_count; ++i) {
        if (!add_table(request->module_tables[i].offset, request->module_tables[i].size)) {
            LOG_WARNING(Core, "Module function table at {:#x} does not decode",
                        request->module_tables[i].offset);
        }
    }
    std::sort(function_starts.begin(), function_starts.end());
    function_starts.erase(std::unique(function_starts.begin(), function_starts.end()),
                          function_starts.end());
    result->function_starts = function_starts.size();

    std::vector<uintptr_t> selected;
    for (uint32_t i = 0; i < request->red_zone_count; ++i) {
        selected.push_back(base + request->red_zone_functions[i]);
    }
    for (uint32_t i = 0; i < request->segment_count; ++i) {
        const uint64_t address = base + request->segments[i].offset;
        const uint64_t size = request->segments[i].size;
        // sotc: module code only for BMI emulation; unchanged elsewhere (SSE4a: eboot only).
        if (request->segments[i].offset >= request->eboot_size && !result->needs_bmi) {
            continue;
        }
        if (result->needs_sse4a || result->needs_bmi) {
            result->short_sse4a += Core::PatchShortSse4aInstructions(address, size, function_starts);
        }
        if (!selected.empty()) {
            const auto red = Core::PatchRedZoneMemoryInstructions(address, size, function_starts, selected);
            result->red_zone_functions += red.function_count;
            result->red_zone_instructions += red.patched_memory_instruction_count;
        }
        if (request->tsc_clock) {
            u64 unpatched = 0;
            result->rdtsc += Core::PatchRdtscInstructions(address, size, function_starts,
                                                          request->tsc_clock, &unpatched);
            result->rdtsc_unpatched += unpatched;
        }
        // Long forms last: the linear sweep sees the jumps written above as plain instructions.
        // sotc: not over module code (only patched for BMI, at decoded boundaries above).
        if (request->segments[i].offset < request->eboot_size) {
            Core::PrePatchInstructions(address, size);
        }
    }
    return 0;
}

// Fallback for a site the patchers could not rewrite: the shadPS4 interpreter executes it
// from the exception (the red zone is not safe there, but the game keeps running).
extern "C" int sotc_handle_illegal(void* context) {
#ifdef __APPLE__
    const auto pc = sse4a_trace_base ? reinterpret_cast<uint64_t>(Common::GetRip(context)) : 0;
#endif
    const bool handled = Core::Signals::Instance()->DispatchIllegalInstruction(context);
#ifdef __APPLE__
    if (handled && pc) RecordSse4aTrap(pc);
#endif
    return handled ? 1 : 0;
}
