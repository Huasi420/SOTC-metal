// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <deque>
#include <mutex>
#include <type_traits>
#include <vector>

#include "bbport_toggles.h"
#include "common/debug.h"
#include "common/types.h"
#include "core/emulator_settings.h"
#include "video_core/buffer_cache/region_manager.h"

namespace VideoCore {

class MemoryTracker {
public:
    static constexpr size_t MAX_CPU_PAGE_BITS = 40;
    static constexpr size_t NUM_HIGH_PAGES = 1ULL << (MAX_CPU_PAGE_BITS - TRACKER_HIGHER_PAGE_BITS);
    static constexpr size_t MANAGER_POOL_SIZE = 32;

public:
    explicit MemoryTracker(PageManager& tracker_) : tracker{&tracker_} {}
    ~MemoryTracker() = default;

    /// Returns the single RegionManager covering [cpu_addr, cpu_addr + size) if already
    /// materialized within one 4 MiB region, else null.
    [[nodiscard]] RegionManager* SingleRegion(VAddr cpu_addr, u64 size) const noexcept {
        if (size == 0) {
            return nullptr;
        }
        const std::size_t p0 = cpu_addr >> TRACKER_HIGHER_PAGE_BITS;
        const std::size_t p1 = (cpu_addr + size - 1) >> TRACKER_HIGHER_PAGE_BITS;
        return p0 == p1 ? top_tier[p0] : nullptr;
    }

    /// Returns an epoch token that changes whenever any CPU dirty epoch in [cpu_addr, cpu_addr +
    /// size) advances or an uncovered 4 MiB region is newly materialized.
    [[nodiscard]] u64 RangeCpuDirtyEpoch(VAddr cpu_addr, u64 size) const noexcept {
        return RangeEpoch<true>(cpu_addr, size);
    }

    /// Returns an epoch token that changes whenever any GPU unmark epoch in [cpu_addr, cpu_addr +
    /// size) advances or an uncovered 4 MiB region is newly materialized.
    [[nodiscard]] u64 RangeGpuUnmarkEpoch(VAddr cpu_addr, u64 size) const noexcept {
        return RangeEpoch<false>(cpu_addr, size);
    }

private:
    template <bool CpuEpoch>
    [[nodiscard]] u64 RangeEpoch(VAddr cpu_addr, u64 size) const noexcept {
        if (size == 0) {
            return 0;
        }
        const VAddr end_addr = cpu_addr + size - 1;
        if (end_addr < cpu_addr) {
            return (CpuEpoch ? RegionManager::global_cpu_dirty_epoch
                             : RegionManager::global_gpu_unmark_epoch)
                .load(std::memory_order_acquire);
        }
        const std::size_t p0 = cpu_addr >> TRACKER_HIGHER_PAGE_BITS;
        const std::size_t p1 = end_addr >> TRACKER_HIGHER_PAGE_BITS;
        if (p1 >= top_tier.size() || (p1 - p0) > 64) {
            return (CpuEpoch ? RegionManager::global_cpu_dirty_epoch
                             : RegionManager::global_gpu_unmark_epoch)
                .load(std::memory_order_acquire);
        }
        if (p0 == p1) {
            const RegionManager* mgr = top_tier[p0];
            return mgr ? mgr->SubEpoch<CpuEpoch>(cpu_addr, size) : 0ULL;
        }
        u64 h = 0x9e3779b97f4a7c15ULL;
        for (std::size_t p = p0; p <= p1; ++p) {
            const RegionManager* mgr = top_tier[p];
            u64 ep = 0ULL;
            if (mgr) {
                const VAddr r_start = std::max(cpu_addr, VAddr(p) << TRACKER_HIGHER_PAGE_BITS);
                const u64 max_in_reg =
                    TRACKER_HIGHER_PAGE_SIZE - (r_start & TRACKER_HIGHER_PAGE_MASK);
                const u64 r_size = std::min<u64>((end_addr - r_start) + 1, max_in_reg);
                ep = mgr->SubEpoch<CpuEpoch>(r_start, r_size);
            }
            h ^= ep + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }

public:

    /// Returns true if a region has been modified from the CPU
    bool IsRegionCpuModified(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<true>(
            query_cpu_addr, query_size, [](RegionManager* manager, u64 offset, size_t size) {
                return manager->template IsRegionModified<Type::CPU>(offset, size);
            });
    }

    /// Safe to query from Stage A when the region already exists: locks each manager and never
    /// creates new regions.
    bool IsRegionCpuModifiedSafe(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<false>(
            query_cpu_addr, query_size, [](RegionManager* manager, u64 offset, size_t size) {
                std::scoped_lock lk{manager->lock};
                return manager->template IsRegionModified<Type::CPU>(offset, size);
            });
    }

    /// Returns true if a region has been modified from the GPU
    bool IsRegionGpuModified(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<false>(
            query_cpu_addr, query_size, [](RegionManager* manager, u64 offset, size_t size) {
                return manager->template IsRegionModified<Type::GPU>(offset, size);
            });
    }

    /// Mark region as CPU modified, notifying the device_tracker about this change
    void MarkRegionAsCpuModified(VAddr dirty_cpu_addr, u64 query_size) {
        IteratePages<false>(dirty_cpu_addr, query_size,
                            [](RegionManager* manager, u64 offset, size_t size) {
                                std::scoped_lock lk{manager->lock};
                                manager->template ChangeRegionState<Type::CPU, true>(
                                    manager->GetCpuAddr() + offset, size);
                            });
    }

    /// bbport: see RegionManager::ExtendWriteFault.
    void ExtendWriteFault(VAddr window_addr, u64 size) {
        IteratePages<false>(window_addr, size,
                            [](RegionManager* manager, u64 offset, size_t size) {
                                std::scoped_lock lk{manager->lock};
                                manager->ExtendWriteFault(manager->GetCpuAddr() + offset, size);
                            });
    }

    /// Unmark region as modified from the host GPU
    void UnmarkRegionAsGpuModified(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<false>(dirty_cpu_addr, query_size,
                            [](RegionManager* manager, u64 offset, size_t size) {
                                std::scoped_lock lk{manager->lock};
                                manager->template ChangeRegionState<Type::GPU, false>(
                                    manager->GetCpuAddr() + offset, size);
                            });
    }

    /// Removes all protection from a page and ensures GPU data has been flushed if requested
    void InvalidateRegion(VAddr cpu_addr, u64 size, auto&& on_flush) noexcept {
        IteratePages<false>(
            cpu_addr, size, [&on_flush](RegionManager* manager, u64 offset, size_t size) {
                const bool should_flush = [&] {
                    // Perform both the GPU modification check and CPU state change with the lock
                    // in case we are racing with GPU thread trying to mark the page as GPU
                    // modified. If we need to flush the flush function is going to perform CPU
                    // state change.
                    std::scoped_lock lk{manager->lock};
                    if (EmulatorSettings.GetReadbacksMode() != GpuReadbacksMode::Disabled &&
                        manager->template IsRegionModified<Type::GPU>(offset, size)) {
                        return true;
                    }
                    manager->template ChangeRegionState<Type::CPU, true>(
                        manager->GetCpuAddr() + offset, size);
                    return false;
                }();
                if (should_flush) {
                    on_flush();
                }
            });
    }

    /// Call 'func' for each CPU modified range and unmark those pages as CPU modified
    void ForEachUploadRange(VAddr query_cpu_range, u64 query_size, bool is_written, auto&& func,
                            auto&& on_upload) {
        struct PendingGpuMark {
            RegionManager* manager;
            u64 offset;
            size_t size;
        };
        boost::container::small_vector<PendingGpuMark, 4> pending_gpu_marks;
        struct UploadProtectBatch {
            UploadProtectBatch() { Core::AddressSpace::BeginProtectBatch(); }
            ~UploadProtectBatch() {
                if (active) {
                    Core::AddressSpace::EndProtectBatch(false);
                }
            }
            void Finish(bool wait_sync) {
                if (active) {
                    active = false;
                    Core::AddressSpace::EndProtectBatch(wait_sync);
                }
            }

            bool active = true;
        } upload_batch;
        bool did_cpu_upload = false;
        IteratePages<true>(
            query_cpu_range, query_size,
            [&func, is_written, &pending_gpu_marks, &did_cpu_upload](RegionManager* manager,
                                                                     u64 offset, size_t size) {
                const bool cpu_dirty =
                    !(!BbToggle::Disabled(BbToggle::LockFreeUploadCheck) &&
                      (!manager->has_cpu_dirty.load(std::memory_order_acquire) ||
                       !manager->template IsRegionModified<Type::CPU>(offset, size)));
                if (!cpu_dirty) {
                    if (is_written && !manager->template IsRegionAllModified<Type::GPU>(offset, size)) {
                        manager->lock.lock();
                        manager->template ChangeRegionState<Type::GPU, true>(
                            manager->GetCpuAddr() + offset, size);
                        manager->lock.unlock();
                    }
                    return;
                }
                did_cpu_upload = true;
                manager->lock.lock();
                manager->template ForEachModifiedRange<Type::CPU, true>(
                    manager->GetCpuAddr() + offset, size, func);
                if (!is_written) {
                    manager->lock.unlock();
                } else {
                    pending_gpu_marks.push_back({manager, offset, size});
                }
            });
        // SotC: the wait stays on this thread. Deferring it to the recorder or copy threads
        // deadlocked at boot (a guest fence waits for the recorder while the game's protect
        // relay waits for the region lock a mapping thread holds; goal-60fps-stageb-1208).
        upload_batch.Finish(did_cpu_upload);
        on_upload();
        for (const auto& m : pending_gpu_marks) {
            m.manager->template ChangeRegionState<Type::GPU, true>(
                m.manager->GetCpuAddr() + m.offset, m.size);
            m.manager->lock.unlock();
        }
    }

    /// Call 'func' for each GPU modified range and unmark those pages as GPU modified
    template <bool clear>
    void ForEachDownloadRange(VAddr query_cpu_range, u64 query_size, auto&& func) {
        IteratePages<false>(query_cpu_range, query_size,
                            [&func](RegionManager* manager, u64 offset, size_t size) {
                                std::scoped_lock lk{manager->lock};
                                manager->template ForEachModifiedRange<Type::GPU, clear>(
                                    manager->GetCpuAddr() + offset, size, func);
                            });
    }

private:
    /**
     * @brief IteratePages Iterates L2 word manager page table.
     * @param cpu_address Start byte cpu address
     * @param size Size in bytes of the region of iterate.
     * @param func Callback for each word manager.
     * @return
     */
    template <bool create_region_on_fail, typename Func>
    bool IteratePages(VAddr cpu_address, size_t size, Func&& func) {
        RENDERER_TRACE;
        using FuncReturn = typename std::invoke_result<Func, RegionManager*, u64, size_t>::type;
        static constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
        std::size_t remaining_size{size};
        std::size_t page_index{cpu_address >> TRACKER_HIGHER_PAGE_BITS};
        u64 page_offset{cpu_address & TRACKER_HIGHER_PAGE_MASK};
        while (remaining_size > 0) {
            const std::size_t copy_amount{
                std::min<std::size_t>(TRACKER_HIGHER_PAGE_SIZE - page_offset, remaining_size)};
            auto* manager{top_tier[page_index]};
            if (manager) {
                if constexpr (BOOL_BREAK) {
                    if (func(manager, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(manager, page_offset, copy_amount);
                }
            } else if constexpr (create_region_on_fail) {
                CreateRegion(page_index);
                manager = top_tier[page_index];
                if constexpr (BOOL_BREAK) {
                    if (func(manager, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(manager, page_offset, copy_amount);
                }
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
        return false;
    }

    void CreateRegion(std::size_t page_index) {
        const VAddr base_cpu_addr = page_index << TRACKER_HIGHER_PAGE_BITS;
        if (free_managers.empty()) {
            manager_pool.emplace_back();
            auto& last_pool = manager_pool.back();
            for (size_t i = 0; i < MANAGER_POOL_SIZE; i++) {
                std::construct_at(&last_pool[i], tracker, 0);
                free_managers.push_back(&last_pool[i]);
            }
        }
        // Each manager tracks a 4_MB virtual address space.
        auto* new_manager = free_managers.back();
        new_manager->SetCpuAddress(base_cpu_addr);
        free_managers.pop_back();
        top_tier[page_index] = new_manager;
    }

    PageManager* tracker;
    std::deque<std::array<RegionManager, MANAGER_POOL_SIZE>> manager_pool;
    std::vector<RegionManager*> free_managers;
    std::array<RegionManager*, NUM_HIGH_PAGES> top_tier{};
};

} // namespace VideoCore
