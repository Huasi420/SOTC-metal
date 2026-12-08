// Build host/host_runtime.c as a C object and link this file with that object.
// Both compile steps need the Metal renderer root on the include path.
#include <mach/mach_vm.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cstdlib>
#include <thread>
extern "C" {
#include "host/host.h"
BbGpuShared* g_shared = nullptr;
void say(const char*, ...) {}
int bbgpu_flush_caches(unsigned) { return 0; }
void bbgpu_split_post_restart() {}
int runtime_memory_write_backing(uintptr_t, const void*, uint64_t);
}
int main(int argc, char** argv) {
    const auto count = argc == 2 ? std::strtoul(argv[1], nullptr, 10) : 200;
    if (count < 1 || count > 300) return 1;
    constexpr uint64_t page = BBGPU_GUEST_PAGE;
    const auto task = mach_task_self();
    memory_object_size_t size = page * 2;
    mach_port_t entry = MACH_PORT_NULL;
    assert(mach_make_memory_entry_64(task, &size, 0,
                                     MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE,
                                     &entry, MACH_PORT_NULL) == KERN_SUCCESS);
    mach_vm_address_t base = BBGPU_GUEST_MIN + (2ULL << 30);
    assert(mach_vm_allocate(task, &base, page * 2, VM_FLAGS_FIXED) == KERN_SUCCESS);
    host_runtime_init(entry, size);
    host_view_apply(BBGPU_EV_MAP, VM_PROT_READ | VM_PROT_WRITE, base, page, 0);
    std::array<unsigned char, 72> source{};
    source.fill(0x8e);
    const std::array<HostGuestWrite, 2> invalid{{{base, source.data(), 4},
                                                {base+page, source.data(), 4}}};
    assert(!host_view_write_batch(invalid.data(), invalid.size()));
    assert(*reinterpret_cast<const unsigned char*>(base) == 0);
    host_view_apply(BBGPU_EV_MAP, VM_PROT_READ | VM_PROT_WRITE, base+page, page, page);
    const std::array<HostGuestWrite, 2> overlap{{{base, source.data(), 4},
                                                {base+1, source.data(), 4}}};
    assert(!host_view_write_batch(overlap.data(), overlap.size()));
    assert(*reinterpret_cast<const unsigned char*>(base) == 0);
    const HostGuestWrite across{base+page-16, source.data(), 32};
    assert(host_view_write_batch(&across, 1));
    assert(std::memcmp(reinterpret_cast<void*>(across.address), source.data(), across.size) == 0);
    const uint64_t original_generation = host_view_generation();
    const HostGuestWrite first{base, source.data(), 4};
    assert(host_view_write_batch_at_generation(&first, 1, original_generation));
    host_view_apply(BBGPU_EV_MAP, VM_PROT_READ | VM_PROT_WRITE, base, page, page);
    auto* replacement = reinterpret_cast<unsigned char*>(base);
    *replacement = 0x61;
    assert(!host_view_write_batch_at_generation(&first, 1, original_generation));
    assert(*replacement == 0x61);
    assert(host_view_write_batch_at_generation(&first, 1, host_view_generation()));
    assert(*replacement == source.front());
    host_view_apply(BBGPU_EV_MAP, VM_PROT_READ | VM_PROT_WRITE, base, page, 0);
    auto* split = reinterpret_cast<unsigned char*>(base + page);
    std::memset(split - 16, 0x71, 16);
    std::memset(split, 0x52, 16);
    std::thread remap([&] {
        for (int i = 0; i < 200; ++i) {
            host_view_apply(BBGPU_EV_UNMAP, 0, base + page, page, 0);
            host_view_apply(BBGPU_EV_MAP, VM_PROT_READ | VM_PROT_WRITE, base + page, page, page);
        }
    });
    std::array<unsigned char, 32> snapshot{};
    for (int i = 0; i < 1000; ++i) {
        host_view_copy_sparse(base + page - 16, snapshot.data(), snapshot.size());
        assert(std::all_of(snapshot.begin(), snapshot.begin() + 16,
                           [](unsigned char value) { return value == 0x71; }));
        assert(snapshot[16] == 0 || snapshot[16] == 0x52);
        assert(std::all_of(snapshot.begin() + 16, snapshot.end(),
                           [&](unsigned char value) { return value == snapshot[16]; }));
    }
    remap.join();
    std::puts("PASS: sparse copies during concurrent unmap/remap");
    std::memset(reinterpret_cast<void*>(base), 0, page * 2);
    std::vector<HostGuestWrite> spans(count);
    const std::array<uint64_t, 3> sizes{4, 20, 72};
    for (size_t i = 0; i < spans.size(); ++i) {
        spans[i] = {base + i * 96, source.data(), sizes[i % sizes.size()]};
    }
    auto batch = [&] { assert(host_view_write_batch(spans.data(), spans.size())); };
    auto individual = [&] {
        for (auto w : spans) assert(runtime_memory_write_backing(w.address, w.source, w.size));
    };
    auto verify = [&] {
        for (auto w : spans) {
            auto p = reinterpret_cast<const unsigned char*>(w.address);
            assert(std::memcmp(p, w.source, w.size) == 0);
            assert(p[w.size] == 0);
        }
    };
    individual();
    verify();
    std::memset(reinterpret_cast<void*>(base), 0, page * 2);
    batch();
    verify();
    using Clock = std::chrono::steady_clock;
    auto run = [&](auto callback) {
        const auto start = Clock::now();
        for (unsigned i = 0; i < 10000; ++i) callback();
        return std::chrono::duration<double, std::micro>(Clock::now()-start).count()/10000;
    };
    std::array<double, 5> old_us{}, batch_us{};
    for (size_t i = 0; i < old_us.size(); ++i) {
        if (i % 2 == 0) { old_us[i] = run(individual); batch_us[i] = run(batch); }
        else { batch_us[i] = run(batch); old_us[i] = run(individual); }
    }
    std::sort(old_us.begin(), old_us.end());
    std::sort(batch_us.begin(), batch_us.end());
    std::printf("PASS: %lu spans per batch, old %.2f us, batched %.2f us (medians)\n",
                count, old_us[2], batch_us[2]);
}
