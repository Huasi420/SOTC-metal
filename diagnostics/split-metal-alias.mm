// Compile metal-renderer/host/host_runtime.c as C with -I metal-renderer, then link
// its object with this file using clang++ -std=c++20 -fobjc-arc -I metal-renderer
// -framework Foundation -framework Metal.
// Exercises Mach-backed Metal sharing across two processes without running the game.
#include <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/wait.h>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <unistd.h>
extern "C" {
#include "host/host.h"
BbGpuShared* g_shared = nullptr;
void say(const char* format, ...) {
    va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format, args);
    va_end(args);
}
int bbgpu_flush_caches(unsigned) { return 0; }
void bbgpu_split_post_restart() {}
}

static bool Transfer(int fd, bool writing) {
    char token = 'r';
    return (writing ? write(fd, &token, 1) : read(fd, &token, 1)) == 1;
}

int main() {
    const auto page = static_cast<mach_vm_size_t>(getpagesize());
    memory_object_size_t size = page * 3;
    const auto task = mach_task_self();
    mach_port_t entry = MACH_PORT_NULL;
    if (mach_make_memory_entry_64(task, &size, 0,
                                  MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE,
                                  &entry, MACH_PORT_NULL) != KERN_SUCCESS) return 1;
    mach_vm_address_t guest_address = 0;
    auto map = [&](mach_vm_address_t& address, int inherit) {
        return mach_vm_map(task, &address, page, 0, VM_FLAGS_ANYWHERE, entry, 0, FALSE,
                           VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, inherit);
    };
    if (map(guest_address, VM_INHERIT_SHARE)) return 2;
    mach_vm_address_t mirror = BBGPU_GUEST_MIN + (1ULL << 30);
    if (mach_vm_allocate(task, &mirror, page * 3, VM_FLAGS_FIXED) != KERN_SUCCESS) return 18;
    auto* guest = reinterpret_cast<unsigned char*>(guest_address);
    int ready[2], done[2];
    if (pipe(ready) || pipe(done)) return 3;
    const pid_t pid = fork();
    if (pid < 0) return 4;
    if (pid == 0) {
        close(ready[0]);
        close(done[1]);
        std::memset(guest, 0x5a, page);
        if (!Transfer(ready[1], true) || !Transfer(done[0], false)) _exit(10);
        for (size_t i = 0; i < page; ++i) if (guest[i] != 0xa7) _exit(11);
        auto remapped = guest_address;
        if (mach_vm_allocate(mach_task_self(), &remapped, page,
                             VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE) != KERN_SUCCESS) _exit(12);
        std::memset(guest, 0x33, page);
        if (!Transfer(ready[1], true) || !Transfer(done[0], false)) _exit(13);
        for (size_t i = 0; i < page; ++i) if (guest[i] != 0x33) _exit(14);
        _exit(0);
    }
    close(ready[1]);
    close(done[0]);
    // The Metal process drops the guest-address view. Its GPU binds the other address.
    mach_vm_deallocate(task, guest_address, page);
    host_runtime_init(entry, size);
    host_view_apply(BBGPU_EV_MAP, VM_PROT_READ | VM_PROT_WRITE, mirror, page, 0);
    host_view_apply(BBGPU_EV_MAP, VM_PROT_READ | VM_PROT_WRITE, mirror + page, page, page * 2);
    HostGuestAlias invalid{};
    if (host_view_alias(mirror, page * 2, &invalid) ||
        host_view_alias(mirror + 1, page, &invalid) ||
        host_view_alias(mirror + page * 2, page, &invalid)) return 19;
    host_view_apply(BBGPU_EV_MAP, VM_PROT_READ | VM_PROT_WRITE, mirror + page, page, page);
    HostGuestAlias contiguous{};
    if (!host_view_alias(mirror, page * 2, &contiguous)) return 20;
    host_view_alias_release(&contiguous);
    HostGuestAlias render{};
    if (!host_view_alias(mirror, page, &render)) return 21;
    int result = 0;
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        auto alias = [device newBufferWithBytesNoCopy:render.data
                                               length:page
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
        auto check = [device newBufferWithLength:page options:MTLResourceStorageModeShared];
        auto queue = [device newCommandQueue];
        if (!alias || !check || !queue || !Transfer(ready[0], false)) {
            result = 5;
        } else {
            auto commands = [queue commandBuffer];
            auto blit = [commands blitCommandEncoder];
            [blit copyFromBuffer:alias sourceOffset:0 toBuffer:check destinationOffset:0 size:page];
            [blit fillBuffer:alias range:NSMakeRange(0, page) value:0xa7];
            [blit endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            if (commands.status != MTLCommandBufferStatusCompleted) result = 6;
            auto* bytes = static_cast<unsigned char*>(check.contents);
            for (size_t i = 0; i < page; ++i) if (bytes[i] != 0x5a) result = 7;
            if (!Transfer(done[1], true) || !Transfer(ready[0], false)) {
                result = 8;
            } else {
                host_view_apply(BBGPU_EV_MAP, VM_PROT_READ | VM_PROT_WRITE, mirror, page, page * 2);
                HostGuestAlias replacement{};
                if (host_view_generation() == render.generation ||
                    !host_view_alias(mirror, page, &replacement)) return 22;
                std::memset(replacement.data, 0x79, page);
                commands = [queue commandBuffer];
                blit = [commands blitCommandEncoder];
                [blit fillBuffer:alias range:NSMakeRange(0, page) value:0xc4];
                [blit endEncoding];
                [commands commit];
                [commands waitUntilCompleted];
                if (commands.status != MTLCommandBufferStatusCompleted) result = 15;
                bytes = static_cast<unsigned char*>(alias.contents);
                for (size_t i = 0; i < page; ++i) if (bytes[i] != 0xc4) result = 16;
                auto* replacement_bytes = static_cast<unsigned char*>(replacement.data);
                for (size_t i = 0; i < page; ++i) if (replacement_bytes[i] != 0x79) result = 23;
                host_view_alias_release(&replacement);
                if (!Transfer(done[1], true)) result = 17;
            }
        }
    }
    close(done[1]);
    close(ready[0]);
    int status;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status)) result = 9;
    host_view_alias_release(&render);
    mach_vm_deallocate(task, mirror, page * 3);
    mach_port_deallocate(task, entry);
    if (!result)
        std::printf("PASS: Metal read and wrote %llu bytes shared with a separate process, then retained the original backing after remap\n",
                    static_cast<unsigned long long>(page));
    return result;
}
