// SPDX-License-Identifier: GPL-2.0-or-later
#include "macos_image.h"
#include "macos_tls.h"
#include "runtime.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int error(const char *message) {
    fprintf(stderr, "%s\n", message);
    return 1;
}

/* The smoke selects the guest library's real exports by name and uses the base PS4 pool size. */
uintptr_t runtime_lookup(const RuntimeExport *table, size_t count, const char *name) {
    for (size_t i = 0; i < count; ++i)
        if (strcmp(table[i].name, name) == 0)
            return (uintptr_t)table[i].function;
    return 0;
}

int runtime_sotc_neo(void) { return 0; }

static int checkDirectMemory(void) {
    typedef int32_t (ABI *Allocate)(int64_t, int64_t, uint64_t, uint64_t, int, int64_t *);
    typedef int32_t (ABI *Map)(void **, uint64_t, int, int, int64_t, uint64_t);
    typedef int32_t (ABI *Release)(uint64_t, uint64_t);
    Allocate allocate = (Allocate)runtime_memory_resolve("sceKernelAllocateDirectMemory");
    Map map = (Map)runtime_memory_resolve("sceKernelMapDirectMemory");
    Release release = (Release)runtime_memory_resolve("sceKernelReleaseDirectMemory");
    const uint64_t size = 16384;
    int64_t phys = -1;
    void *a = NULL;
    void *b = NULL;
    if (!allocate || !map || !release ||
        allocate(0, size, size, size, 0, &phys) != 0 ||
        map(&a, size, 3, 0, phys, size) != 0 ||
        map(&b, size, 3, 0, phys, size) != 0 || a == b)
        return error("Could not create two live aliases of a guest direct-memory allocation");
    const uint64_t pattern = UINT64_C(0xfe204d7654ba2091);
    *(volatile uint64_t *)a = pattern;
    if (*(volatile uint64_t *)b != pattern)
        return error("Guest aliases do not see the same pages");
    if (release(phys, size) != 0 ||
        allocate(0, size, size, size, 0, &phys) != 0 ||
        map(&a, size, 3, 0, phys, size) != 0 ||
        *(volatile uint64_t *)a != 0 || release(phys, size) != 0)
        return error("Guest direct memory was not zeroed on reuse");
    printf("PASS: Darwin direct-memory aliases share writes and clear on reuse\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return error("Usage: loader_smoke /path/to/boot-linked.bin");

    runtime_memory_reserve();
    FILE *boot = fopen(argv[1], "rb");
    char magic[8];
    uint64_t guest_size;
    if (!boot || fread(magic, sizeof magic, 1, boot) != 1 ||
        memcmp(magic, "BBPROBE5", sizeof magic) ||
        fread(&guest_size, sizeof guest_size, 1, boot) != 1 ||
        guest_size == 0 || guest_size > (UINT64_C(512) << 20))
        return error("Invalid BBPROBE5 image");

    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t aligned_size = (guest_size + page - 1) & ~(page - 1);
    const size_t total = aligned_size + (16U << 20);
    unsigned char *image = sotc_macos_allocate_image(total);
    unsigned char *other = sotc_macos_allocate_image(total);
    if (!image || !other || image == other ||
        (uintptr_t)image + total > SOTC_IMAGE_LIMIT || (uintptr_t)other + total > SOTC_IMAGE_LIMIT)
        return error("Could not reserve two non-overlapping guest mappings below 2 GiB");

    if (fseeko(boot, -(off_t)guest_size, SEEK_END) != 0 ||
        fread(image, 1, guest_size, boot) != guest_size)
        return error("Could not read the game's prepared image into the low mapping");
    fclose(boot);

    unsigned char *trampoline = image + aligned_size;
    const unsigned char code[] = {0xb8, 0x2a, 0, 0, 0, 0xc3}; /* mov eax, 42; ret */
    memcpy(trampoline, code, sizeof code);
    if (mprotect(trampoline, page, PROT_READ | PROT_EXEC) != 0 ||
        ((int (*)(void))trampoline)() != 42)
        return error("Could not execute a test trampoline from the low mapping");

    uint64_t tcb[] = {0, 0, 0};
    tcb[0] = (uintptr_t)tcb;
    if (!sotc_macos_set_tcb(tcb))
        return error("Guest TCB is unavailable through the Darwin GS slot");

    printf("PASS: mapped %" PRIu64 " game image bytes at %p, executed the test trampoline, guest TLS at GS+0x%" PRIx32 "\n",
           guest_size, (void *)image, runtime_thread_tcb_offset());
    munmap(image, total);
    munmap(other, total);
    return checkDirectMemory();
}
