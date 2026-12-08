// SPDX-License-Identifier: GPL-2.0-or-later
#include "macos_image.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>

void *sotc_macos_allocate_image(size_t size) {
    const mach_vm_address_t first = 0x400000;
    const mach_vm_address_t stride = 64U * 1024 * 1024;
    if (size == 0 || size > SOTC_IMAGE_LIMIT - first || size % vm_page_size)
        return NULL;

    for (mach_vm_address_t base = first; base <= SOTC_IMAGE_LIMIT - size; base += stride) {
        mach_vm_address_t address = base;
        /* No VM_FLAGS_OVERWRITE: a collision must never displace an existing mapping. */
        if (mach_vm_allocate(mach_task_self(), &address, size, VM_FLAGS_FIXED) == KERN_SUCCESS)
            return (void *)(uintptr_t)address;
    }
    return NULL;
}
