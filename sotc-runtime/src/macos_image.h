// SPDX-License-Identifier: GPL-2.0-or-later
#ifndef SOTC_MACOS_IMAGE_H
#define SOTC_MACOS_IMAGE_H
#include <stddef.h>

/* The game uses the top bit of packed 32-bit pointers as a tag. */
#define SOTC_IMAGE_LIMIT 0x80000000ULL

/* Returns an exact, previously unoccupied mapping, or NULL. The size must be page-aligned. */
void *sotc_macos_allocate_image(size_t size);

#endif
