// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: Copyright 2026 Mark Hall (Darwin TCB slot reservation)
#include "macos_tls.h"
#include <stddef.h>
#include <pthread.h>

/* Adapted from Wooloomooloo2/bloodborne_mac_port mac-v0.5.17, src/runtime_thread.c.
 * GS belongs to the host pthread implementation. Reserve a TSD key and use its
 * GS-relative slot for the guest TCB rather than changing the segment base. */
enum { TCB_KEY = 384, TCB_DISPLACEMENT = TCB_KEY * sizeof(void *) };
static int key_reserved;

__attribute__((constructor)) static void reserve_tcb_key(void) {
    pthread_key_t spare[TCB_KEY], key;
    size_t count = 0;
    while (pthread_key_create(&key, NULL) == 0) {
        if (key == TCB_KEY) {
            key_reserved = 1;
            break;
        }
        if (key > TCB_KEY || count == TCB_KEY) {
            pthread_key_delete(key);
            break;
        }
        spare[count++] = key;
    }
    while (count)
        pthread_key_delete(spare[--count]);
}

uint32_t runtime_thread_tcb_offset(void) {
    return TCB_DISPLACEMENT;
}

int sotc_macos_set_tcb(void *tcb) {
    if (!key_reserved || !tcb || pthread_setspecific(TCB_KEY, tcb) != 0)
        return 0;
    void *value;
    __asm__ volatile("movq %%gs:%c1, %0" : "=r"(value) : "i"(TCB_DISPLACEMENT));
    return value == tcb;
}
