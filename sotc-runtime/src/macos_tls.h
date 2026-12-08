// SPDX-License-Identifier: GPL-2.0-or-later
#ifndef SOTC_MACOS_TLS_H
#define SOTC_MACOS_TLS_H
#include <stdint.h>

/* Guest instructions must use this displacement in the x86_64 host's GS segment. */
uint32_t runtime_thread_tcb_offset(void);
int sotc_macos_set_tcb(void *tcb);

#endif
