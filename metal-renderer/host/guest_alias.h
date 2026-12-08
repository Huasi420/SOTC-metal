// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Independently mapped view of a contiguous, page-aligned guest range. Start with
 * an empty alias and keep it mapped until all GPU work using it finishes. A changed
 * generation requires resolving the guest range again before issuing new GPU work.
 * The generation tracks backing changes, not CPU/GPU access permissions. */
typedef struct {
    void *data;
    uint64_t size;
    uint64_t generation;
} HostGuestAlias;
int host_view_alias(uint64_t address, uint64_t size, HostGuestAlias *alias);
uint64_t host_view_generation(void);
void host_view_alias_release(HostGuestAlias *alias);

typedef struct {
    uint64_t address;
    const void *source;
    uint64_t size;
} HostGuestWrite;

/* Write sorted, disjoint spans while holding the view table stable. Returns zero
 * without writing anything if any span is invalid or unmapped. */
int host_view_write_batch(const HostGuestWrite *writes, uint64_t count);
/* Also rejects a batch if the host mapping changed since the supplied generation. */
int host_view_write_batch_at_generation(const HostGuestWrite *writes, uint64_t count,
                                        uint64_t generation);
/* Copies mapped spans and zero fills holes while the guest view table is stable. */
void host_view_copy_sparse(uint64_t address, void *out, uint64_t size);

#ifdef __cplusplus
}
#endif
