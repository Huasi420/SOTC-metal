// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <errno.h>
#include <pthread.h>
#include <time.h>

/* Darwin exposes trylock and absolute realtime deadlines, but no timed lock.
 * Limit each sleep to the remaining time; the uncontended case never sleeps. */
static inline int sotc_lock_pause(const struct timespec *deadline) {
    struct timespec now;
    if (clock_gettime(CLOCK_REALTIME,&now)) return errno;
    if (deadline->tv_sec<now.tv_sec ||
        (deadline->tv_sec==now.tv_sec && deadline->tv_nsec<=now.tv_nsec)) return ETIMEDOUT;
    long ns=1000000;
    if (deadline->tv_sec-now.tv_sec<2) {
        long left=(deadline->tv_sec-now.tv_sec)*1000000000L+deadline->tv_nsec-now.tv_nsec;
        if (left<ns) ns=left;
    }
    nanosleep(&(struct timespec){0,ns},NULL);
    return 0;
}
static inline int sotc_mutex_timedlock(pthread_mutex_t *lock,const struct timespec *deadline) {
    for (;;) {
        int result=pthread_mutex_trylock(lock);
        if (result!=EBUSY) return result;
        result=sotc_lock_pause(deadline);
        if (result) return result;
    }
}
static inline int sotc_rwlock_timedlock(pthread_rwlock_t *lock,int writer,const struct timespec *deadline) {
    for (;;) {
        int result=writer ? pthread_rwlock_trywrlock(lock) : pthread_rwlock_tryrdlock(lock);
        if (result!=EBUSY) return result;
        result=sotc_lock_pause(deadline);
        if (result) return result;
    }
}
