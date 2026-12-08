// SPDX-License-Identifier: GPL-2.0-or-later
#include "gpu/bbgpu.h"
#include "gpu_process.h"
#include "host/bbgpu_shared.h"
#include <CoreFoundation/CoreFoundation.h>
#include <time.h>

/* The renderer lives in a separate process. Read motion from its shared snapshot. */
int bbgpu_mouse_take(float *dx, float *dy, unsigned *buttons) {
    static _Thread_local uint64_t previous;
    uint64_t now=clock_gettime_nsec_np(CLOCK_MONOTONIC);
    uint64_t elapsed=now-previous;
    previous=now;
    BbGpuShared *s=gpu_process_shared();
    if (!s || !__atomic_load_n(&s->mouse_captured,__ATOMIC_ACQUIRE)) return 0;
    double seconds=elapsed<100000000 ? elapsed/1e9 : 0;
    *dx=__atomic_load_n(&s->mouse_vx,__ATOMIC_RELAXED)*seconds;
    *dy=__atomic_load_n(&s->mouse_vy,__ATOMIC_RELAXED)*seconds;
    *buttons=__atomic_load_n(&s->mouse_buttons,__ATOMIC_RELAXED);
    return 1;
}

/* The donor host has no SotC slot picker. Present the choices on macOS. A
 * display or response error cancels the request rather than selecting a save. */
static CFUserNotificationRef chooser;
static int choice_count, delete_from;

int bbgpu_save_list_open(const char *title,const char *const *items,int count,int focus,int first_deletable) {
    bbgpu_save_list_close();
    if (count<=0) return 0;
    CFMutableArrayRef choices=CFArrayCreateMutable(NULL,count,&kCFTypeArrayCallBacks);
    for (int i=0;i<count;++i) {
        CFStringRef label=CFStringCreateWithCString(NULL,items[i],kCFStringEncodingUTF8);
        CFArrayAppendValue(choices,label ? label : CFSTR("?"));
        if (label) CFRelease(label);
    }
    CFStringRef heading=CFStringCreateWithCString(NULL,title,kCFStringEncodingUTF8);
    const void *keys[]={kCFUserNotificationAlertHeaderKey,kCFUserNotificationPopUpTitlesKey,
        kCFUserNotificationDefaultButtonTitleKey,kCFUserNotificationAlternateButtonTitleKey,
        kCFUserNotificationOtherButtonTitleKey};
    const void *values[]={heading ? heading : CFSTR("Shadow of the Colossus"),choices,
        CFSTR("Choose"),CFSTR("Cancel"),CFSTR("Delete")};
    CFDictionaryRef options=CFDictionaryCreate(NULL,keys,values,first_deletable>=0 && first_deletable<count ? 5 : 4,
        &kCFTypeDictionaryKeyCallBacks,&kCFTypeDictionaryValueCallBacks);
    SInt32 error=0;
    chooser=CFUserNotificationCreate(NULL,0,kCFUserNotificationPlainAlertLevel |
        CFUserNotificationPopUpSelection(focus>=0 && focus<count ? focus : 0),&error,options);
    CFRelease(options); CFRelease(choices); if (heading) CFRelease(heading);
    choice_count=count; delete_from=first_deletable;
    return 1; /* poll reports cancellation if macOS could not show it */
}

int bbgpu_save_list_poll(void) {
    if (!chooser) return -2;
    CFOptionFlags flags=0;
    SInt32 status=CFUserNotificationReceiveResponse(chooser,0.001,&flags);
    if (status==MACH_RCV_TIMED_OUT) return -1;
    int index=-1;
    CFDictionaryRef response=status ? NULL : CFUserNotificationGetResponseDictionary(chooser);
    CFTypeRef selection=response ? CFDictionaryGetValue(response,kCFUserNotificationPopUpSelectionKey) : NULL;
    if (selection && CFGetTypeID(selection)==CFNumberGetTypeID())
        CFNumberGetValue(selection,kCFNumberIntType,&index);
    CFRelease(chooser); chooser=NULL;
    if (status || index<0 || index>=choice_count) return -2;
    if ((flags&3)==kCFUserNotificationOtherResponse && delete_from>=0 && index>=delete_from)
        return -100-index;
    return (flags&3)==kCFUserNotificationDefaultResponse ? index : -2;
}

void bbgpu_save_list_close(void) {
    if (chooser) { CFUserNotificationCancel(chooser); CFRelease(chooser); chooser=NULL; }
}
