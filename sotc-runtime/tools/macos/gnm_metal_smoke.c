// SPDX-License-Identifier: GPL-2.0-or-later
#include "runtime.h"
#include "gpu/bbgpu.h"
#include "gpu_process.h"
#include "host/bbgpu_shared.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef int32_t (ABI *Allocate)(int64_t,int64_t,uint64_t,uint64_t,int,int64_t *);
typedef int32_t (ABI *Map)(void **,uint64_t,int,int,int64_t,uint64_t);
typedef int32_t (ABI *Submit)(uint32_t,const uint32_t **,uint32_t *,const uint32_t **,uint32_t *);
typedef int32_t (ABI *Done)(void);

static int present_pattern(void) {
    typedef int32_t (ABI *Open)(int32_t,int32_t,int32_t,const void *);
    typedef void (ABI *Attr)(void *,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t);
    typedef int32_t (ABI *Register)(int32_t,int32_t,void *const *,int32_t,const void *);
    typedef int32_t (ABI *Flip)(int32_t,int32_t,int32_t,int64_t);
    typedef struct {
        uint64_t count, process_time, tsc;
        int64_t arg;
        uint64_t submit_tsc, reserved;
        int32_t queue, pending, current, pad;
    } FlipStatus;
    typedef int32_t (ABI *GetStatus)(int32_t,FlipStatus *);
    Open open=(Open)bbgpu_resolve("Up36PTk687E");
    Attr attr=(Attr)bbgpu_resolve("i6-sR91Wt-4");
    Register reg=(Register)bbgpu_resolve("w3BY+tAEiQY");
    Flip flip=(Flip)bbgpu_resolve("U46NwOiJpys");
    GetStatus status=(GetStatus)bbgpu_resolve("SbU3dwp80lQ");
    if (!open || !attr || !reg || !flip || !status) return 1;

    Allocate allocate=(Allocate)runtime_memory_resolve("rTXw65xmLIA");
    Map map=(Map)runtime_memory_resolve("L-Q3LEjIbgA");
    enum { Width=640, Height=360, Page=16384 };
    size_t bytes=(Width*Height*4+Page-1)&~(Page-1);
    int64_t phys;
    void *view=NULL;
    if (allocate(0,INT64_MAX,bytes,Page,0,&phys) || map(&view,bytes,0x33,0,phys,Page)) return 1;
    uint32_t *pixels=view;
    for (int y=0;y<Height;++y)
        for (int x=0;x<Width;++x)
            pixels[y*Width+x]=0xff000040u | ((x*255u/Width)<<16) | ((y*255u/Height)<<8);

    int handle=open(1,0,0,NULL);
    uint64_t attribute[8]={0};
    attr(attribute,0x80000000u,1,0,Width,Height,Width);
    if (handle<0 || reg(handle,0,&view,1,attribute)<0 || flip(handle,0,1,0x501c)<0) return 1;
    FlipStatus current={0};
    for (unsigned i=0;i<5000;++i) {
        if (status(handle,&current)<0) return 1;
        if (current.count && current.arg==0x501c && current.current==0) {
            puts("PASS: PS4 VideoOut acknowledged the 640x360 test framebuffer and its flip tag");
            return 0;
        }
        usleep(1000);
    }
    fputs("No matching VideoOut flip acknowledgement\n",stderr);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    setvbuf(stdout, NULL, _IONBF, 0);
    runtime_memory_reserve();
    Allocate allocate=(Allocate)runtime_memory_resolve("rTXw65xmLIA");
    Map map=(Map)runtime_memory_resolve("L-Q3LEjIbgA");
    const uint32_t page=16384;
    int64_t phys;
    void *commands=NULL, *alias=NULL;
    if (!allocate || !map || allocate(0,page,page,page,0,&phys) ||
        map(&commands,page,0x33,0,phys,page)) return 1;
    gpu_process_start(); /* replay the first view; the alias is added live */
    atexit(gpu_process_stop);
    if (map(&alias,page,0x33,0,phys,page)) return 1;
    BbGpuConfig config={"Shadow of the Colossus - graphics test","CUSA08809",argv[1],0,0,640,360};
    if (bbgpu_init_remote(&config,gpu_process_shared())) return 1;
    gpu_process_rendering();
    Submit submit=(Submit)bbgpu_resolve("zwY0YV91TTI");
    Done done=(Done)bbgpu_resolve("yvZ73uQUqrk");
    if (!submit || !done) return 1;

    uint32_t *packet=commands;
    uintptr_t target=(uintptr_t)alias+512;
    const uint32_t marker=0xc0110555;
    // Type-3 WRITE_DATA, one dword, memory destination.
    packet[0]=0xc0033700; packet[1]=5u<<8;
    packet[2]=(uint32_t)target; packet[3]=(uint32_t)(target>>32); packet[4]=marker;
    const uint32_t *batch[]={packet}; uint32_t sizes[]={5*sizeof(*packet)};
    if (submit(1,batch,sizes,NULL,NULL) || done()) return 1;
    uint32_t *result=(uint32_t *)((uintptr_t)commands+512);
    for (unsigned i=0;i<5000 && __atomic_load_n(result,__ATOMIC_ACQUIRE)!=marker;++i) usleep(1000);
    if (__atomic_load_n(result,__ATOMIC_ACQUIRE)!=marker) {
        fputs("PM4 write was not visible in the runtime alias\n",stderr); return 1;
    }
    puts("PASS: sceGnmSubmitCommandBuffers sent a PM4 WRITE_DATA to the native host; the runtime read the marker through its other mapping");
    return present_pattern();
}
