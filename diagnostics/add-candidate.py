from pathlib import Path
r=Path('metal-renderer/gpu/shadps4/video_core/renderer_vulkan')
p=r/'vk_rasterizer.h';s=p.read_text()
i=s.index('    void CaptureSotcDraw(')
p.write_text(s[:i]+'''    bool ProbeSotcDepth(const GraphicsPipeline*, const RenderState&, const Metal::Draw::DrawState&,
                        bool indexed, VAddr indirect_address, Metal::BufferRef args_buffer, bool after);
'''+s[i:])
p=r/'vk_rasterizer.cpp';s=p.read_text()
s=s.replace('static std::atomic<VAddr> sotc_capture_display','static bool sotc_depth_probe_armed;\nstatic u32 sotc_probe_ordinal;\nstatic std::atomic<VAddr> sotc_capture_display')
s=s.replace('        phase = Idle;\n        gbuffer', '        phase = Idle;\n        sotc_depth_probe_armed = false;\n        gbuffer')
s=s.replace('            phase = Geometry;\n            draws', '            phase = Geometry;\n            sotc_depth_probe_armed = std::getenv("SOTC_PROBE_VS") != nullptr;\n            draws')
s=s.replace('    ++draws;\n    auto retain', '    ++draws;\n    sotc_probe_ordinal = draws;\n    auto retain')
i=s.index('void Rasterizer::CaptureSotcDraw')
s=s[:i]+'''// The register or CPU-owned indirect record is a selection hint only. The indirect
// buffer used by the GPU is copied independently and the real draw is left intact.
bool Rasterizer::ProbeSotcDepth(const GraphicsPipeline* pipeline, const RenderState& state,
                                const Metal::Draw::DrawState& dynamic, bool indexed,
                                VAddr arg_address, Metal::BufferRef gpu_args, bool after) {
    if (!sotc_depth_probe_armed || !indexed || !state.has_depth || state.colors[0].texture ||
        state.width != 1280 || state.height != 720 || !db_desc.first) return false;
    const auto& regs = Regs();
    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto* fs = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    static const u64 wanted = std::strtoull(std::getenv("SOTC_PROBE_VS"), nullptr, 0);
    if (!regs.depth_control.depth_write_enable || vs.pgm_hash != wanted) return false;
    const char* dir = std::getenv("SOTC_SCENE_CAPTURE_DIR");
    const auto& image = texture_cache.GetImage(db_desc.first);
    const auto& a = state.depth;
    SotcTarget target{Metal::Object::Retain(a.texture), db_desc.first, image.image_uid,
                      image.info.guest_address, state.width, state.height,
                      a.level, a.slice, a.depth_plane, image.info.pixel_format};
    if (after) {
        DumpSotcTarget(device, scheduler, runtime, texture_cache, target, dir, "one-after");
        sotc_depth_probe_armed = false;
        return true;
    }
    VkDrawIndexedIndirectCommand args{};
    if (arg_address) {
        if (buffer_cache.IsRegionGpuModified(arg_address, sizeof(args)) ||
            !runtime_memory_read_backing(arg_address, &args, sizeof(args))) return false;
    } else {
        const auto [vertex, instance] = GetDrawOffsets(regs, vs, pipeline->GetFetchShader());
        args = {regs.num_indices, regs.num_instances.NumInstances(), 0, s32(vertex), instance};
    }
    if (args.indexCount != 246696 || args.instanceCount != 1) return false;
    std::string meta = fmt::format(
        "draw={} vs={:#x} fs={:#x} index_count={} instances={} firstIndex={} baseVertex={} firstInstance={} "
        "indirect_guest={:#x} depth={:#x} mip={} slice={} plane={} clear={} stencilClear={} "
        "depthTest={} depthWrite={} depthFunc={} stencil={} frontRef={} backRef={} cull={} cullAll={} "
        "discard={} winding={} viewport={},{},{},{},{},{} scissor={},{},{},{} "
        "indexWidth={} indexGuestBase={:#x} indexOffset={}\\n",
        sotc_probe_ordinal,vs.pgm_hash,fs ? fs->pgm_hash : 0,args.indexCount,args.instanceCount,
        args.firstIndex,args.vertexOffset,args.firstInstance,arg_address,target.address,target.level,target.slice,
        target.z,a.clear,a.clear_stencil,unsigned(regs.depth_control.depth_enable),
        unsigned(regs.depth_control.depth_write_enable),unsigned(regs.depth_control.depth_func),
        unsigned(regs.depth_control.stencil_enable),dynamic.stencil_ref_front,dynamic.stencil_ref_back,
        unsigned(dynamic.cull),dynamic.cull_all,dynamic.rasterizer_discard,unsigned(dynamic.front_face),
        dynamic.viewport_x,dynamic.viewport_y,dynamic.viewport_width,dynamic.viewport_height,
        dynamic.min_depth,dynamic.max_depth,dynamic.scissor_x,dynamic.scissor_y,dynamic.scissor_width,
        dynamic.scissor_height,Metal::Draw::IndexSize(index_bind.type),regs.index_base_address.Address<VAddr>(),
        index_bind.buffer.offset);
    // Each sample is copied on the real GPU queue, before this one draw. Respect
    // the actual Metal allocation and keep all diagnostic staging objects alive.
    auto sample = [&](std::string name, Metal::BufferRef src, u32 bytes) {
        if (!src.buffer || !bytes) return;
        const auto length = Metal::SotcBufferLength(src.buffer);
        if (src.offset >= length) return;
        bytes = u32(std::min<u64>(length - src.offset, bytes));
        auto dst = std::make_shared<VideoCore::Buffer>(device,VideoCore::MemoryType::HostCached,0,bytes,"SotC draw sample");
        scheduler.Record([src,to=dst->Ref(),bytes](Metal::Encoder& e){e.CopyBuffer(src,to,bytes);});
        auto path=fmt::format("{}/one-{}.bin",dir,name);
        scheduler.DeferPriorityOperation([dst,path,bytes]{
            if(auto* f=std::fopen(path.c_str(),"wb")){std::fwrite(dst->mapped_data.data(),1,bytes,f);std::fclose(f);}
        });
    };
    DumpSotcTarget(device,scheduler,runtime,texture_cache,target,dir,"one-before");
    sample("gpu-args",gpu_args,sizeof(args));
    auto indices = index_bind.buffer;
    const u64 width = Metal::Draw::IndexSize(index_bind.type);
    indices.offset += width*args.firstIndex;
    sample("indices",indices,u32(width*args.indexCount));
    for (u32 i=0;i<vertex_binds.streams.size();++i) {
        const auto& stream=vertex_binds.streams[i];
        if (!stream.buffer.buffer) continue;
        meta+=fmt::format("vertex {} offset={} stride={}\\n",i,stream.buffer.offset,stream.stride);
        sample(fmt::format("vertex{}",i),stream.buffer,512);
    }
    for (u32 i=0;i<bound.size();++i) {
        const auto& b=bound[i];
        if (!b.buffer.buffer) continue;
        meta+=fmt::format("binding {} offset={} size={}\\n",i,b.buffer.offset,b.size);
        sample(fmt::format("binding{}",i),b.buffer,u32(std::min<u64>(b.size,256)));
    }
    if (auto* f=std::fopen(fmt::format("{}/one-draw.txt",dir).c_str(),"w")) {
        std::fwrite(meta.data(),1,meta.size(),f);std::fclose(f);
    }
    if (auto* f=std::fopen(fmt::format("{}/one-push.bin",dir).c_str(),"wb")) {
        std::fwrite(&push_data,1,sizeof(push_data),f);std::fclose(f);
    }
    return true;
}

'''+s[i:]
for func,args in [('DrawRecord','0, {}'),('DrawIndirectRecord','indirect.args, buffer ? buffer->Ref(base) : Metal::BufferRef{}')]:
 idx=s.index('void Rasterizer::'+func+'(')
 i=s.index('    scheduler.BeginRendering(state);',idx)
 s=s[:i]+f'    const bool one = sotc_depth_probe_armed && ProbeSotcDepth(pipeline,state,draw_state,is_indexed,{args},false);\n'+s[i:]
 i=s.index('    DebugState.IncDrawCall();',i)
 s=s[:i]+f'    if (one) ProbeSotcDepth(pipeline,state,draw_state,is_indexed,{args},true);\n'+s[i:]
p.write_text(s)
r=r.parent/'renderer_metal'
p=r/'sotc_readback_check.h';p.write_text(p.read_text().replace('void SotcReduceTexture','uint64_t SotcBufferLength(void* buffer);\nvoid SotcReduceTexture'))
p=r/'sotc_readback_check.mm';p.write_text(p.read_text().replace('void SotcReduceTexture','uint64_t SotcBufferLength(void* buffer) { return [(__bridge id<MTLBuffer>)buffer length]; }\n\nvoid SotcReduceTexture'))
