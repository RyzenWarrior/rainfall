#include "rainfall/render/rf_host_alloc.h"
#include "rainfall/render/rf/renderer.h"
#include "bloom_blur_sdl.h"
#include "rainfall/render/gpu/gpu_pipeline.h"
#include "rainfall/render/gpu/gpu.h"
#include "rainfall/render/gpu/peekz_ring.h"
#include "rainfall/render/gpu/rf_overflow_log.h"
#include "rainfall/render/gpu/viewport_math.h"
#include "rainfall/render/common/renderer_helpers.h"
#include "rainfall/render/common/efb_frame_executor.h"
#include "rainfall/render/common/efb_copy_policy.h"
#include "rainfall/render/common/efb_frame_split.h"
#include "efb_poke_z_sdl.h"
#include "rainfall/render/common/shader_gen_common.h"
#include "rainfall/render/texture/texture_cache.h"
#include "dolphin/gx.h"
#include "rainfall/render/gx_internal/internal.h"
#include "rainfall/render/backend.h"
#include "rainfall/render/common/persistent_vertex_pool.h"
#include "rainfall/dev/dev.h"
#include "rainfall/dev/snapshot.h"
#include "rainfall/profiling.h"
#include "rainfall/render/common/gpu_threaded_internal.h"
#include "rainfall/window.h"
#include "rainfall/platform.h"
#include "backend_sdlgpu_internal.h"
#include "post_process_sdl3_internal.h"
#include "rainfall/render/rf/post_process.h"
#include "rainfall/heap_diag.h"
#include "rainfall/log.h"
#include <SDL3/SDL_gpu.h>
#include "gpu_track_sdl.h"

#if defined(__APPLE__) && !PLATFORM_IOS
namespace rainfall::gpu {
bool textureHasDeferredMacOSWork();
} // namespace rainfall::gpu

#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <vector>
#include <utility>
#include <new>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
#include "rainfall/render/common/cpu_track.h"

namespace rainfall::sdlgpu {
using namespace rainfall::gpu;
using namespace rainfall::frame;

static bool s_initialized = false;
#if RAINFALL_DEV_MODE
static bool s_devInitialized = false;
#endif
static rainfall::backend::InitParams s_initParams = {};
static void (*s_onEvent)(void*) = nullptr;
static void (*s_getClearColor)(float*, float*, float*, float*) = nullptr;
static void (*s_onDepthEFBCopy)(SDL_GPUCommandBuffer*, SDL_GPUTexture*,
                                SDL_GPUTexture*, u16, u16, u16, u16) = nullptr;
static void (*s_onSwapchainOverlay)(SDL_GPUCommandBuffer*, SDL_GPUTexture*,
                                    SDL_GPUTexture*, int, int) = nullptr;

static SDL_GPUShader* s_depthToIA8VS = nullptr;
static SDL_GPUShader* s_depthToIA8FS = nullptr;
static SDL_GPUGraphicsPipeline* s_depthToIA8Pipeline = nullptr;
static SDL_GPUSampler* s_depthSampler = nullptr;
static SDL_GPUTexture* s_efbSavedColor = nullptr;
static SDL_GPUTexture* s_efbSavedVelocity = nullptr;
static SDL_GPUShader* s_sceneDepthSnapshotFS = nullptr;
static SDL_GPUGraphicsPipeline* s_sceneDepthSnapshotPipeline = nullptr;
static SDL_GPUTexture* s_sceneDepthSnapshot = nullptr;
static bool s_sceneDepthSnapshotValid = false;
static SDL_GPUShader* s_clearVS = nullptr;
static SDL_GPUShader* s_clearFS = nullptr;
static SDL_GPUGraphicsPipeline* s_clearPipeline = nullptr;
static SDL_GPUGraphicsPipeline* s_clearPipelineMRT = nullptr;
static SDL_GPUBuffer* s_fullscreenVtxBuffer = nullptr;


static const char* s_clearVSSource =
    "struct VSInput {\n"
    "    float2 pos : TEXCOORD0;\n"
    "};\n"
    "struct VSOutput {\n"
    "    float4 position : SV_Position;\n"
    "};\n"
    "VSOutput VSMain(VSInput input) {\n"
    "    VSOutput o;\n"
    "    o.position = float4(input.pos, 0.0, 1.0);\n"
    "    return o;\n"
    "}\n";

static const char* s_clearFSSource =
    "cbuffer ClearParams : register(b0, space3) {\n"
    "    float4 color;\n"
    "};\n"
    "float4 PSMain() : SV_Target0 {\n"
    "    return color;\n"
    "}\n";

static rainfall::Window s_ownedWindow;
static rainfall::Window* s_window = nullptr;
static bool s_ownsWindow = false;
static SDL_GPUDevice* s_gpuDevice = nullptr;

static int s_renderWidth = 640;
static int s_renderHeight = 480;
static float s_renderScale = 1.0f;
static int s_windowWidth = 640;
static int s_windowHeight = 480;

static const float GAME_ASPECT_RATIO_DEFAULT = 4.0f / 3.0f;
static std::atomic<float> s_gameAspectRatio = 4.0f / 3.0f;

static rainfall::renderer::helpers::ViewportRect s_viewport{0, 0, 640, 480};

static SDL_GPUTexture* s_depthTextureSlots[rainfall::gpu::kFrameQueueDepth] = {};
static u32 s_curSlot = 0;
static Uint32 s_depthWidth = 0;
static Uint32 s_depthHeight = 0;
static SDL_GPUTextureFormat s_depthFormat = SDL_GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT;
static SDL_GPUTextureFormat s_colorFormat = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
static bool s_depthIsSampleable = false;
static bool s_hasStencil = true;
} // namespace rainfall::sdlgpu


namespace rainfall::sdlgpu {
static void ensureFullscreenVertexBuffer() {
    if (!s_gpuDevice || s_fullscreenVtxBuffer) return;

    const float verts[6] = { -1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f };
    SDL_GPUBufferCreateInfo bci = {};
    bci.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    bci.size = sizeof(verts);
    SDL_GPUBuffer* buffer = SDL_CreateGPUBuffer(s_gpuDevice, &bci);
    if (!buffer) {
        rainfall::logging::error("sdl", "failed to create fullscreen triangle buffer: %s", SDL_GetError());
        return;
    }

    SDL_GPUTransferBufferCreateInfo tci = {};
    tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tci.size = sizeof(verts);
    SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(s_gpuDevice, &tci);
    if (!tb) {
        SDL_ReleaseGPUBuffer(s_gpuDevice, buffer);
        return;
    }
    if (void* mapped = SDL_MapGPUTransferBuffer(s_gpuDevice, tb, false)) {
        memcpy(mapped, verts, sizeof(verts));
        SDL_UnmapGPUTransferBuffer(s_gpuDevice, tb);
    }

    SDL_GPUCommandBuffer* cb = SDL_AcquireGPUCommandBuffer(s_gpuDevice);
    if (cb) {
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cb);
        if (cp) {
            SDL_GPUTransferBufferLocation src = {};
            src.transfer_buffer = tb;
            src.offset = 0;
            SDL_GPUBufferRegion dst = {};
            dst.buffer = buffer;
            dst.offset = 0;
            dst.size = sizeof(verts);
            SDL_UploadToGPUBuffer(cp, &src, &dst, false);
            SDL_EndGPUCopyPass(cp);
        }
        SDL_SubmitGPUCommandBuffer(cb);
    }
    SDL_ReleaseGPUTransferBuffer(s_gpuDevice, tb);
    s_fullscreenVtxBuffer = buffer;
}

static void depthEFBCopy(SDL_GPUCommandBuffer* cmdBuf,
                                  SDL_GPUTexture* depthTex, SDL_GPUTexture* destTex,
                                  u16 srcX, u16 srcY, u16 srcW, u16 srcH) {
    if (!s_depthToIA8Pipeline || !s_depthSampler) return;

    SDL_GPUColorTargetInfo ia8ct = {};
    ia8ct.texture = destTex;
    ia8ct.load_op = SDL_GPU_LOADOP_DONT_CARE;
    ia8ct.store_op = SDL_GPU_STOREOP_STORE;

    SDL_GPURenderPass* ia8rp = SDL_BeginGPURenderPass(cmdBuf, &ia8ct, 1, nullptr);
    if (ia8rp) {
        SDL_BindGPUGraphicsPipeline(ia8rp, s_depthToIA8Pipeline);

        float gameW = s_initParams.gameWidth > 0 ? (float)s_initParams.gameWidth : 640.0f;
        float gameH = s_initParams.gameHeight > 0 ? (float)s_initParams.gameHeight : 480.0f;
        float srcRect[4];
        srcRect[0] = (float)srcX / gameW;
        srcRect[1] = (float)srcY / gameH;
        srcRect[2] = (float)srcW / gameW;
        srcRect[3] = (float)srcH / gameH;
        SDL_PushGPUFragmentUniformData(cmdBuf, 0, srcRect, sizeof(srcRect));

        SDL_GPUTextureSamplerBinding tsb = {};
        tsb.texture = depthTex;
        tsb.sampler = s_depthSampler;
        SDL_BindGPUFragmentSamplers(ia8rp, 0, &tsb, 1);

        SDL_DrawGPUPrimitives(ia8rp, 3, 1, 0, 0);
        SDL_EndGPURenderPass(ia8rp);
    }
}

#ifdef __APPLE__
static const char* s_sceneDepthSnapshotFSSource =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "fragment float4 PSMain(float4 pos [[position]],\n"
    "                       depth2d<float> depthTex [[texture(0)]]) {\n"
    "    float depth = depthTex.read(uint2(pos.xy));\n"
    "    return float4(depth, 0.0, 0.0, 1.0);\n"
    "}\n";
#else
static const char* s_sceneDepthSnapshotFSSource =
    "Texture2D<float> depthTex : register(t0, space2);\n"
    "SamplerState depthSamp : register(s0, space2);\n"
    "float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {\n"
    "    float depth = depthTex.Load(int3(int2(pos.xy), 0));\n"
    "    return float4(depth, 0.0, 0.0, 1.0);\n"
    "}\n";
#endif

static SDL_GPUTexture* ensureSceneDepthSnapshotTexture() {
    if (s_sceneDepthSnapshot || s_depthWidth == 0 || s_depthHeight == 0)
        return s_sceneDepthSnapshot;
    gpu::DeviceScopeLock lock;
    SDL_GPUTextureCreateInfo ci = {};
    ci.type = SDL_GPU_TEXTURETYPE_2D;
    ci.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    ci.width = s_depthWidth;
    ci.height = s_depthHeight;
    ci.layer_count_or_depth = 1;
    ci.num_levels = 1;
    ci.sample_count = SDL_GPU_SAMPLECOUNT_1;
    ci.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    s_sceneDepthSnapshot = SDL_CreateGPUTexture(s_gpuDevice, &ci);
    if (!s_sceneDepthSnapshot)
        rainfall::logging::error("sdl", "Failed to create scene depth snapshot: %s", SDL_GetError());
    return s_sceneDepthSnapshot;
}

static void snapshotSceneDepth(SDL_GPUCommandBuffer* cmdBuf, const gpu::FrameData* frameData,
                                       u32 cmdStart, u32 cmdEnd, bool depthCleared) {
    if (!rainfall::gpu::drawRangeSamplesSceneDepth(frameData, cmdStart, cmdEnd))
        return;

    s_sceneDepthSnapshotValid = false;
    if (depthCleared || !s_depthIsSampleable || !s_sceneDepthSnapshotPipeline ||
        !s_depthSampler || !s_depthTextureSlots[s_curSlot] || !ensureSceneDepthSnapshotTexture())
        return;

    SDL_GPUColorTargetInfo target = {};
    target.texture = s_sceneDepthSnapshot;
    target.load_op = SDL_GPU_LOADOP_DONT_CARE;
    target.store_op = SDL_GPU_STOREOP_STORE;

    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmdBuf, &target, 1, nullptr);
    if (!pass)
        return;

    SDL_GPUTextureSamplerBinding tsb = {};
    tsb.texture = s_depthTextureSlots[s_curSlot];
    tsb.sampler = s_depthSampler;
    SDL_BindGPUGraphicsPipeline(pass, s_sceneDepthSnapshotPipeline);
    SDL_BindGPUFragmentSamplers(pass, 0, &tsb, 1);
    SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
    SDL_EndGPURenderPass(pass);

    s_sceneDepthSnapshotValid = true;
}

static SDL_GPUTexture* getSceneDepthSnapshotCallback() {
    return s_sceneDepthSnapshotValid ? s_sceneDepthSnapshot : nullptr;
}

static void efbClearRect(SDL_GPUCommandBuffer* cmdBuf, SDL_GPURenderPass* rp,
                                 u32 numColorTargets,
                                 u16 srcX, u16 srcY, u16 srcW, u16 srcH,
                                 u8 clrR, u8 clrG, u8 clrB, u8 clrA) {
    SDL_GPUGraphicsPipeline* pipeline = numColorTargets > 1 ? s_clearPipelineMRT : s_clearPipeline;
    if (!pipeline || !s_fullscreenVtxBuffer || srcW == 0 || srcH == 0) return;

    float gameW = s_initParams.gameWidth > 0 ? (float)s_initParams.gameWidth : 640.0f;
    float gameH = s_initParams.gameHeight > 0 ? (float)s_initParams.gameHeight : 480.0f;
    float scaleX = (float)s_renderWidth / gameW;
    float scaleY = (float)s_renderHeight / gameH;

    SDL_GPUViewport vp = {};
    vp.x = 0.0f;
    vp.y = 0.0f;
    vp.w = (float)s_renderWidth;
    vp.h = (float)s_renderHeight;
    vp.min_depth = 0.0f;
    vp.max_depth = 1.0f;
    SDL_SetGPUViewport(rp, &vp);

    SDL_Rect sc = {};
    sc.x = (int)(srcX * scaleX);
    sc.y = (int)(srcY * scaleY);
    sc.w = (int)(srcW * scaleX);
    sc.h = (int)(srcH * scaleY);
    if (sc.x + sc.w > s_renderWidth) sc.w = s_renderWidth - sc.x;
    if (sc.y + sc.h > s_renderHeight) sc.h = s_renderHeight - sc.y;
    if (sc.x < 0) { sc.w += sc.x; sc.x = 0; }
    if (sc.y < 0) { sc.h += sc.y; sc.y = 0; }
    if (sc.w <= 0 || sc.h <= 0) return;
    SDL_SetGPUScissor(rp, &sc);

    SDL_BindGPUGraphicsPipeline(rp, pipeline);

    SDL_GPUBufferBinding fsbb = {};
    fsbb.buffer = s_fullscreenVtxBuffer;
    fsbb.offset = 0;
    SDL_BindGPUVertexBuffers(rp, 0, &fsbb, 1);

    float clr[4];
    clr[0] = clrR / 255.0f;
    clr[1] = clrG / 255.0f;
    clr[2] = clrB / 255.0f;
    clr[3] = clrA / 255.0f;
    SDL_PushGPUFragmentUniformData(cmdBuf, 0, clr, sizeof(clr));

    SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
}

static void initDepthToIA8Shaders() {
    if (!s_gpuDevice || !s_depthIsSampleable) return;

    rainfall::shader::DepthToIA8Target target;
#ifdef __APPLE__
    target.language = shader::Lang::Msl;
#else
    target.language = shader::Lang::Hlsl;
#endif
    target.explicitBindings = false;
    target.flipDepth = true;
    std::string vsSource = rainfall::shader::depthToIA8Vertex(target);
    std::string fsSource = rainfall::shader::depthToIA8Fragment(target);

    s_depthToIA8VS = rainfall::gpu::compileShaderFromHLSL(s_gpuDevice, vsSource.c_str(),
        "VSMain", SDL_GPU_SHADERSTAGE_VERTEX, 0, 0);
    s_depthToIA8FS = rainfall::gpu::compileShaderFromHLSL(s_gpuDevice, fsSource.c_str(),
        "PSMain", SDL_GPU_SHADERSTAGE_FRAGMENT, 1, 1);

    if (s_depthToIA8VS && s_depthToIA8FS) {
        SDL_GPUGraphicsPipelineCreateInfo pci = {};
        pci.vertex_shader = s_depthToIA8VS;
        pci.fragment_shader = s_depthToIA8FS;
        pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;

        SDL_GPUColorTargetDescription ctd = {};
        ctd.format = s_colorFormat;
        pci.target_info.num_color_targets = 1;
        pci.target_info.color_target_descriptions = &ctd;
        pci.target_info.has_depth_stencil_target = false;

        pci.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
        pci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;

        s_depthToIA8Pipeline = SDL_CreateGPUGraphicsPipeline(s_gpuDevice, &pci);
        if (!s_depthToIA8Pipeline) {
            rainfall::logging::error("sdl", "Failed to create depth-to-IA8 pipeline: %s", SDL_GetError());
        }
    } else {
        rainfall::logging::error("sdl", "Failed to compile depth-to-IA8 shaders");
    }

    SDL_GPUSamplerCreateInfo sci = {};
    sci.min_filter = SDL_GPU_FILTER_NEAREST;
    sci.mag_filter = SDL_GPU_FILTER_NEAREST;
    sci.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    sci.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    sci.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    sci.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    s_depthSampler = SDL_CreateGPUSampler(s_gpuDevice, &sci);

    s_sceneDepthSnapshotFS = rainfall::gpu::compileShaderFromHLSL(s_gpuDevice, s_sceneDepthSnapshotFSSource,
        "PSMain", SDL_GPU_SHADERSTAGE_FRAGMENT, 0, 1);
    if (s_depthToIA8VS && s_sceneDepthSnapshotFS) {
        SDL_GPUGraphicsPipelineCreateInfo pci = {};
        pci.vertex_shader = s_depthToIA8VS;
        pci.fragment_shader = s_sceneDepthSnapshotFS;
        pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;

        SDL_GPUColorTargetDescription ctd = {};
        ctd.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
        pci.target_info.num_color_targets = 1;
        pci.target_info.color_target_descriptions = &ctd;
        pci.target_info.has_depth_stencil_target = false;

        pci.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
        pci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;

        s_sceneDepthSnapshotPipeline = SDL_CreateGPUGraphicsPipeline(s_gpuDevice, &pci);
    }
    if (!s_sceneDepthSnapshotPipeline) {
        rainfall::logging::error("sdl", "Failed to create scene depth snapshot pipeline: %s", SDL_GetError());
    }
}

static void shutdownDepthToIA8Shaders() {
    if (!s_gpuDevice) return;
    if (s_sceneDepthSnapshotPipeline) {
        SDL_ReleaseGPUGraphicsPipeline(s_gpuDevice, s_sceneDepthSnapshotPipeline);
        s_sceneDepthSnapshotPipeline = nullptr;
    }
    if (s_sceneDepthSnapshotFS) {
        SDL_ReleaseGPUShader(s_gpuDevice, s_sceneDepthSnapshotFS);
        s_sceneDepthSnapshotFS = nullptr;
    }
    if (s_depthToIA8Pipeline) {
        SDL_ReleaseGPUGraphicsPipeline(s_gpuDevice, s_depthToIA8Pipeline);
        s_depthToIA8Pipeline = nullptr;
    }
    if (s_depthToIA8VS) {
        SDL_ReleaseGPUShader(s_gpuDevice, s_depthToIA8VS);
        s_depthToIA8VS = nullptr;
    }
    if (s_depthToIA8FS) {
        SDL_ReleaseGPUShader(s_gpuDevice, s_depthToIA8FS);
        s_depthToIA8FS = nullptr;
    }
    if (s_depthSampler) {
        SDL_ReleaseGPUSampler(s_gpuDevice, s_depthSampler);
        s_depthSampler = nullptr;
    }
}

static void initClearPipeline() {
    if (!s_gpuDevice) return;

    rainfall::sdlgpu::ensureFullscreenVertexBuffer();

    s_clearVS = rainfall::gpu::compileShaderFromHLSL(s_gpuDevice, s_clearVSSource,
        "VSMain", SDL_GPU_SHADERSTAGE_VERTEX, 0, 0);
    s_clearFS = rainfall::gpu::compileShaderFromHLSL(s_gpuDevice, s_clearFSSource,
        "PSMain", SDL_GPU_SHADERSTAGE_FRAGMENT, 1, 0);

    if (s_clearVS && s_clearFS) {
        SDL_GPUGraphicsPipelineCreateInfo pci = {};
        pci.vertex_shader = s_clearVS;
        pci.fragment_shader = s_clearFS;
        pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;

        SDL_GPUVertexBufferDescription fsVbDesc = {};
        fsVbDesc.slot = 0;
        fsVbDesc.pitch = 2 * sizeof(float);
        fsVbDesc.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
        SDL_GPUVertexAttribute fsVAttr = {};
        fsVAttr.location = 0;
        fsVAttr.buffer_slot = 0;
        fsVAttr.format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2;
        fsVAttr.offset = 0;
        SDL_GPUVertexInputState fsVertexInput = {};
        fsVertexInput.num_vertex_buffers = 1;
        fsVertexInput.vertex_buffer_descriptions = &fsVbDesc;
        fsVertexInput.num_vertex_attributes = 1;
        fsVertexInput.vertex_attributes = &fsVAttr;
        pci.vertex_input_state = fsVertexInput;

        SDL_GPUColorTargetDescription ctd = {};
        ctd.format = s_colorFormat;
        pci.target_info.num_color_targets = 1;
        pci.target_info.color_target_descriptions = &ctd;
        pci.target_info.has_depth_stencil_target = true;
        pci.target_info.depth_stencil_format = s_depthFormat;

        pci.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
        pci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;

        pci.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_ALWAYS;
        pci.depth_stencil_state.enable_depth_test = false;
        pci.depth_stencil_state.enable_depth_write = false;

        s_clearPipeline = SDL_CreateGPUGraphicsPipeline(s_gpuDevice, &pci);
        if (!s_clearPipeline) {
            rainfall::logging::error("sdl", "failed to create EFB clear pipeline: %s", SDL_GetError());
        }

        SDL_GPUColorTargetDescription mrt[2] = {};
        mrt[0] = ctd;
        mrt[1].format = SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT;
        mrt[1].blend_state.enable_color_write_mask = true;
        mrt[1].blend_state.color_write_mask = 0;
        pci.target_info.num_color_targets = 2;
        pci.target_info.color_target_descriptions = mrt;
        s_clearPipelineMRT = SDL_CreateGPUGraphicsPipeline(s_gpuDevice, &pci);
        if (!s_clearPipelineMRT) {
            rainfall::logging::error("sdl", "failed to create EFB clear MRT pipeline: %s", SDL_GetError());
        }
    } else {
        rainfall::logging::error("sdl", "failed to compile EFB clear shaders");
    }
}

static void shutdownClearPipeline() {
    if (!s_gpuDevice) return;
    if (s_clearPipeline) {
        SDL_ReleaseGPUGraphicsPipeline(s_gpuDevice, s_clearPipeline);
        s_clearPipeline = nullptr;
    }
    if (s_clearPipelineMRT) {
        SDL_ReleaseGPUGraphicsPipeline(s_gpuDevice, s_clearPipelineMRT);
        s_clearPipelineMRT = nullptr;
    }
    if (s_clearVS) {
        SDL_ReleaseGPUShader(s_gpuDevice, s_clearVS);
        s_clearVS = nullptr;
    }
    if (s_clearFS) {
        SDL_ReleaseGPUShader(s_gpuDevice, s_clearFS);
        s_clearFS = nullptr;
    }
    if (s_fullscreenVtxBuffer) {
        SDL_ReleaseGPUBuffer(s_gpuDevice, s_fullscreenVtxBuffer);
        s_fullscreenVtxBuffer = nullptr;
    }
}
} // namespace rainfall::sdlgpu


namespace rainfall::sdlgpu {
static SDL_GPUTexture* s_offscreenColorSlots[rainfall::gpu::kFrameQueueDepth] = {};
static Uint32 s_offscreenWidth = 0;
static Uint32 s_offscreenHeight = 0;

static SDL_GPUBuffer* s_vertexBufferSlots[rainfall::gpu::kFrameQueueDepth] = {};
static SDL_GPUBuffer* s_indexBufferSlots[rainfall::gpu::kFrameQueueDepth] = {};
static SDL_GPUTransferBuffer* s_transferBufferSlots[rainfall::gpu::kFrameQueueDepth] = {};
static SDL_GPUTransferBuffer* s_indexTransferSlots[rainfall::gpu::kFrameQueueDepth] = {};
static SDL_GPUBuffer* s_vertexBuffer = nullptr;
static SDL_GPUTransferBuffer* s_transferBuffer = nullptr;
static u32 s_vertexBufferSize = 0;
static SDL_GPUBuffer* s_indexBuffer = nullptr;
static SDL_GPUTransferBuffer* s_indexTransferBuffer = nullptr;
static u32 s_indexBufferSize = 0;

static constexpr u32 RF_SDL_PERSISTENT_VERTEX_PAGE_SIZE = 16u * 1024u * 1024u;
static constexpr u32 RF_SDL_MAX_PERSISTENT_VERTEX_PAGES = 4u;
} // namespace rainfall::sdlgpu


namespace rainfall::sdlgpu {
struct VertexPage {
    SDL_GPUBuffer* buffer = nullptr;
    SDL_GPUTransferBuffer* transfer = nullptr;
    u32 capacity = 0;
    u32 writeOffset = 0;
    u32 uploadedOffset = 0;
    std::vector<u8, rainfall::HostAllocator<u8> > shadow;
};
} // namespace rainfall::sdlgpu

namespace rainfall::sdlgpu {
struct RetiredVertexPage {
    rainfall::sdlgpu::VertexPage page;
    u32 generation = 0;
    u32 index = 0;
    u64 retiredFrame = 0;
};
} // namespace rainfall::sdlgpu

namespace rainfall::sdlgpu {
static constexpr u64 RF_SDL_RETIRED_VERTEX_PAGE_FRAMES = 4u;

static rainfall::gpu::PersistentVertexPool<rainfall::sdlgpu::VertexPage, RF_SDL_MAX_PERSISTENT_VERTEX_PAGES> s_vertexPool;
static std::vector<rainfall::sdlgpu::RetiredVertexPage> s_retiredVertexPages;
} // namespace rainfall::sdlgpu

namespace rainfall::sdlgpu {

static SDL_GPUCommandBuffer* s_cmdBuf = nullptr;
static SDL_GPUTexture* s_swapchainTexture = nullptr;

#if defined(__APPLE__)
} // namespace rainfall::sdlgpu

#include "rainfall/render/sdl/metalfx.h"
namespace rainfall::sdlgpu {

#endif
} // namespace rainfall::sdlgpu


namespace rainfall {
enum class UpscaleType {
    None = 0,
    Metalfx,
};
} // namespace rainfall

namespace rainfall::sdlgpu {
static rainfall::UpscaleType s_upscaleType = rainfall::UpscaleType::None;
static bool s_upscaleEnabled = false;
static bool s_upscaleTemporal = false;
static SDL_GPUTexture* s_velocityTextureSlots[rainfall::gpu::kFrameQueueDepth] = {};

static SDL_GPUTransferBuffer* s_depthDownloadBuffer[rainfall::gpu::kPeekzDlSlots] = {};
static float* s_cpuDepthBuffer = nullptr;
static Uint32 s_peekZWidth = 0;
static Uint32 s_peekZHeight = 0;
static SDL_GPUFence* s_depthFence[rainfall::gpu::kPeekzDlSlots] = {};
static std::mutex s_depthDownloadMutex;
static SDL_GPUFence* s_prevFrameFence = nullptr;
static rainfall::gpu::PeekzRing s_peekZRing = {};

static int peekZAcquireDlSlot() {
    const int slot = rainfall::gpu::peekzRingAcquire(s_peekZRing);
    return slot >= 0 && s_depthDownloadBuffer[slot] ? slot : -1;
}

static SDL_GPUTransferBuffer* s_screenshotBuffer = nullptr;
static Uint32 s_screenshotBufferSize = 0;
static Uint32 s_screenshotWidth = 0;
static Uint32 s_screenshotHeight = 0;
static bool s_screenshotRequested = false;
static bool s_screenshotPending = false;
static SDL_GPUFence* s_screenshotFence = nullptr;
static rainfall::ScreenshotCallback s_screenshotCallback = nullptr;
static void* s_screenshotUser = nullptr;
static std::mutex s_screenshotMutex;

// EFB copy readback (rainfall::render::requestEfbCopyReadback): one in flight at a time, queued
// after the frame that made the copy and delivered from rendererBeginFrame once its fence passes.
static SDL_GPUTransferBuffer* s_readbackBuffer = nullptr;
static Uint32 s_readbackBufferSize = 0;
static Uint32 s_readbackWidth = 0;
static Uint32 s_readbackHeight = 0;
static SDL_GPUFence* s_readbackFence = nullptr;
static std::mutex s_readbackMutex;

static rainfall::gpu::FrameTripleBuffer s_frameQueue = {};
static bool s_pipelinesReady = false;
static rainfall::gpu::ThreadedSubmissionState s_threadedState = {};
static std::thread s_renderThread = {};
static thread_local bool s_rfIsRenderThread = false;
} // namespace rainfall::sdlgpu


namespace rainfall::gpu {
bool isOnRenderThread() {
    return rainfall::sdlgpu::s_rfIsRenderThread;
}

bool isRenderThreadReady() {
    return rainfall::sdlgpu::s_threadedState.renderThreadRunning;
}

void textureWakeRenderThread() {
    if (!rainfall::sdlgpu::s_threadedState.renderThreadRunning)
        return;
    { std::lock_guard<std::mutex> lock(rainfall::sdlgpu::s_threadedState.frameMutex); }
    rainfall::sdlgpu::s_threadedState.frameCv.notify_all();
}
} // namespace rainfall::gpu


namespace rainfall::sdlgpu {
struct SFRenderThreadGuard {
    ~SFRenderThreadGuard() {
        {
            std::lock_guard<std::mutex> lock(s_threadedState.frameMutex);
            s_threadedState.renderThreadStop = true;
        }
        s_threadedState.frameCv.notify_all();
        if (s_threadedState.renderThreadRunning && s_renderThread.joinable()) {
            s_renderThread.join();
        } else if (s_renderThread.joinable()) {
            s_renderThread.detach();
        }
        s_threadedState.renderThreadRunning = false;
        rainfall::renderthread::noteRenderThreadActive(false);
    }
};
static SFRenderThreadGuard s_renderThreadGuard;

static std::atomic<u32> s_lastDrawCount{0};
static std::atomic<u32> s_lastPreMergeCount{0};
static std::atomic<u32> s_lastVertexBytes{0};

static int s_gameW = 640;
static int s_gameH = 456;

static void recalculateViewport(int windowWidth, int windowHeight) {
    rainfall::renderer::helpers::applyLetterbox(
        windowWidth, windowHeight, s_gameAspectRatio.load(std::memory_order_relaxed), &s_viewport);
}

static void createDepthTexture(Uint32 w, Uint32 h);
static void createOffscreenColor(Uint32 w, Uint32 h);
} // namespace rainfall::sdlgpu


namespace rainfall::sdlgpu {
static void applyRenderScaleNow(float scale) {
#if PLATFORM_ANDROID || PLATFORM_IOS
    if (scale < 0.25f) scale = 0.25f;
#else
    if (scale < 1.0f) scale = 1.0f;
#endif
    if (scale == s_renderScale) return;

    s_renderScale  = scale;
    s_renderWidth  = (int)(s_gameW * scale);
    s_renderHeight = (int)(s_gameH * scale);

    {
        gpu::DeviceScopeLock deviceLock;
        std::lock_guard<std::mutex> depthLock(s_depthDownloadMutex);
        SDL_GPUFence* waitList[rainfall::gpu::kPeekzDlSlots + 1] = {};
        u32 waitCount = 0;
        for (int i = 0; i < rainfall::gpu::kPeekzDlSlots; i++) {
            if (s_depthFence[i]) waitList[waitCount++] = s_depthFence[i];
        }
        if (s_prevFrameFence) waitList[waitCount++] = s_prevFrameFence;
        if (waitCount > 0) SDL_WaitForGPUFences(s_gpuDevice, true, waitList, waitCount);
        if (s_prevFrameFence) {
            SDL_ReleaseGPUFence(s_gpuDevice, s_prevFrameFence);
            s_prevFrameFence = nullptr;
        }
        for (int i = 0; i < rainfall::gpu::kPeekzDlSlots; i++) {
            if (s_depthFence[i]) {
                SDL_ReleaseGPUFence(s_gpuDevice, s_depthFence[i]);
                s_depthFence[i] = nullptr;
            }
        }
        rainfall::gpu::peekzRingReset(s_peekZRing);
    }

    createOffscreenColor(s_renderWidth, s_renderHeight);
#if RF_POST_PROCESSING
    rainfall::postprocess::sdl3OnResize((u32)s_renderWidth, (u32)s_renderHeight);
#endif

    createDepthTexture(s_renderWidth, s_renderHeight);
#if RF_POST_PROCESSING
    rainfall::postprocess::sdl3SetDepthTexture(s_depthTextureSlots[s_curSlot], s_depthIsSampleable);
#endif
    g_rfRenderState.renderWidth       = s_renderWidth;
    g_rfRenderState.renderHeight      = s_renderHeight;
    g_rfRenderState.cpuDepthBuffer    = s_cpuDepthBuffer;
    g_rfRenderState.peekZWidth        = s_peekZWidth;
    g_rfRenderState.peekZHeight       = s_peekZHeight;
    g_rfRenderState.depthIsSampleable = s_depthIsSampleable;
    g_rfRenderState.hasStencil        = s_hasStencil;

    rainfall::gpu::setWindowViewport(0, 0, s_renderWidth, s_renderHeight);
}

bool setVSync(void*, bool enabled) {
    gpu::DeviceScopeLock deviceLock;
    if (!s_gpuDevice) return false;
    SDL_Window* nativeWindow = static_cast<SDL_Window*>(rainfall::renderer::getWindow().getNativeHandle());
    SDL_GPUPresentMode mode;
    if (enabled) {
        mode = SDL_GPU_PRESENTMODE_VSYNC;
    } else {
        if (SDL_WindowSupportsGPUPresentMode(s_gpuDevice, nativeWindow, SDL_GPU_PRESENTMODE_IMMEDIATE)) {
            mode = SDL_GPU_PRESENTMODE_IMMEDIATE;
        } else {
            mode = SDL_GPU_PRESENTMODE_VSYNC;
        }
    }
    bool ok = SDL_SetGPUSwapchainParameters(
        s_gpuDevice,
        nativeWindow,
        SDL_GPU_SWAPCHAINCOMPOSITION_SDR,
        mode
    );
    if (!ok && mode != SDL_GPU_PRESENTMODE_VSYNC) {
        static bool s_presentModeWarned = false;
        if (!s_presentModeWarned) {
            rainfall::logging::warn("sdl", "Present mode %d rejected (%s), falling back to VSYNC",
                    (int)mode, SDL_GetError());
            s_presentModeWarned = true;
        }
        ok = SDL_SetGPUSwapchainParameters(
            s_gpuDevice,
            nativeWindow,
            SDL_GPU_SWAPCHAINCOMPOSITION_SDR,
            SDL_GPU_PRESENTMODE_VSYNC
        );
    }
    return ok;
}
} // namespace rainfall::sdlgpu


namespace rainfall::sdlgpu {
static void createDepthTexture(Uint32 w, Uint32 h) {
    rainfall::gpu::DeviceScopeLock lock;
    for (u32 slot = 0; slot < rainfall::gpu::kFrameQueueDepth; slot++) {
        if (s_depthTextureSlots[slot]) {
            SDL_ReleaseGPUTexture(s_gpuDevice, s_depthTextureSlots[slot]);
            s_depthTextureSlots[slot] = nullptr;
        }
    }
    s_sceneDepthSnapshotValid = false;
    if (s_sceneDepthSnapshot) {
        SDL_ReleaseGPUTexture(s_gpuDevice, s_sceneDepthSnapshot);
        s_sceneDepthSnapshot = nullptr;
    }
    for (int i = 0; i < rainfall::gpu::kPeekzDlSlots; i++) {
        if (s_depthDownloadBuffer[i]) {
            SDL_ReleaseGPUTransferBuffer(s_gpuDevice, s_depthDownloadBuffer[i]);
            s_depthDownloadBuffer[i] = nullptr;
        }
        if (s_depthFence[i]) {
            SDL_ReleaseGPUFence(s_gpuDevice, s_depthFence[i]);
            s_depthFence[i] = nullptr;
        }
    }
    rainfall::gpu::peekzRingReset(s_peekZRing);
    if (s_cpuDepthBuffer) {
        free(s_cpuDepthBuffer);
        s_cpuDepthBuffer = nullptr;
    }

    Uint32 depthSamplerUsage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;

    SDL_GPUTextureFormat depthFmt = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    s_hasStencil = false;
    s_depthIsSampleable = false;

    const bool forceSampleableDepth = s_upscaleEnabled;

    if (SDL_GPUTextureSupportsFormat(s_gpuDevice, depthFmt, SDL_GPU_TEXTURETYPE_2D, depthSamplerUsage)) {
        s_depthIsSampleable = true;
    } else if (!forceSampleableDepth &&
               SDL_GPUTextureSupportsFormat(s_gpuDevice, depthFmt, SDL_GPU_TEXTURETYPE_2D,
                                            SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET)) {
        s_depthIsSampleable = false;
    } else if (!forceSampleableDepth) {
        depthFmt = SDL_GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT;
        s_hasStencil = true;
        if (!SDL_GPUTextureSupportsFormat(s_gpuDevice, depthFmt, SDL_GPU_TEXTURETYPE_2D,
                                          SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET)) {
            depthFmt = SDL_GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT;
            if (!SDL_GPUTextureSupportsFormat(s_gpuDevice, depthFmt, SDL_GPU_TEXTURETYPE_2D,
                                              SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET)) {
                depthFmt = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
                s_hasStencil = false;
            }
        }
    } else {
        rainfall::logging::warn("sdl", "MetalFX: sampleable D32 depth unavailable, temporal may fall back to spatial");
    }

    SDL_GPUTextureCreateInfo ci = {};
    ci.type = SDL_GPU_TEXTURETYPE_2D;
    ci.format = depthFmt;
    ci.width = w;
    ci.height = h;
    ci.layer_count_or_depth = 1;
    ci.num_levels = 1;
    ci.sample_count = SDL_GPU_SAMPLECOUNT_1;
    ci.usage = s_depthIsSampleable ? depthSamplerUsage : SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
    for (u32 slot = 0; slot < rainfall::gpu::kFrameQueueDepth; slot++) {
        s_depthTextureSlots[slot] = SDL_CreateGPUTexture(s_gpuDevice, &ci);
        if (!s_depthTextureSlots[slot]) {
            rainfall::logging::error("sdl", "Failed to create depth texture: %s", SDL_GetError());
        }
    }
    s_depthFormat = depthFmt;
    s_depthWidth = w;
    s_depthHeight = h;

    s_peekZWidth = w;
    s_peekZHeight = h;
    s_cpuDepthBuffer = (float*)calloc(rainfall::gpu::kPeekzMax, sizeof(float));
    for (Uint32 i = 0; i < rainfall::gpu::kPeekzMax; i++) {
        s_cpuDepthBuffer[i] = 1.0f;
    }
    rainfall::renderer::resetDepthCache();

    if (depthFmt == SDL_GPU_TEXTUREFORMAT_D32_FLOAT) {
        SDL_GPUTransferBufferCreateInfo tbci = {};
        tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
        tbci.size = rainfall::gpu::kPeekzMax * sizeof(float);
        rainfall::gpu::peekzRingReset(s_peekZRing);
        for (int i = 0; i < rainfall::gpu::kPeekzDlSlots; i++) {
            s_depthDownloadBuffer[i] = SDL_CreateGPUTransferBuffer(s_gpuDevice, &tbci);
            s_depthFence[i] = nullptr;
        }
    }
}

static void createOffscreenColor(Uint32 w, Uint32 h) {
    rainfall::gpu::DeviceScopeLock lock;
    for (u32 slot = 0; slot < rainfall::gpu::kFrameQueueDepth; slot++) {
        if (s_offscreenColorSlots[slot]) {
            SDL_ReleaseGPUTexture(s_gpuDevice, s_offscreenColorSlots[slot]);
            s_offscreenColorSlots[slot] = nullptr;
        }
        if (s_velocityTextureSlots[slot]) {
            SDL_ReleaseGPUTexture(s_gpuDevice, s_velocityTextureSlots[slot]);
            s_velocityTextureSlots[slot] = nullptr;
        }
    }
    if (s_efbSavedColor) {
        SDL_ReleaseGPUTexture(s_gpuDevice, s_efbSavedColor);
        s_efbSavedColor = nullptr;
    }
    if (s_efbSavedVelocity) {
        SDL_ReleaseGPUTexture(s_gpuDevice, s_efbSavedVelocity);
        s_efbSavedVelocity = nullptr;
    }
    SDL_GPUTextureCreateInfo ci = {};
    ci.type = SDL_GPU_TEXTURETYPE_2D;
    ci.format = s_colorFormat;
    ci.width = w;
    ci.height = h;
    ci.layer_count_or_depth = 1;
    ci.num_levels = 1;
    ci.sample_count = SDL_GPU_SAMPLECOUNT_1;
    ci.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    for (u32 slot = 0; slot < rainfall::gpu::kFrameQueueDepth; slot++) {
        s_offscreenColorSlots[slot] = SDL_CreateGPUTexture(s_gpuDevice, &ci);
        if (!s_offscreenColorSlots[slot]) {
            rainfall::logging::error("sdl", "Failed to create offscreen color texture: %s", SDL_GetError());
        }
    }
    if (s_upscaleTemporal) {
        SDL_GPUTextureCreateInfo vci = ci;
        vci.format = SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT;
        for (u32 slot = 0; slot < rainfall::gpu::kFrameQueueDepth; slot++) {
            s_velocityTextureSlots[slot] = SDL_CreateGPUTexture(s_gpuDevice, &vci);
            if (!s_velocityTextureSlots[slot]) {
                rainfall::logging::error("sdl", "Failed to create velocity texture: %s", SDL_GetError());
            }
        }
    }
    s_offscreenWidth = w;
    s_offscreenHeight = h;
}

static void ensureEfbSavedColorTextures() {
    if (s_efbSavedColor || s_offscreenWidth == 0 || s_offscreenHeight == 0) return;
    rainfall::gpu::DeviceScopeLock lock;
    SDL_GPUTextureCreateInfo ci = {};
    ci.type = SDL_GPU_TEXTURETYPE_2D;
    ci.format = s_colorFormat;
    ci.width = s_offscreenWidth;
    ci.height = s_offscreenHeight;
    ci.layer_count_or_depth = 1;
    ci.num_levels = 1;
    ci.sample_count = SDL_GPU_SAMPLECOUNT_1;
    ci.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    s_efbSavedColor = SDL_CreateGPUTexture(s_gpuDevice, &ci);
    if (s_upscaleTemporal) {
        ci.format = SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT;
        s_efbSavedVelocity = SDL_CreateGPUTexture(s_gpuDevice, &ci);
    }
}

static void blitFull(SDL_GPUTexture* src, SDL_GPUTexture* dst) {
    if (!src || !dst || s_offscreenWidth == 0 || s_offscreenHeight == 0) return;
    SDL_GPUBlitInfo blit = {};
    blit.source.texture = src;
    blit.source.w = s_offscreenWidth;
    blit.source.h = s_offscreenHeight;
    blit.destination.texture = dst;
    blit.destination.w = s_offscreenWidth;
    blit.destination.h = s_offscreenHeight;
    blit.load_op = SDL_GPU_LOADOP_DONT_CARE;
    blit.filter = SDL_GPU_FILTER_NEAREST;
    SDL_BlitGPUTexture(s_cmdBuf, &blit);
}

static void efbColorSnapshot(bool save, SDL_GPUTexture* renderTarget) {
    SDL_GPUTexture* velocity = (s_upscaleTemporal && s_velocityTextureSlots[s_curSlot])
                                   ? s_velocityTextureSlots[s_curSlot]
                                   : nullptr;
    SDL_PushGPUDebugGroup(s_cmdBuf, save ? "efb-save-color" : "efb-restore-color");
    if (save) {
        ensureEfbSavedColorTextures();
        blitFull(renderTarget, s_efbSavedColor);
        if (velocity) blitFull(velocity, s_efbSavedVelocity);
    } else {
        blitFull(s_efbSavedColor, renderTarget);
        if (velocity) blitFull(s_efbSavedVelocity, velocity);
    }
    SDL_PopGPUDebugGroup(s_cmdBuf);
}
} // namespace rainfall::sdlgpu


bool rainfall::sdlgpu::supportsDepthAwareRefraction() {
    return s_depthIsSampleable && s_sceneDepthSnapshotPipeline != nullptr;
}

namespace rainfall::sdlgpu {
static void snapshotFrameClearColor(rainfall::gpu::FrameData* frameData) {
    rainfall::renderer::helpers::snapshotFrameClearColor(frameData, s_getClearColor);
}
} // namespace rainfall::sdlgpu

namespace rainfall::sdlgpu {
static void primeFrameEFBTextures(const gpu::FrameData* frameData) {
    if (!s_gpuDevice) return;
    rainfall::renderer::helpers::forEachEfbDest(frameData, [](const gpu::EFBCopyCmd& efb) {
        rainfall::gpu::efbGetOrCreateTexture(s_gpuDevice, efb.destPtr, efb.dstW, efb.dstH, efb.isDepth);
        rainfall::gpu::efbNoteIsCtf(efb.destPtr, efb.isCtf);
    });
}

static void resolvePendingDepthDownload() {
    gpu::DeviceScopeLock lock;
    if (!s_cpuDepthBuffer) return;

    for (;;) {
        SDL_GPUFence* fence = nullptr;
        SDL_GPUTransferBuffer* dlBuf = nullptr;
        u32 sparseCount = 0;
        s16 px[rainfall::gpu::kPeekzMax] = {0};
        s16 py[rainfall::gpu::kPeekzMax] = {0};
        int slot = -1;
        {
            std::lock_guard<std::mutex> guard(s_depthDownloadMutex);
            if (s_peekZRing.inFlight == 0) return;
            slot = s_peekZRing.read;
            if (!s_depthFence[slot] || !s_depthDownloadBuffer[slot]) {
                rainfall::gpu::peekzRingPop(s_peekZRing);
                continue;
            }
            if (!SDL_QueryGPUFence(s_gpuDevice, s_depthFence[slot])) return;
            fence = s_depthFence[slot];
            s_depthFence[slot] = nullptr;
            dlBuf = s_depthDownloadBuffer[slot];
            sparseCount = s_peekZRing.count[slot];
            if (sparseCount > rainfall::gpu::kPeekzMax) sparseCount = rainfall::gpu::kPeekzMax;
            memcpy(px, s_peekZRing.px[slot], sparseCount * sizeof(px[0]));
            memcpy(py, s_peekZRing.py[slot], sparseCount * sizeof(py[0]));
        }
        SDL_WaitForGPUFences(s_gpuDevice, true, &fence, 1);
        SDL_ReleaseGPUFence(s_gpuDevice, fence);
        void* mapped = SDL_MapGPUTransferBuffer(s_gpuDevice, dlBuf, false);
        if (mapped) {
            const float* reversed = static_cast<const float*>(mapped);
            float depth[rainfall::gpu::kPeekzMax];
            for (u32 i = 0; i < sparseCount; i++) depth[i] = 1.0f - reversed[i];
            rainfall::renderer::publishDepthSamples(sparseCount, px, py, depth);
            memcpy(s_cpuDepthBuffer, depth, sparseCount * sizeof(float));
            SDL_UnmapGPUTransferBuffer(s_gpuDevice, dlBuf);
        }
        std::lock_guard<std::mutex> guard(s_depthDownloadMutex);
        rainfall::gpu::peekzRingPop(s_peekZRing);
    }
}

static bool acquireSwapchainForPresent() {
    if (!s_cmdBuf) return false;
    Uint32 swW = 0, swH = 0;
    RF_ZONE_NAMED("AcquireSwapchain");
    if (!SDL_WaitAndAcquireGPUSwapchainTexture(s_cmdBuf,
            static_cast<SDL_Window*>(s_window->getNativeHandle()),
            &s_swapchainTexture, &swW, &swH)) {
        static u64 s_lastAcquireErrorMs = 0;
        const u64 nowMs = rainfall::platform::getTicks();
        if (nowMs - s_lastAcquireErrorMs > 1000) {
            s_lastAcquireErrorMs = nowMs;
            rainfall::logging::error("sdl", "Failed to acquire swapchain texture: %s", SDL_GetError());
        }
        SDL_CancelGPUCommandBuffer(s_cmdBuf);
        s_cmdBuf = nullptr;
#if PLATFORM_ANDROID
        {
            SDL_Window* win = static_cast<SDL_Window*>(s_window->getNativeHandle());
            if (win) {
                SDL_WaitForGPUIdle(s_gpuDevice);
                SDL_ReleaseWindowFromGPUDevice(s_gpuDevice, win);
                if (!SDL_ClaimWindowForGPUDevice(s_gpuDevice, win))
                    rainfall::logging::error("sdl", "Swapchain reclaim failed: %s", SDL_GetError());
                else
                    rainfall::logging::warn("sdl", "Swapchain reclaimed after surface loss");
            }
        }
#endif
        return false;
    }

    if (!s_swapchainTexture) {
        SDL_CancelGPUCommandBuffer(s_cmdBuf);
        s_cmdBuf = nullptr;
        return false;
    }

    s_windowWidth = (int)swW;
    s_windowHeight = (int)swH;
    recalculateViewport((int)swW, (int)swH);
    return true;
}

static void submitAndReacquire() {
    gpu::DeviceScopeLock lock;
    RF_ZONE_NAMED("SubmitSplit");
    SDL_SubmitGPUCommandBuffer(s_cmdBuf);
    s_cmdBuf = SDL_AcquireGPUCommandBuffer(s_gpuDevice);
}

static bool acquireFrameCommandBuffer() {
    {
        gpu::DeviceScopeLock lock;
        s_cmdBuf = SDL_AcquireGPUCommandBuffer(s_gpuDevice);
    }
    if (!s_cmdBuf) {
        rainfall::logging::error("sdl", "Failed to acquire command buffer: %s", SDL_GetError());
        return false;
    }
    if (!s_offscreenColorSlots[s_curSlot]) {
        if (!rainfall::sdlgpu::acquireSwapchainForPresent())
            return false;
    }
    return true;
}

static void clearSwapchainToBlack() {
    if (!s_cmdBuf || !s_swapchainTexture) return;

    SDL_GPUColorTargetInfo clearTarget = {};
    clearTarget.texture = s_swapchainTexture;
    clearTarget.clear_color.r = 0.0f;
    clearTarget.clear_color.g = 0.0f;
    clearTarget.clear_color.b = 0.0f;
    clearTarget.clear_color.a = 1.0f;
    clearTarget.load_op = SDL_GPU_LOADOP_CLEAR;
    clearTarget.store_op = SDL_GPU_STOREOP_STORE;

    SDL_GPURenderPass* clearPass = SDL_BeginGPURenderPass(s_cmdBuf, &clearTarget, 1, nullptr);
    if (clearPass) {
        SDL_EndGPURenderPass(clearPass);
    }
}

static void uploadVertexPage(VertexPage& page, SDL_GPUCommandBuffer* cmdBuf, SDL_GPUCopyPass*& copyPass) {
    if (page.uploadedOffset >= page.writeOffset) return;

    if (!page.buffer) {
        SDL_GPUBufferCreateInfo vbCI = {};
        vbCI.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
        vbCI.size = page.capacity;
        page.buffer = SDL_CreateGPUBuffer(s_gpuDevice, &vbCI);
    }
    if (!page.transfer) {
        SDL_GPUTransferBufferCreateInfo tbCI = {};
        tbCI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
        tbCI.size = page.capacity;
        page.transfer = SDL_CreateGPUTransferBuffer(s_gpuDevice, &tbCI);
    }
    if (!page.buffer || !page.transfer) return;

    const u32 uploadOffset = page.uploadedOffset;
    const u32 uploadSize = page.writeOffset - uploadOffset;

    void* mapped = SDL_MapGPUTransferBuffer(s_gpuDevice, page.transfer, true);
    if (!mapped) return;
    memcpy((u8*)mapped + uploadOffset, page.shadow.data() + uploadOffset, uploadSize);
    SDL_UnmapGPUTransferBuffer(s_gpuDevice, page.transfer);

    if (!copyPass) {
        copyPass = SDL_BeginGPUCopyPass(cmdBuf);
        if (!copyPass) return;
    }

    SDL_GPUTransferBufferLocation src = {};
    src.transfer_buffer = page.transfer;
    src.offset = uploadOffset;
    SDL_GPUBufferRegion dst = {};
    dst.buffer = page.buffer;
    dst.offset = uploadOffset;
    dst.size = uploadSize;
    SDL_UploadToGPUBuffer(copyPass, &src, &dst, false);
    page.uploadedOffset = page.writeOffset;
}

static void releaseVertexPage(VertexPage& page) {
    if (page.buffer) SDL_ReleaseGPUBuffer(s_gpuDevice, page.buffer);
    if (page.transfer) SDL_ReleaseGPUTransferBuffer(s_gpuDevice, page.transfer);
    page = {};
}

static void flushPersistentVertexUploads(SDL_GPUCommandBuffer* cmdBuf) {
    if (!cmdBuf || !s_gpuDevice) return;

    std::lock_guard<std::mutex> lock(s_vertexPool.mutex);
    const u32 pageCount = s_vertexPool.count.load(std::memory_order_relaxed);
    SDL_GPUCopyPass* copyPass = nullptr;

    for (RetiredVertexPage& retired : s_retiredVertexPages) {
        rainfall::sdlgpu::uploadVertexPage(retired.page, cmdBuf, copyPass);
    }
    for (u32 i = 0; i < pageCount; i++) {
        rainfall::sdlgpu::uploadVertexPage(s_vertexPool.pages[i], cmdBuf, copyPass);
    }

    if (copyPass) {
        SDL_EndGPUCopyPass(copyPass);
    }

    s_vertexPool.frame++;
    for (auto it = s_retiredVertexPages.begin(); it != s_retiredVertexPages.end();) {
        if (it->retiredFrame + RF_SDL_RETIRED_VERTEX_PAGE_FRAMES < s_vertexPool.frame) {
            rainfall::sdlgpu::releaseVertexPage(it->page);
            it = s_retiredVertexPages.erase(it);
        } else {
            ++it;
        }
    }
}

static void shutdownPersistentVertices() {
    std::lock_guard<std::mutex> lock(s_vertexPool.mutex);
    const u32 pageCount = s_vertexPool.count.load(std::memory_order_relaxed);
    for (u32 i = 0; i < pageCount; i++) {
        VertexPage& page = s_vertexPool.pages[i];
        if (page.buffer) SDL_ReleaseGPUBuffer(s_gpuDevice, page.buffer);
        if (page.transfer) SDL_ReleaseGPUTransferBuffer(s_gpuDevice, page.transfer);
        page = {};
    }
    s_vertexPool.count.store(0, std::memory_order_release);
    for (RetiredVertexPage& retired : s_retiredVertexPages) {
        rainfall::sdlgpu::releaseVertexPage(retired.page);
    }
    s_retiredVertexPages.clear();
}

static void reclaimPersistentVertexPagesLocked();

void resetPersistentVertices(void*) {
    std::lock_guard<std::mutex> lock(s_vertexPool.mutex);
    rainfall::sdlgpu::reclaimPersistentVertexPagesLocked();
}

SDL_GPUBuffer* resolveVertexBufferHandle(u64 vertexBufferHandle,
                                                            SDL_GPUBuffer* transientBuffer) {
    if (vertexBufferHandle == 0) return transientBuffer;
    const u32 pageIndex = (u32)(vertexBufferHandle & 0xFFFFFFFFu) - 1u;
    const u32 generation = (u32)(vertexBufferHandle >> 32);
    if (generation == s_vertexPool.generation.load(std::memory_order_acquire)) {
        const u32 pageCount = s_vertexPool.count.load(std::memory_order_acquire);
        if (pageIndex < pageCount) return s_vertexPool.pages[pageIndex].buffer;
    }
    std::lock_guard<std::mutex> lock(s_vertexPool.mutex);
    for (RetiredVertexPage& retired : s_retiredVertexPages) {
        if (retired.generation == generation && retired.index == pageIndex) return retired.page.buffer;
    }
    if (generation == s_vertexPool.generation.load(std::memory_order_relaxed) &&
        pageIndex < s_vertexPool.count.load(std::memory_order_relaxed)) {
        return s_vertexPool.pages[pageIndex].buffer;
    }
    return nullptr;
}

static void queueEfbReadback(const gpu::FrameData* frameData) {
    if (!frameData->readbackDest) return;
    {
        std::lock_guard<std::mutex> lock(s_readbackMutex);
        if (s_readbackFence) return;  // previous one still in flight: skip this frame's
    }
    gpu::DeviceScopeLock deviceLock;
    SDL_GPUTexture* tex = rainfall::gpu::efbLookupTexture(frameData->readbackDest, frameData->readbackW,
                                                          frameData->readbackH);
    u16 tw = 0, th = 0;
    rainfall::gpu::efbGetTextureSize(frameData->readbackDest, &tw, &th);
    const Uint32 needed = (Uint32)tw * (Uint32)th * 4;
    if (!tex || needed == 0) return;
    if (!s_readbackBuffer || s_readbackBufferSize != needed) {
        if (s_readbackBuffer) SDL_ReleaseGPUTransferBuffer(s_gpuDevice, s_readbackBuffer);
        SDL_GPUTransferBufferCreateInfo tbci = {};
        tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
        tbci.size = needed;
        s_readbackBuffer = SDL_CreateGPUTransferBuffer(s_gpuDevice, &tbci);
        s_readbackBufferSize = s_readbackBuffer ? needed : 0;
        if (!s_readbackBuffer) return;
    }
    SDL_GPUCommandBuffer* cmdBuf = SDL_AcquireGPUCommandBuffer(s_gpuDevice);
    if (!cmdBuf) return;
    SDL_GPUCopyPass* copyPass = SDL_BeginGPUCopyPass(cmdBuf);
    if (!copyPass) {
        SDL_SubmitGPUCommandBuffer(cmdBuf);
        return;
    }
    SDL_GPUTextureRegion srcRegion = {};
    srcRegion.texture = tex;
    srcRegion.w = tw;
    srcRegion.h = th;
    srcRegion.d = 1;
    SDL_GPUTextureTransferInfo dstInfo = {};
    dstInfo.transfer_buffer = s_readbackBuffer;
    dstInfo.pixels_per_row = tw;
    dstInfo.rows_per_layer = th;
    SDL_DownloadFromGPUTexture(copyPass, &srcRegion, &dstInfo);
    SDL_EndGPUCopyPass(copyPass);
    SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmdBuf);
    std::lock_guard<std::mutex> lock(s_readbackMutex);
    s_readbackFence = fence;
    s_readbackWidth = tw;
    s_readbackHeight = th;
}

static void deliverEfbReadback() {
    SDL_GPUFence* fence = nullptr;
    Uint32 w = 0, h = 0;
    {
        std::lock_guard<std::mutex> lock(s_readbackMutex);
        if (!s_readbackFence) return;
        {
            gpu::DeviceScopeLock deviceLock;
            if (!SDL_QueryGPUFence(s_gpuDevice, s_readbackFence)) return;
        }
        fence = s_readbackFence;
        w = s_readbackWidth;
        h = s_readbackHeight;
    }
    std::vector<unsigned char> pixels;
    {
        gpu::DeviceScopeLock deviceLock;
        void* mapped = s_readbackBuffer ? SDL_MapGPUTransferBuffer(s_gpuDevice, s_readbackBuffer, false) : nullptr;
        if (mapped) {
            const size_t byteCount = (size_t)w * h * 4;
            pixels.assign((const unsigned char*)mapped, (const unsigned char*)mapped + byteCount);
            SDL_UnmapGPUTransferBuffer(s_gpuDevice, s_readbackBuffer);
            if (s_colorFormat == SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM ||
                s_colorFormat == SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB) {
                for (size_t i = 0; i < byteCount; i += 4) std::swap(pixels[i], pixels[i + 2]);
            }
        }
        SDL_ReleaseGPUFence(s_gpuDevice, fence);
    }
    {
        std::lock_guard<std::mutex> lock(s_readbackMutex);
        s_readbackFence = nullptr;
    }
    if (!pixels.empty()) rainfall::renderer::deliverEfbReadback(pixels.data(), (int)w, (int)h);
}

static void queueScreenshotDownload() {
    Uint32 w = s_offscreenWidth;
    Uint32 h = s_offscreenHeight;
    Uint32 needed = w * h * 4;
    if (!s_offscreenColorSlots[s_curSlot] || needed == 0) {
        std::lock_guard<std::mutex> lock(s_screenshotMutex);
        s_screenshotRequested = false;
        s_screenshotCallback = nullptr;
        s_screenshotUser = nullptr;
        return;
    }

    gpu::DeviceScopeLock deviceLock;
    if (!s_screenshotBuffer || s_screenshotBufferSize != needed) {
        if (s_screenshotBuffer) {
            SDL_ReleaseGPUTransferBuffer(s_gpuDevice, s_screenshotBuffer);
            s_screenshotBuffer = nullptr;
            s_screenshotBufferSize = 0;
        }
        SDL_GPUTransferBufferCreateInfo tbci = {};
        tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
        tbci.size = needed;
        s_screenshotBuffer = SDL_CreateGPUTransferBuffer(s_gpuDevice, &tbci);
        if (s_screenshotBuffer) {
            s_screenshotBufferSize = needed;
        }
    }

    SDL_GPUFence* fence = nullptr;
    if (s_screenshotBuffer) {
        SDL_GPUCommandBuffer* cmdBuf = SDL_AcquireGPUCommandBuffer(s_gpuDevice);
        if (cmdBuf) {
            SDL_GPUCopyPass* copyPass = SDL_BeginGPUCopyPass(cmdBuf);
            if (copyPass) {
                SDL_GPUTextureRegion srcRegion = {};
                srcRegion.texture = s_offscreenColorSlots[s_curSlot];
                srcRegion.w = w;
                srcRegion.h = h;
                srcRegion.d = 1;

                SDL_GPUTextureTransferInfo dstInfo = {};
                dstInfo.transfer_buffer = s_screenshotBuffer;
                dstInfo.offset = 0;
                dstInfo.pixels_per_row = w;
                dstInfo.rows_per_layer = h;

                SDL_DownloadFromGPUTexture(copyPass, &srcRegion, &dstInfo);
                SDL_EndGPUCopyPass(copyPass);
                fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmdBuf);
            } else {
                SDL_SubmitGPUCommandBuffer(cmdBuf);
            }
        }
    }

    std::lock_guard<std::mutex> lock(s_screenshotMutex);
    s_screenshotRequested = false;
    if (fence) {
        s_screenshotFence = fence;
        s_screenshotWidth = w;
        s_screenshotHeight = h;
        s_screenshotPending = true;
    } else {
        s_screenshotCallback = nullptr;
        s_screenshotUser = nullptr;
    }
}

static u32 fillSceneColorTargets(SDL_GPUColorTargetInfo out[2],
                                         SDL_GPUTexture* color,
                                         bool needsClear,
                                         float clearR, float clearG, float clearB, float clearA) {
    out[0] = {};
    out[0].texture = color;
    if (needsClear) {
        out[0].clear_color.r = clearR;
        out[0].clear_color.g = clearG;
        out[0].clear_color.b = clearB;
        out[0].clear_color.a = clearA;
        out[0].load_op = SDL_GPU_LOADOP_CLEAR;
    } else {
        out[0].load_op = SDL_GPU_LOADOP_LOAD;
    }
    out[0].store_op = SDL_GPU_STOREOP_STORE;

    u32 count = 1;
    if (s_upscaleTemporal && s_velocityTextureSlots[s_curSlot]) {
        out[1] = {};
        out[1].texture = s_velocityTextureSlots[s_curSlot];
        out[1].clear_color.r = 0.0f;
        out[1].clear_color.g = 0.0f;
        out[1].clear_color.b = 0.0f;
        out[1].clear_color.a = 0.0f;
        out[1].load_op = needsClear ? SDL_GPU_LOADOP_CLEAR : SDL_GPU_LOADOP_LOAD;
        out[1].store_op = SDL_GPU_STOREOP_STORE;
        count = 2;
    }
    return count;
}

static bool presentOffscreen(bool mirror, bool viBlack) {
    if (!s_swapchainTexture && !rainfall::sdlgpu::acquireSwapchainForPresent())
        return false;
    if (viBlack) {
        rainfall::sdlgpu::clearSwapchainToBlack();
        return true;
    }
    SDL_GPUTexture* blitSrc = s_offscreenColorSlots[s_curSlot];
#if RF_POST_PROCESSING
    rainfall::postprocess::sdl3SetDepthTexture(s_depthTextureSlots[s_curSlot], s_depthIsSampleable);
    rainfall::postprocess::sdl3Execute(s_cmdBuf, s_offscreenColorSlots[s_curSlot],
                              (u32)s_renderWidth, (u32)s_renderHeight, &blitSrc);
#endif
    if (s_upscaleEnabled && !mirror &&
        s_renderWidth < s_viewport.width && s_renderHeight < s_viewport.height) {
        rainfall::sdlgpu::clearSwapchainToBlack();
#if defined(__APPLE__)
        if (s_upscaleType == UpscaleType::Metalfx &&
            rainfall::metalfx::upscale(s_gpuDevice, s_cmdBuf,
                              blitSrc,
                              (Uint32)s_renderWidth, (Uint32)s_renderHeight,
                              s_depthTextureSlots[s_curSlot],
                              s_upscaleTemporal ? s_velocityTextureSlots[s_curSlot] : nullptr,
                              s_swapchainTexture, (Uint32)s_viewport.x, (Uint32)s_viewport.y,
                              (Uint32)s_viewport.width, (Uint32)s_viewport.height)) {
            return true;
        }
#endif
    }
    SDL_GPUBlitInfo finalBlit = {};
    finalBlit.source.texture = blitSrc;
    finalBlit.source.w = s_renderWidth;
    finalBlit.source.h = s_renderHeight;
    finalBlit.destination.texture = s_swapchainTexture;
    finalBlit.destination.x = s_viewport.x;
    finalBlit.destination.y = s_viewport.y;
    finalBlit.destination.w = s_viewport.width;
    finalBlit.destination.h = s_viewport.height;
    finalBlit.filter = SDL_GPU_FILTER_LINEAR;
    finalBlit.flip_mode = mirror ? SDL_FLIP_HORIZONTAL : SDL_FLIP_NONE;
    finalBlit.load_op = SDL_GPU_LOADOP_CLEAR;
    finalBlit.clear_color.r = 0.0f;
    finalBlit.clear_color.g = 0.0f;
    finalBlit.clear_color.b = 0.0f;
    finalBlit.clear_color.a = 1.0f;
    SDL_PushGPUDebugGroup(s_cmdBuf, "final-blit");
    SDL_BlitGPUTexture(s_cmdBuf, &finalBlit);
    SDL_PopGPUDebugGroup(s_cmdBuf);
    return true;
}
} // namespace rainfall::sdlgpu


namespace rainfall::gpu {
struct FrameReleaseGuard {
    ~FrameReleaseGuard() {
        rainfall::gpu::DeviceScopeLock deviceLock;
        rainfall::texturecache::flushDeferred();
        rainfall::gpu::efbFlushDeferredDestroy();
        rainfall::gpu::textureFlushDeferredRelease();
        rainfall::deferred::flushDeferredReleases();
    }
};
} // namespace rainfall::gpu

namespace rainfall::sdlgpu {
static void processFrame(gpu::FrameData* frameData) {
    gpu::FrameReleaseGuard releaseGuard;
    {
        float pending = s_pendingRenderScale.exchange(-1.0f, std::memory_order_acq_rel);
        if (pending >= 0.0f) rainfall::sdlgpu::applyRenderScaleNow(pending);
    }
    RF_ZONE_NAMED("sdlgpu::processFrame");
    if (!frameData) return;
    s_curSlot = (u32)(frameData - s_frameQueue.frames) % gpu::kFrameQueueDepth;
    if (s_vertexBufferSlots[s_curSlot]) s_vertexBuffer = s_vertexBufferSlots[s_curSlot];
    if (s_indexBufferSlots[s_curSlot]) s_indexBuffer = s_indexBufferSlots[s_curSlot];
    if (s_transferBufferSlots[s_curSlot]) s_transferBuffer = s_transferBufferSlots[s_curSlot];
    if (s_indexTransferSlots[s_curSlot]) s_indexTransferBuffer = s_indexTransferSlots[s_curSlot];

    int vsync = s_pendingVSync.exchange(-1, std::memory_order_acquire);
    if (vsync >= 0) {
        rainfall::sdlgpu::setVSync(nullptr, vsync == 1);
    }

    if (!rainfall::sdlgpu::acquireFrameCommandBuffer()) return;

#if RAINFALL_DEV_MODE
    rainfall::dev::beginFrame();
    rainfall::dev::statsBeginFrame();
    rainfall::dev::captureBeginFrame();
#endif

    g_rfRenderState.lastPreMergeCount = s_lastPreMergeCount.load(std::memory_order_relaxed);
    g_rfRenderState.lastVertexBytes = s_lastVertexBytes.load(std::memory_order_relaxed);

    rainfall::gpu::textureFlushUploads();
    rainfall::sdlgpu::primeFrameEFBTextures(frameData);
    rainfall::gpu::prepareAllDrawCommands(frameData);
    rainfall::gpu::textureFlushUploads();
    g_rfRenderState.lastDrawCount = s_lastDrawCount.load(std::memory_order_relaxed);

    if (frameData->commandCount > 0 && frameData->cpuWriteOffset > 0 &&
        s_vertexBuffer && s_transferBuffer) {
        RF_ZONE_NAMED("VertexUpload");
        u32 uploadSize = frameData->cpuWriteOffset;
        if (uploadSize > s_vertexBufferSize) {
            g_rfOverflowStats.vertexUploadClamped++;
            RF_OVERFLOW_WARN("vertex upload clamped: cpuWriteOffset=%u > GPU vbuf=%u "
                             "(draws past clamp read stale geometry)",
                             frameData->cpuWriteOffset, s_vertexBufferSize);
            uploadSize = s_vertexBufferSize;
        }

        gpu::DeviceScopeLock deviceLock;
        void* mapped = SDL_MapGPUTransferBuffer(s_gpuDevice, s_transferBuffer, true);
        if (mapped) {
            memcpy(mapped, frameData->cpuBuffer, uploadSize);
            SDL_UnmapGPUTransferBuffer(s_gpuDevice, s_transferBuffer);

            SDL_GPUCopyPass* copyPass = SDL_BeginGPUCopyPass(s_cmdBuf);
            if (copyPass) {
                SDL_GPUTransferBufferLocation src = {};
                src.transfer_buffer = s_transferBuffer;
                src.offset = 0;
                SDL_GPUBufferRegion dst = {};
                dst.buffer = s_vertexBuffer;
                dst.offset = 0;
                dst.size = uploadSize;
                SDL_UploadToGPUBuffer(copyPass, &src, &dst, false);
                SDL_EndGPUCopyPass(copyPass);
            }
        }
    }
    if (frameData->commandCount > 0 && frameData->indexWriteOffset > 0 &&
        s_indexBuffer && s_indexTransferBuffer) {
        RF_ZONE_NAMED("IndexUpload");
        u32 uploadSize = frameData->indexWriteOffset;
        if (uploadSize > s_indexBufferSize) {
            g_rfOverflowStats.vertexUploadClamped++;
            RF_OVERFLOW_WARN("index upload clamped: indexWriteOffset=%u > GPU ibuf=%u",
                             frameData->indexWriteOffset, s_indexBufferSize);
            uploadSize = s_indexBufferSize;
        }

        gpu::DeviceScopeLock deviceLock;
        void* mapped = SDL_MapGPUTransferBuffer(s_gpuDevice, s_indexTransferBuffer, true);
        if (mapped) {
            memcpy(mapped, frameData->cpuIndexBuffer, uploadSize);
            SDL_UnmapGPUTransferBuffer(s_gpuDevice, s_indexTransferBuffer);

            SDL_GPUCopyPass* copyPass = SDL_BeginGPUCopyPass(s_cmdBuf);
            if (copyPass) {
                SDL_GPUTransferBufferLocation src = {};
                src.transfer_buffer = s_indexTransferBuffer;
                src.offset = 0;
                SDL_GPUBufferRegion dst = {};
                dst.buffer = s_indexBuffer;
                dst.offset = 0;
                dst.size = uploadSize;
                SDL_UploadToGPUBuffer(copyPass, &src, &dst, false);
                SDL_EndGPUCopyPass(copyPass);
            }
        }
    }
    rainfall::sdlgpu::flushPersistentVertexUploads(s_cmdBuf);

    rainfall::gpu::setWindowViewport(0, 0, s_renderWidth, s_renderHeight);

    SDL_GPUTexture* renderTarget = s_offscreenColorSlots[s_curSlot] ? s_offscreenColorSlots[s_curSlot] : s_swapchainTexture;
    bool hasEFBCopies = (frameData->efbCopyCount > 0 && s_offscreenColorSlots[s_curSlot]);

    if (hasEFBCopies && s_pipelinesReady) {
        bool midSubmitDone = false;

        const bool completed = rainfall::efb::runSplitPasses(
            frameData,
            [&](u32 cmdStart, u32 cmdEnd, bool firstPass, const gpu::EFBCopyCmd* pending) {
                const bool needsClear = firstPass || pending;
                float cr, cg, cb, ca;
                if (firstPass) {
                    cr = frameData->clearColor[0];
                    cg = frameData->clearColor[1];
                    cb = frameData->clearColor[2];
                    ca = frameData->clearColor[3];
                } else {
                    cr = cg = cb = ca = 0.0f;
                }
                SDL_GPUColorTargetInfo cts[2];
                u32 numCts = rainfall::sdlgpu::fillSceneColorTargets(cts, renderTarget, firstPass, cr, cg, cb, ca);

                SDL_GPUDepthStencilTargetInfo dt = {};
                dt.texture = s_depthTextureSlots[s_curSlot];
                dt.clear_depth = 0.0f;
                dt.load_op = needsClear ? SDL_GPU_LOADOP_CLEAR : SDL_GPU_LOADOP_LOAD;
                dt.store_op = SDL_GPU_STOREOP_STORE;
                if (s_hasStencil) {
                    dt.stencil_load_op = needsClear ? SDL_GPU_LOADOP_CLEAR : SDL_GPU_LOADOP_DONT_CARE;
                    dt.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
                }

                rainfall::efb::pokeZSDLPrepare(s_cmdBuf, needsClear, s_renderWidth, s_renderHeight,
                                     s_initParams.gameWidth, s_initParams.gameHeight);

                char segLabel[64];
                SDL_snprintf(segLabel, sizeof(segLabel), "seg %u-%u", cmdStart, cmdEnd);
                SDL_PushGPUDebugGroup(s_cmdBuf, segLabel);
                snapshotSceneDepth(s_cmdBuf, frameData, cmdStart, cmdEnd, needsClear);
                SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(s_cmdBuf, cts, numCts, &dt);
                if (rp) {
                    if (pending) {
                        rainfall::sdlgpu::efbClearRect(s_cmdBuf, rp, numCts, pending->srcX, pending->srcY,
                                             pending->srcW, pending->srcH, pending->clearR,
                                             pending->clearG, pending->clearB, pending->clearA);
                    }
                    rainfall::efb::pokeZSDLApply(s_cmdBuf, rp, numCts, s_renderWidth, s_renderHeight);
                    if (cmdStart < cmdEnd) {
                        RF_ZONE_NAMED("RenderPass:EFBSplit");
                        rainfall::gpu::flushDrawCommandRange(s_cmdBuf, rp, s_vertexBuffer, frameData, cmdStart, cmdEnd);
                    }
                    SDL_EndGPURenderPass(rp);
                }
                SDL_PopGPUDebugGroup(s_cmdBuf);
            },
            [&](const gpu::EFBCopyCmd& efb) {
                if (efb.kind != efb::kCopyKindTexture) {
                    efbColorSnapshot(efb.kind == efb::kCopyKindSaveColor, renderTarget);
                    return rainfall::efb::CopyOutcome::Skipped;
                }
                if (efb.isDepth && !s_onDepthEFBCopy) {
                    return rainfall::efb::CopyOutcome::Skipped;
                }

                SDL_GPUTexture* efbTex =
                    rainfall::gpu::efbGetOrCreateTexture(s_gpuDevice, efb.destPtr, efb.dstW, efb.dstH, efb.isDepth);
                if (efbTex) {
                    SDL_PushGPUDebugGroup(s_cmdBuf, efb.isDepth ? "efb-depth-copy" : "efb-blit");
                    if (efb.isDepth && s_onDepthEFBCopy) {
                        s_onDepthEFBCopy(s_cmdBuf, s_depthTextureSlots[s_curSlot], efbTex,
                                         efb.srcX, efb.srcY, efb.srcW, efb.srcH);
                        rainfall::gpu::efbMarkContent(efb.destPtr, 1);
                    } else if (!efb.isDepth) {
                        int gameW = s_initParams.gameWidth > 0 ? s_initParams.gameWidth : 640;
                        int gameH = s_initParams.gameHeight > 0 ? s_initParams.gameHeight : 480;
                        efb::ScaledSrcRect src = {};
                        rainfall::efb::copyScaleSrcRect(efb.srcX, efb.srcY, efb.srcW, efb.srcH, s_renderWidth,
                                              s_renderHeight, gameW, gameH, &src);
                        SDL_GPUBlitInfo blit = {};
                        blit.source.texture = renderTarget;
                        blit.source.x = (Uint32)src.x;
                        blit.source.y = (Uint32)src.yTop;
                        blit.source.w = (Uint32)src.w;
                        blit.source.h = (Uint32)src.h;
                        u16 efbCapW = 0, efbCapH = 0;
                        rainfall::gpu::efbGetCopyExtent(efb.dstW, efb.dstH, &efbCapW, &efbCapH);
                        blit.destination.texture = efbTex;
                        blit.destination.x = 0;
                        blit.destination.y = 0;
                        blit.destination.w = (Uint32)efbCapW;
                        blit.destination.h = (Uint32)efbCapH;
                        blit.filter = rainfall::efb::copyUseNearestFilter(efb.nearestFilter)
                                          ? SDL_GPU_FILTER_NEAREST
                                          : SDL_GPU_FILTER_LINEAR;
                        blit.load_op = SDL_GPU_LOADOP_DONT_CARE;
                        SDL_BlitGPUTexture(s_cmdBuf, &blit);
                        const int bloomRadius =
                            rainfall::efb::copyBloomBlurRadius(rainfall::renderer::isBloomBlurEnabled(), efb.isCtf, efb.dstW, efb.dstH, efbCapW);
                        if (bloomRadius > 0) {
                            rainfall::efb::bloomBlurSDL3(s_gpuDevice, s_cmdBuf, s_colorFormat, efbTex, efbCapW, efbCapH, bloomRadius);
                        }
                        rainfall::gpu::efbNoteIsCtf(efb.destPtr, efb.isCtf);
                        rainfall::gpu::efbMarkContent(efb.destPtr, 0);
                    }
                    SDL_PopGPUDebugGroup(s_cmdBuf);
                }
                return rainfall::efb::CopyOutcome::Handled;
            },
            [&]() {
                if (s_cmdBuf && !midSubmitDone) {
                    rainfall::sdlgpu::submitAndReacquire();
                    midSubmitDone = true;
                }
                return s_cmdBuf != nullptr;
            },
            [&](u32 cmdStart, const gpu::EFBCopyCmd* pending) {
                const bool needsClear = pending != nullptr;
                float cr = 0, cg = 0, cb = 0, ca = 0;
                SDL_GPUColorTargetInfo cts[2];
                u32 numCts = rainfall::sdlgpu::fillSceneColorTargets(cts, renderTarget, false, cr, cg, cb, ca);

                SDL_GPUDepthStencilTargetInfo dt = {};
                dt.texture = s_depthTextureSlots[s_curSlot];
                dt.clear_depth = 0.0f;
                dt.load_op = needsClear ? SDL_GPU_LOADOP_CLEAR : SDL_GPU_LOADOP_LOAD;
                const bool tailKeepDepth = s_upscaleEnabled ||
                    (s_depthDownloadBuffer[0] && frameData->peekZRequestCount > 0) || rainfall::postprocess::needsDepth();
                dt.store_op = tailKeepDepth ? SDL_GPU_STOREOP_STORE : SDL_GPU_STOREOP_DONT_CARE;
                if (s_hasStencil) {
                    dt.stencil_load_op = needsClear ? SDL_GPU_LOADOP_CLEAR : SDL_GPU_LOADOP_DONT_CARE;
                    dt.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
                }

                rainfall::efb::pokeZSDLPrepare(s_cmdBuf, needsClear, s_renderWidth, s_renderHeight,
                                     s_initParams.gameWidth, s_initParams.gameHeight);

                SDL_PushGPUDebugGroup(s_cmdBuf, "seg-tail");
                snapshotSceneDepth(s_cmdBuf, frameData, cmdStart, frameData->commandCount, needsClear);
                SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(s_cmdBuf, cts, numCts, &dt);
                if (rp) {
                    if (pending) {
                        rainfall::sdlgpu::efbClearRect(s_cmdBuf, rp, numCts, pending->srcX, pending->srcY,
                                             pending->srcW, pending->srcH, pending->clearR,
                                             pending->clearG, pending->clearB, pending->clearA);
                    }
                    rainfall::efb::pokeZSDLApply(s_cmdBuf, rp, numCts, s_renderWidth, s_renderHeight);
                    RF_ZONE_NAMED("RenderPass:EFBTail");
                    rainfall::gpu::flushDrawCommandRange(s_cmdBuf, rp, s_vertexBuffer, frameData,
                                               cmdStart, frameData->commandCount);
                    SDL_EndGPURenderPass(rp);
                }
                SDL_PopGPUDebugGroup(s_cmdBuf);
            });
        if (!completed)
            return;

        if (!rainfall::sdlgpu::presentOffscreen(frameData->mirrorMode != 0, frameData->viBlack != 0))
            return;
    } else {
        SDL_GPUColorTargetInfo cts[2];
        u32 numCts = rainfall::sdlgpu::fillSceneColorTargets(
            cts, renderTarget, true,
            frameData->clearColor[0], frameData->clearColor[1],
            frameData->clearColor[2], frameData->clearColor[3]);

        SDL_GPUDepthStencilTargetInfo depthTarget = {};
        depthTarget.texture = s_depthTextureSlots[s_curSlot];
        depthTarget.clear_depth = 0.0f;
        depthTarget.load_op = SDL_GPU_LOADOP_CLEAR;
        const bool keepDepth = s_upscaleEnabled ||
            (s_depthDownloadBuffer[0] && frameData->peekZRequestCount > 0) || rainfall::postprocess::needsDepth();
        depthTarget.store_op = keepDepth ? SDL_GPU_STOREOP_STORE : SDL_GPU_STOREOP_DONT_CARE;
        if (s_hasStencil) {
            depthTarget.stencil_load_op = SDL_GPU_LOADOP_CLEAR;
            depthTarget.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
        }

        rainfall::efb::pokeZSDLPrepare(s_cmdBuf, true, s_renderWidth, s_renderHeight,
                             s_initParams.gameWidth, s_initParams.gameHeight);

        snapshotSceneDepth(s_cmdBuf, frameData, 0, frameData->commandCount, true);
        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(s_cmdBuf, cts, numCts, &depthTarget);
        if (rp) {
            RF_ZONE_NAMED("RenderPass:Main");
            rainfall::efb::pokeZSDLApply(s_cmdBuf, rp, numCts, s_renderWidth, s_renderHeight);
            if (frameData->commandCount > 0 && s_pipelinesReady) {
                rainfall::gpu::flushDrawCommands(s_cmdBuf, rp, s_vertexBuffer, frameData);
            }
            SDL_EndGPURenderPass(rp);
        }

        if (s_offscreenColorSlots[s_curSlot]) {
            if (!rainfall::sdlgpu::presentOffscreen(frameData->mirrorMode != 0, frameData->viBlack != 0))
                return;
        } else if (frameData->viBlack != 0) {
            rainfall::sdlgpu::clearSwapchainToBlack();
        }
    }

#if RAINFALL_DEV_MODE
    rainfall::dev::statsEndFrame(frameData->preMergeCommandCount, frameData->postMergeCommandCount,
                        frameData->cpuWriteOffset, frameData->uniformWriteOffset,
                        gpu::kRingBufferSize, gpu::kUniformBufferSize);
    rainfall::dev::captureEndFrame();
    rainfall::dev::overlayRender(s_cmdBuf, s_swapchainTexture, frameData->imguiDrawData);
    rainfall::dev::endFrame();
#endif

    if (s_onSwapchainOverlay && s_swapchainTexture) {
        s_onSwapchainOverlay(s_cmdBuf, s_swapchainTexture, s_offscreenColorSlots[s_curSlot],
                             s_windowWidth, s_windowHeight);
    }

    int dlSlot = -1;
    {
        std::lock_guard<std::mutex> lock(s_depthDownloadMutex);
        if (s_depthTextureSlots[s_curSlot] && s_cpuDepthBuffer &&
            frameData->peekZRequestCount > 0) {
            dlSlot = peekZAcquireDlSlot();
        }
    }

    bool copyQueued = false;
    if (dlSlot >= 0) {
        u32 sparseCount = frameData->peekZRequestCount;
        if (sparseCount > rainfall::gpu::kPeekzMax) sparseCount = rainfall::gpu::kPeekzMax;
        RF_ZONE_NAMED("DepthDownload");
        SDL_GPUCopyPass* depthCopy = SDL_BeginGPUCopyPass(s_cmdBuf);
        if (depthCopy) {
            float gameW = s_initParams.gameWidth > 0 ? (float)s_initParams.gameWidth : 640.0f;
            float gameH = s_initParams.gameHeight > 0 ? (float)s_initParams.gameHeight : 480.0f;
            float scX = (float)s_peekZWidth / gameW;
            float scY = (float)s_peekZHeight / gameH;
            for (u32 i = 0; i < sparseCount; i++) {
                u32 px = (u32)(frameData->peekZRequestX[i] * scX);
                u32 py = (u32)(frameData->peekZRequestY[i] * scY);
                if (px >= s_peekZWidth) px = s_peekZWidth - 1;
                if (py >= s_peekZHeight) py = s_peekZHeight - 1;

                SDL_GPUTextureRegion srcRegion = {};
                srcRegion.texture = s_depthTextureSlots[s_curSlot];
                srcRegion.x = px;
                srcRegion.y = py;
                srcRegion.w = 1;
                srcRegion.h = 1;
                srcRegion.d = 1;

                SDL_GPUTextureTransferInfo dstInfo = {};
                dstInfo.transfer_buffer = s_depthDownloadBuffer[dlSlot];
                dstInfo.offset = i * sizeof(float);

                SDL_DownloadFromGPUTexture(depthCopy, &srcRegion, &dstInfo);
            }
            SDL_EndGPUCopyPass(depthCopy);
            {
                std::lock_guard<std::mutex> lock(s_depthDownloadMutex);
                rainfall::gpu::peekzRingStore(s_peekZRing, dlSlot, frameData, sparseCount);
            }
            copyQueued = true;
        }
    }

    SDL_GPUFence* newFence = nullptr;
    {
        gpu::DeviceScopeLock deviceLock;
        RF_ZONE_NAMED("SDL_SubmitGPUCommandBuffer");
        newFence = SDL_SubmitGPUCommandBufferAndAcquireFence(s_cmdBuf);
    }

    {
        gpu::DeviceScopeLock deviceLock;
        std::lock_guard<std::mutex> depthLock(s_depthDownloadMutex);
        if (copyQueued) {
            s_depthFence[dlSlot] = newFence;
            if (s_depthFence[dlSlot]) {
                rainfall::gpu::peekzRingCommit(s_peekZRing);
            }
            if (s_prevFrameFence) {
                SDL_ReleaseGPUFence(s_gpuDevice, s_prevFrameFence);
            }
            s_prevFrameFence = nullptr;
        } else {
            if (s_prevFrameFence) {
                SDL_ReleaseGPUFence(s_gpuDevice, s_prevFrameFence);
            }
            s_prevFrameFence = newFence;
        }
    }
    s_cmdBuf = nullptr;
    s_swapchainTexture = nullptr;

    bool wantScreenshot = false;
    {
        std::lock_guard<std::mutex> lock(s_screenshotMutex);
        wantScreenshot = s_screenshotRequested && !s_screenshotPending;
    }
    if (wantScreenshot) {
        rainfall::sdlgpu::queueScreenshotDownload();
    }
    rainfall::sdlgpu::queueEfbReadback(frameData);

}

static void reclaimPersistentVertexPagesLocked() {
    const u32 pageCount = s_vertexPool.count.load(std::memory_order_relaxed);
    const u32 generation = s_vertexPool.generation.load(std::memory_order_relaxed);
    for (u32 i = 0; i < pageCount; i++) {
        VertexPage& page = s_vertexPool.pages[i];
        if (page.capacity != 0) {
            RetiredVertexPage retired;
            retired.page = std::move(page);
            retired.generation = generation;
            retired.index = i;
            retired.retiredFrame = s_vertexPool.frame;
            try {
                s_retiredVertexPages.push_back(std::move(retired));
            } catch (const std::bad_alloc&) {
            }
        }
        page = {};
    }
    s_vertexPool.count.store(0, std::memory_order_release);
    s_vertexPool.generation.store(generation + 1u, std::memory_order_release);
    rainfall::renderer::bumpResourceGeneration();
}

bool allocPersistentVertices(const void* data, u32 size,
                                            u64* outBufferHandle, u32* outOffset) {
    if (!data || size == 0 || !outBufferHandle || !outOffset) return false;
    try {
        return s_vertexPool.alloc(data, size, RF_SDL_PERSISTENT_VERTEX_PAGE_SIZE, outBufferHandle,
                                  outOffset, []() {
                                      rainfall::sdlgpu::reclaimPersistentVertexPagesLocked();
                                      return true;
                                  });
    } catch (...) {
        return false;
    }
}

static void renderThreadMain() {
    s_rfIsRenderThread = true;
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    if (s_initParams.onRenderThreadStart) {
        s_initParams.onRenderThreadStart(s_initParams.renderThreadUserData);
    }
    for (;;) {
        bool prebuilding = rainfall::gpu::shaderPrebuildActive() != 0;
        if (prebuilding) {
            rainfall::gpu::shaderPrebuildStep(25.0f);
            prebuilding = rainfall::gpu::shaderPrebuildActive() != 0;
        }
        bool precompiling = false;
        if (!prebuilding) {
            precompiling = rainfall::gpu::precompilePump(8.0f) != 0;
        }
        u32 frameIndex = 0xFFFFFFFFu;
        {
            std::unique_lock<std::mutex> lock(s_threadedState.frameMutex);
            u64 waitStartNs = 0;
            if (!s_threadedState.renderThreadStop &&
                s_threadedState.frameSubmitQueueCount == 0) {
                waitStartNs = rainfall::platform::getTicksNS();
            }
            auto wakeup = []() {
                return s_threadedState.renderThreadStop ||
                       s_threadedState.frameSubmitQueueCount > 0
#if defined(__APPLE__) && !PLATFORM_IOS
                       || rainfall::gpu::textureHasDeferredMacOSWork()
#endif
                       ;
            };
            if (precompiling || prebuilding) {
                s_threadedState.frameCv.wait_for(lock, std::chrono::milliseconds(1), wakeup);
            } else {
                s_threadedState.frameCv.wait(lock, wakeup);
            }
            if (waitStartNs != 0) {
                u64 nowNs = rainfall::platform::getTicksNS();
                s_threadedState.renderThreadWaitAccumMs +=
                    rainfall::gpu::threadedNsToMs(nowNs - waitStartNs);
                rainfall::gpu::threadedPublishRenderThreadStats(&s_threadedState, nowNs);
            }

            if (s_threadedState.renderThreadStop) break;
#if defined(__APPLE__) && !PLATFORM_IOS
            if (rainfall::gpu::textureHasDeferredMacOSWork()) {
                lock.unlock();
                rainfall::gpu::textureFlushUploads();
                continue;
            }
#endif
            if (!rainfall::gpu::threadedTryDequeueFrameIndexLocked(&s_threadedState, &frameIndex)) continue;
        }

        u64 frameStartNs = rainfall::platform::getTicksNS();
        rainfall::sdlgpu::processFrame(&s_frameQueue.frames[frameIndex]);
        u64 frameEndNs = rainfall::platform::getTicksNS();
        rainfall::gpu::threadedRecordRenderFrame(&s_threadedState, frameStartNs, frameEndNs);

#if RAINFALL_DEV_MODE
        rainfall::dev::overlaySetRenderStats(g_rfRenderState.lastRenderFrameMs, g_rfRenderState.lastRenderThreadWaitMs,
                                   s_frameQueue.frames[frameIndex].postMergeCommandCount,
                                   s_frameQueue.frames[frameIndex].preMergeCommandCount);
#endif

#if RAINFALL_DEV_MODE
        if (s_frameQueue.frames[frameIndex].imguiDrawData) {
            rainfall::dev::overlayFreeDrawData(s_frameQueue.frames[frameIndex].imguiDrawData);
            s_frameQueue.frames[frameIndex].imguiDrawData = nullptr;
        }
#endif
        rainfall::gpu::threadedReleaseFrameSlot(&s_threadedState, frameIndex);
        rainfall::renderthread::noteFrameDone();

        rainfall::sdlgpu::resolvePendingDepthDownload();
    }

    rainfall::sdlgpu::resolvePendingDepthDownload();
}
} // namespace rainfall::sdlgpu


namespace rainfall::sdlgpu {
static int getRenderWidthCallback()  { return s_renderWidth; }
static int getRenderHeightCallback() { return s_renderHeight; }
} // namespace rainfall::sdlgpu


namespace rainfall::sdlgpu {
static void releaseWindow() {
    rainfall::renderer::helpers::releaseOwnedWindow(s_window, s_ownsWindow);
}

bool rendererInit(const backend::InitParams* params) {
    if (s_initialized) return true;
    if (!params) return false;
    s_initParams    = *params;
    s_onEvent       = params->onEvent;
    s_getClearColor = params->getClearColor;
    s_onDepthEFBCopy = (decltype(s_onDepthEFBCopy))params->onDepthEFBCopy;
    if (!s_onDepthEFBCopy) {
        s_onDepthEFBCopy = rainfall::sdlgpu::depthEFBCopy;
    }
    s_onSwapchainOverlay = (decltype(s_onSwapchainOverlay))params->onSwapchainOverlay;

    s_window = params->window ? params->window : &s_ownedWindow;
    s_ownsWindow = params->window == nullptr;
    if (!s_ownsWindow && !s_window->isValid()) {
        rainfall::logging::error("sdl", "host window is not valid");
        rainfall::sdlgpu::releaseWindow();
        return false;
    }

    int gameW = params->gameWidth  > 0 ? params->gameWidth  : 640;
    int gameH = params->gameHeight > 0 ? params->gameHeight : 480;
    int winW  = params->windowWidth  > 0 ? params->windowWidth  : 640;
    int winH  = params->windowHeight > 0 ? params->windowHeight : 480;
    if (!s_ownsWindow) {
        s_window->getSizeInPixels(&winW, &winH);
        if (winW <= 0 || winH <= 0) {
            s_window->getSize(&winW, &winH);
        }
    }
    float winAspect = (winH > 0) ? (float)winW / (float)winH : 4.0f / 3.0f;

    int renderW = gameW;
    int renderH = gameH;
    if (winAspect > 4.0f / 3.0f + 0.01f) {
        renderW = (int)(gameH * winAspect);
    }
    s_gameW = renderW;
    s_gameH = gameH;
    s_gameAspectRatio.store((float)renderW / (float)renderH, std::memory_order_relaxed);

    float scale = params->renderScale;
#if PLATFORM_ANDROID || PLATFORM_IOS
    if (scale < 0.25f) scale = 0.25f;
#else
    if (scale < 1.0f) scale = 1.0f;
#endif
    s_renderScale  = scale;
    s_renderWidth  = (int)(renderW * scale);
    s_renderHeight = (int)(renderH * scale);

    s_windowWidth = s_ownsWindow
        ? (params->windowWidth > 0 ? params->windowWidth : s_renderWidth)
        : (winW > 0 ? winW : s_renderWidth);
    s_windowHeight = s_ownsWindow
        ? (params->windowHeight > 0 ? params->windowHeight : s_renderHeight)
        : (winH > 0 ? winH : s_renderHeight);

    g_rfRenderState.gameWidth        = s_gameW;
    g_rfRenderState.gameHeight       = s_gameH;
    g_rfRenderState.renderWidth      = s_renderWidth;
    g_rfRenderState.renderHeight     = s_renderHeight;
    g_rfRenderState.windowWidth      = s_windowWidth;
    g_rfRenderState.windowHeight     = s_windowHeight;
    g_rfRenderState.gameAspectRatio  = s_gameAspectRatio.load(std::memory_order_relaxed);

    rainfall::logging::info("sdl", "sdl3gpu init: gameW=%d gameH=%d winW=%d winH=%d winAspect=%.3f", gameW, gameH, winW, winH, winAspect);
    rainfall::logging::info("sdl", "sdl3gpu init: renderW=%d renderH=%d scale=%.2f gameBase=640/%d", s_renderWidth, s_renderHeight, scale, gameH);
    rainfall::logging::info("sdl", "sdl3gpu init: ownsWindow=%d DISPLAY=%s XDG_RUNTIME_DIR=%s SDL_VIDEO_DRIVER=%s SDL_GPU_DRIVER=%s",
            (int)s_ownsWindow,
            SDL_getenv("DISPLAY") ? SDL_getenv("DISPLAY") : "(unset)",
            SDL_getenv("XDG_RUNTIME_DIR") ? SDL_getenv("XDG_RUNTIME_DIR") : "(unset)",
            SDL_getenv("SDL_VIDEO_DRIVER") ? SDL_getenv("SDL_VIDEO_DRIVER") : "(unset)",
            SDL_getenv("SDL_GPU_DRIVER") ? SDL_getenv("SDL_GPU_DRIVER") : "(unset)");

    if (s_ownsWindow) {
        if (!rainfall::window::initSubsystem()) {
            rainfall::logging::error("sdl", "window::initSubsystem failed: %s", SDL_GetError());
            rainfall::sdlgpu::releaseWindow();
            return false;
        }

        u32 windowFlags = window_flags::Resizable;
        if (params->windowMode == WindowMode::Borderless) {
            windowFlags = window_flags::Borderless;
        } else if (params->windowMode == WindowMode::Fullscreen) {
            windowFlags = window_flags::Fullscreen;
        }

        const char* title = params->windowTitle ? params->windowTitle : "Rainfall";
        rainfall::logging::info("sdl", "creating window '%s' %dx%d flags=0x%x", title, s_windowWidth, s_windowHeight,
                windowFlags);
        if (!s_window->create(title, s_windowWidth, s_windowHeight, windowFlags)) {
            rainfall::logging::error("sdl", "Window::create failed: %s", SDL_GetError());
            rainfall::sdlgpu::releaseWindow();
            return false;
        }
        SDL_PumpEvents();
        rainfall::logging::info("sdl", "window created, native=%p videoDriver=%s",
                s_window->getNativeHandle(),
                SDL_GetCurrentVideoDriver() ? SDL_GetCurrentVideoDriver() : "(null)");

#if !defined(__ANDROID__) && !PLATFORM_IOS
        s_window->applyWindowMode(static_cast<WindowMode>(params->windowMode),
                                  s_windowWidth, s_windowHeight);

        int actualW = 0;
        int actualH = 0;
        s_window->getSizeInPixels(&actualW, &actualH);
        if (actualW <= 0 || actualH <= 0) {
            s_window->getSize(&actualW, &actualH);
        }
        if (actualW > 0 && actualH > 0) {
            s_windowWidth  = actualW;
            s_windowHeight = actualH;
            g_rfRenderState.windowWidth  = s_windowWidth;
            g_rfRenderState.windowHeight = s_windowHeight;
        }
#endif
    }

#if PLATFORM_ANDROID
    {
        SDL_Window* win = static_cast<SDL_Window*>(s_window->getNativeHandle());
        void* stable = nullptr;
        int stableFor = 0;
        for (int waited = 0; win && waited < 240; waited++) {
            SDL_PumpEvents();
            SDL_PropertiesID props = SDL_GetWindowProperties(win);
            void* anw = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, nullptr);
            if (anw && anw == stable) {
                if (++stableFor >= 12)
                    break;
            } else {
                stable = anw;
                stableFor = 0;
            }
            SDL_Delay(25);
        }
    }
#endif

    const char* gpuDebugEnv = SDL_getenv("RF_GPU_DEBUG");
    const bool gpuDebugMode = (gpuDebugEnv && strcmp(gpuDebugEnv, "1") == 0);
    if (gpuDebugMode) {
        rainfall::logging::warn("sdl", "RF_GPU_DEBUG=1, creating GPU device with the backend debug layer enabled");
    }

    const SDL_GPUShaderFormat rfShaderFormats = SDL_GPU_SHADERFORMAT_SPIRV | SDL_GPU_SHADERFORMAT_DXIL |
                                                SDL_GPU_SHADERFORMAT_MSL | SDL_GPU_SHADERFORMAT_METALLIB;
    const char* rfForcedDriver = SDL_getenv("SDL_GPU_DRIVER");
    {
        const int nDrivers = SDL_GetNumGPUDrivers();
        rainfall::logging::info("sdl", "SDL_GetNumGPUDrivers=%d formats=0x%x forcedDriver=%s debug=%d", nDrivers,
                (unsigned)rfShaderFormats, rfForcedDriver ? rfForcedDriver : "(auto)",
                (int)gpuDebugMode);
        for (int i = 0; i < nDrivers; i++) {
            const char* name = SDL_GetGPUDriver(i);
            rainfall::logging::info("sdl", "  gpu driver[%d]=%s", i, name ? name : "(null)");
        }
    }
    s_gpuDevice = nullptr;
#if defined(_WIN32)
    if (rfForcedDriver == nullptr) {
        rainfall::logging::info("sdl", "trying SDL_CreateGPUDevice(driver=vulkan)");
        s_gpuDevice = SDL_CreateGPUDevice(rfShaderFormats, gpuDebugMode, "vulkan");
        if (!s_gpuDevice) {
            rainfall::logging::warn("sdl", "vulkan backend unavailable, falling back: %s", SDL_GetError());
        }
    }
#endif
    if (!s_gpuDevice) {
        rainfall::logging::info("sdl", "trying SDL_CreateGPUDevice(driver=%s)", rfForcedDriver ? rfForcedDriver : "(auto)");
        s_gpuDevice = SDL_CreateGPUDevice(rfShaderFormats, gpuDebugMode, rfForcedDriver);
    }
    if (!s_gpuDevice) {
        rainfall::logging::error("sdl", "SDL_CreateGPUDevice failed: %s", SDL_GetError());
        rainfall::sdlgpu::releaseWindow();
        return false;
    }
#if PLATFORM_IOS
    SDL_SetGPUAllowedFramesInFlight(s_gpuDevice, 2);
#endif
    const char* driver = SDL_GetGPUDeviceDriver(s_gpuDevice);
    snprintf(g_rfRenderState.backendName, sizeof(g_rfRenderState.backendName), "%s", driver ? driver : "");
    rainfall::logging::info("sdl", "GPU device ok driver=%s shaderFormats=0x%x", driver ? driver : "(null)",
            (unsigned)SDL_GetGPUShaderFormats(s_gpuDevice));

    s_upscaleType = UpscaleType::None;
    s_upscaleEnabled = false;
    s_upscaleTemporal = false;

#if defined(__APPLE__)
    {
        const char* fx = SDL_getenv("RF_METALFX");
        if (fx && fx[0] != '\0' && fx[0] != '0' && rainfall::metalfx::isSupported(s_gpuDevice)) {
            s_upscaleType = UpscaleType::Metalfx;
            s_upscaleEnabled = true;
            const bool spatial = (fx[0] == 's' || strcmp(fx, "2") == 0);
            s_upscaleTemporal = !spatial;
            setMotionVelocityMRT(s_upscaleTemporal ? 1 : 0);
            rainfall::logging::info("sdl", "MetalFX upscale enabled (%s%s)",
                    spatial ? "spatial" : "temporal",
                    s_upscaleTemporal ? ", per-draw MVs" : "");
        }
    }
#endif

    if (!s_upscaleEnabled) {
        setMotionVelocityMRT(0);
    }

    SDL_Window* nativeWindow = static_cast<SDL_Window*>(s_window->getNativeHandle());
    rainfall::logging::info("sdl", "ClaimWindowForGPUDevice window=%p", (void*)nativeWindow);
    bool claimed = SDL_ClaimWindowForGPUDevice(s_gpuDevice, nativeWindow);
#if PLATFORM_ANDROID
    for (int claimTry = 0; !claimed && claimTry < 20; claimTry++) {
        rainfall::logging::warn("sdl", "Swapchain claim retry %d: %s", claimTry, SDL_GetError());
        SDL_Delay(100);
        SDL_PumpEvents();
        claimed = SDL_ClaimWindowForGPUDevice(s_gpuDevice, nativeWindow);
    }
#endif
    if (!claimed) {
        rainfall::logging::error("sdl", "SDL_ClaimWindowForGPUDevice failed: %s", SDL_GetError());
        SDL_DestroyGPUDevice(s_gpuDevice);
        s_gpuDevice = nullptr;
        rainfall::sdlgpu::releaseWindow();
        return false;
    }
    rainfall::logging::info("sdl", "ClaimWindowForGPUDevice ok");

    rainfall::window::setActive(s_window);

    if (!SDL_SetGPUSwapchainParameters(s_gpuDevice, nativeWindow,
            SDL_GPU_SWAPCHAINCOMPOSITION_SDR, SDL_GPU_PRESENTMODE_VSYNC)) {
        rainfall::logging::error("sdl", "SDL_SetGPUSwapchainParameters failed: %s", SDL_GetError());
        SDL_DestroyGPUDevice(s_gpuDevice);
        s_gpuDevice = nullptr;
        rainfall::sdlgpu::releaseWindow();
        return false;
    }
    rainfall::logging::info("sdl", "swapchain ok format=%d",
            (int)SDL_GetGPUSwapchainTextureFormat(s_gpuDevice, nativeWindow));

    createDepthTexture(s_renderWidth, s_renderHeight);
    SDL_GPUTextureFormat scFmt = SDL_GetGPUSwapchainTextureFormat(
        s_gpuDevice, static_cast<SDL_Window*>(s_window->getNativeHandle()));
    s_colorFormat = scFmt;
    createOffscreenColor(s_renderWidth, s_renderHeight);
#if RF_POST_PROCESSING
    rainfall::postprocess::sdl3Init(s_gpuDevice, s_colorFormat);
    rainfall::postprocess::sdl3SetDepthTexture(s_depthTextureSlots[s_curSlot], s_depthIsSampleable);
#endif

    s_vertexBufferSize = gpu::kRingBufferSize;
    SDL_GPUBufferCreateInfo vbCI = {};
    vbCI.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    vbCI.size = s_vertexBufferSize;
    for (u32 slot = 0; slot < gpu::kFrameQueueDepth; slot++) {
        s_vertexBufferSlots[slot] = SDL_CreateGPUBuffer(s_gpuDevice, &vbCI);
    }
    s_vertexBuffer = s_vertexBufferSlots[0];

    SDL_GPUTransferBufferCreateInfo tbCI = {};
    tbCI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbCI.size = s_vertexBufferSize;
    for (u32 slot = 0; slot < gpu::kFrameQueueDepth; slot++) {
        s_transferBufferSlots[slot] = SDL_CreateGPUTransferBuffer(s_gpuDevice, &tbCI);
    }
    s_transferBuffer = s_transferBufferSlots[0];

    if (!s_vertexBuffer || !s_transferBuffer) {
        rainfall::logging::error("sdl", "Failed to create vertex/transfer buffers: %s", SDL_GetError());
    }

    s_indexBufferSize = gpu::kRingBufferSize / 4;
    SDL_GPUBufferCreateInfo ibCI = {};
    ibCI.usage = SDL_GPU_BUFFERUSAGE_INDEX;
    ibCI.size = s_indexBufferSize;
    for (u32 slot = 0; slot < gpu::kFrameQueueDepth; slot++) {
        s_indexBufferSlots[slot] = SDL_CreateGPUBuffer(s_gpuDevice, &ibCI);
    }
    s_indexBuffer = s_indexBufferSlots[0];

    SDL_GPUTransferBufferCreateInfo itbCI = {};
    itbCI.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    itbCI.size = s_indexBufferSize;
    for (u32 slot = 0; slot < gpu::kFrameQueueDepth; slot++) {
        s_indexTransferSlots[slot] = SDL_CreateGPUTransferBuffer(s_gpuDevice, &itbCI);
    }
    s_indexTransferBuffer = s_indexTransferSlots[0];

    if (!s_indexBuffer || !s_indexTransferBuffer) {
        rainfall::logging::error("sdl", "Failed to create index/transfer buffers: %s", SDL_GetError());
    }

    tripleBufferInit(&s_frameQueue, gpu::kRingBufferSize,
                               gpu::kUniformBufferSize, gpu::kMaxDrawCommands);
    rainfall::gpu::threadedSubmissionStateReset(&s_threadedState);

    gpu::PipelineConfig pipelineConfig = {};
    pipelineConfig.shaderCacheDir = params->shaderCacheDir;
    pipelineConfig.callbacks.textureTrackValid = (void(*)(SDL_GPUTexture*))rainfall::texturecache::trackValid;
    pipelineConfig.callbacks.textureUntrackValid = (void(*)(SDL_GPUTexture*))rainfall::texturecache::untrackValid;
    pipelineConfig.callbacks.textureGetCacheSize = rainfall::texturecache::getSize;
    pipelineConfig.callbacks.getRenderWidth = getRenderWidthCallback;
    pipelineConfig.callbacks.getRenderHeight = getRenderHeightCallback;
    pipelineConfig.callbacks.getSceneDepthSnapshot = getSceneDepthSnapshotCallback;
    rainfall::logging::info("sdl", "gpu::pipelineInit begin colorFmt=%d depthFmt=%d", (int)s_colorFormat,
            (int)s_depthFormat);
    rainfall::gpu::pipelineInit(s_gpuDevice, s_colorFormat, s_depthFormat, &pipelineConfig);
    rainfall::logging::info("sdl", "gpu::pipelineInit returned");

    recalculateViewport(s_windowWidth, s_windowHeight);

    g_rfRenderState.depthIsSampleable = s_depthIsSampleable;
    g_rfRenderState.hasStencil        = s_hasStencil;
    g_rfRenderState.cpuDepthBuffer    = s_cpuDepthBuffer;
    g_rfRenderState.peekZWidth        = s_peekZWidth;
    g_rfRenderState.peekZHeight       = s_peekZHeight;
    rainfall::gpu::setGameBase((float)s_initParams.gameWidth, (float)s_initParams.gameHeight);

    s_initialized = true;
    rainfall::logging::info("sdl", "sdl3gpu renderer init complete driver=%s %dx%d (render %dx%d)",
            g_rfRenderState.backendName, s_windowWidth, s_windowHeight, s_renderWidth,
            s_renderHeight);
    s_threadedState.currentWriteFrame =
        rainfall::gpu::threadedAcquireWriteFrameIndexBlocking(&s_threadedState);
    if (s_threadedState.currentWriteFrame == 0xFFFFFFFFu) {
        rainfall::sdlgpu::rendererShutdown();
        return false;
    }
    gpu::FrameData* initialFrame = &s_frameQueue.frames[s_threadedState.currentWriteFrame];
    reset(initialFrame);
    snapshotFrameClearColor(initialFrame);
    g_rfRenderState.frameData = initialFrame;
    rainfall::gpu::setGPUFrameData(initialFrame);

    rainfall::sdlgpu::initDepthToIA8Shaders();
    rainfall::sdlgpu::initClearPipeline();
    rainfall::efb::pokeZSDLInit(s_gpuDevice, s_colorFormat, s_depthFormat);

#if RAINFALL_DEV_MODE
    if (rainfall::dev::commonInit()) {
        rainfall::dev::overlayInit(s_gpuDevice, static_cast<SDL_Window*>(s_window->getNativeHandle()));
    }
    s_devInitialized = true;
#endif

    s_pipelinesReady = true;
    s_renderThread = std::thread(rainfall::sdlgpu::renderThreadMain);
    s_threadedState.renderThreadRunning = true;
    rainfall::renderthread::noteRenderThreadActive(true);

    return true;
}

static void stopRenderThread() {
    {
        std::lock_guard<std::mutex> lock(s_threadedState.frameMutex);
        s_threadedState.renderThreadStop = true;
    }
    s_threadedState.frameCv.notify_all();
    if (s_threadedState.renderThreadRunning && s_renderThread.joinable()) {
        s_renderThread.join();
    }
    s_threadedState.renderThreadRunning = false;
    rainfall::renderthread::noteRenderThreadActive(false);
    if (s_gpuDevice) {
        SDL_WaitForGPUIdle(s_gpuDevice);
    }
}

void rendererQuiesce() {
    if (!s_initialized) return;
    rainfall::sdlgpu::stopRenderThread();
}

void rendererShutdown() {
    if (!s_initialized) return;

    rainfall::sdlgpu::stopRenderThread();

    rainfall::sdlgpu::shutdownDepthToIA8Shaders();
    rainfall::sdlgpu::shutdownClearPipeline();
    rainfall::efb::pokeZSDLShutdown();

#if RAINFALL_DEV_MODE
    if (s_devInitialized) {
        rainfall::dev::commonShutdown();
        s_devInitialized = false;
    }
#endif

    rainfall::gpu::pipelineStopBuildThreads();

    gpu::DeviceScopeLock lock;
#if RF_POST_PROCESSING
    rainfall::postprocess::sdl3Shutdown();
#endif
    rainfall::efb::bloomBlurSDL3Shutdown();
    rainfall::gpu::pipelineShutdown();
    rainfall::sdlgpu::shutdownPersistentVertices();
    tripleBufferShutdown(&s_frameQueue);

    for (u32 slot = 0; slot < gpu::kFrameQueueDepth; slot++) {
        if (s_vertexBufferSlots[slot]) {
            SDL_ReleaseGPUBuffer(s_gpuDevice, s_vertexBufferSlots[slot]);
            s_vertexBufferSlots[slot] = nullptr;
        }
        if (s_indexBufferSlots[slot]) {
            SDL_ReleaseGPUBuffer(s_gpuDevice, s_indexBufferSlots[slot]);
            s_indexBufferSlots[slot] = nullptr;
        }
    }
    s_vertexBuffer = nullptr;
    for (u32 slot = 0; slot < gpu::kFrameQueueDepth; slot++) {
        if (s_transferBufferSlots[slot]) {
            SDL_ReleaseGPUTransferBuffer(s_gpuDevice, s_transferBufferSlots[slot]);
            s_transferBufferSlots[slot] = nullptr;
        }
        if (s_indexTransferSlots[slot]) {
            SDL_ReleaseGPUTransferBuffer(s_gpuDevice, s_indexTransferSlots[slot]);
            s_indexTransferSlots[slot] = nullptr;
        }
    }
    s_transferBuffer = nullptr;
    s_indexBuffer = nullptr;
    s_indexTransferBuffer = nullptr;
    for (u32 slot = 0; slot < gpu::kFrameQueueDepth; slot++) {
        if (s_depthTextureSlots[slot]) {
            SDL_ReleaseGPUTexture(s_gpuDevice, s_depthTextureSlots[slot]);
            s_depthTextureSlots[slot] = nullptr;
        }
    }
    s_sceneDepthSnapshotValid = false;
    if (s_sceneDepthSnapshot) {
        SDL_ReleaseGPUTexture(s_gpuDevice, s_sceneDepthSnapshot);
        s_sceneDepthSnapshot = nullptr;
    }
    if (s_efbSavedColor) {
        SDL_ReleaseGPUTexture(s_gpuDevice, s_efbSavedColor);
        s_efbSavedColor = nullptr;
    }
    if (s_efbSavedVelocity) {
        SDL_ReleaseGPUTexture(s_gpuDevice, s_efbSavedVelocity);
        s_efbSavedVelocity = nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(s_depthDownloadMutex);
        SDL_GPUFence* waitList[rainfall::gpu::kPeekzDlSlots + 1] = {};
        u32 waitCount = 0;
        for (int i = 0; i < rainfall::gpu::kPeekzDlSlots; i++) {
            if (s_depthFence[i]) waitList[waitCount++] = s_depthFence[i];
        }
        if (s_prevFrameFence) waitList[waitCount++] = s_prevFrameFence;
        if (waitCount > 0) SDL_WaitForGPUFences(s_gpuDevice, true, waitList, waitCount);
        if (s_prevFrameFence) {
            SDL_ReleaseGPUFence(s_gpuDevice, s_prevFrameFence);
            s_prevFrameFence = nullptr;
        }
        for (int i = 0; i < rainfall::gpu::kPeekzDlSlots; i++) {
            if (s_depthFence[i]) {
                SDL_ReleaseGPUFence(s_gpuDevice, s_depthFence[i]);
                s_depthFence[i] = nullptr;
            }
            if (s_depthDownloadBuffer[i]) {
                SDL_ReleaseGPUTransferBuffer(s_gpuDevice, s_depthDownloadBuffer[i]);
                s_depthDownloadBuffer[i] = nullptr;
            }
        }
        rainfall::gpu::peekzRingReset(s_peekZRing);
    }
    if (s_cpuDepthBuffer) {
        free(s_cpuDepthBuffer);
        s_cpuDepthBuffer = nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(s_screenshotMutex);
        if (s_screenshotFence) {
            SDL_WaitForGPUFences(s_gpuDevice, true, &s_screenshotFence, 1);
            SDL_ReleaseGPUFence(s_gpuDevice, s_screenshotFence);
            s_screenshotFence = nullptr;
        }
        if (s_screenshotBuffer) {
            SDL_ReleaseGPUTransferBuffer(s_gpuDevice, s_screenshotBuffer);
            s_screenshotBuffer = nullptr;
            s_screenshotBufferSize = 0;
        }
        {
            std::lock_guard<std::mutex> readbackLock(s_readbackMutex);
            if (s_readbackFence) {
                SDL_WaitForGPUFences(s_gpuDevice, true, &s_readbackFence, 1);
                SDL_ReleaseGPUFence(s_gpuDevice, s_readbackFence);
                s_readbackFence = nullptr;
            }
            if (s_readbackBuffer) {
                SDL_ReleaseGPUTransferBuffer(s_gpuDevice, s_readbackBuffer);
                s_readbackBuffer = nullptr;
                s_readbackBufferSize = 0;
            }
        }
        s_screenshotRequested = false;
        s_screenshotPending = false;
        s_screenshotCallback = nullptr;
        s_screenshotUser = nullptr;
    }
    for (u32 slot = 0; slot < gpu::kFrameQueueDepth; slot++) {
        if (s_offscreenColorSlots[slot]) {
            SDL_ReleaseGPUTexture(s_gpuDevice, s_offscreenColorSlots[slot]);
            s_offscreenColorSlots[slot] = nullptr;
        }
#if defined(__APPLE__)
        if (s_velocityTextureSlots[slot]) {
            SDL_ReleaseGPUTexture(s_gpuDevice, s_velocityTextureSlots[slot]);
            s_velocityTextureSlots[slot] = nullptr;
        }
#endif
    }
    if (s_gpuDevice && s_window) {
        SDL_ReleaseWindowFromGPUDevice(s_gpuDevice,
            static_cast<SDL_Window*>(s_window->getNativeHandle()));
    }
#if defined(__APPLE__)
    rainfall::metalfx::shutdown();
#endif
    s_upscaleType = UpscaleType::None;
    s_upscaleEnabled = false;
    s_upscaleTemporal = false;
    setMotionVelocityMRT(0);
    g_rfRenderState.backendName[0] = '\0';
    if (s_gpuDevice) {
        SDL_DestroyGPUDevice(s_gpuDevice);
        s_gpuDevice = nullptr;
    }
    rainfall::sdlgpu::releaseWindow();
    s_pipelinesReady = false;
    s_initialized = false;
    g_rfRenderState.frameData = nullptr;
    g_rfRenderState.cpuDepthBuffer = nullptr;
    rainfall::gpu::setGPUFrameData(nullptr);
    rainfall::gpu::threadedSubmissionStateReset(&s_threadedState);
    g_rfRenderState.lastRenderFrameMs = 0.0f;
    g_rfRenderState.lastGameThreadWaitMs = 0.0f;
    g_rfRenderState.lastRenderThreadWaitMs = 0.0f;
    g_rfRenderState.lastGameThreadWaitCount = 0;
}

bool rendererBeginFrame() {
    if (!s_initialized || !s_gpuDevice) return false;

    rainfall::sdlgpu::resolvePendingDepthDownload();
    rainfall::sdlgpu::deliverEfbReadback();

    SDL_GPUFence* screenshotFence = nullptr;
    {
        std::lock_guard<std::mutex> lock(s_screenshotMutex);
        if (s_screenshotPending && s_screenshotFence) {
            if (SDL_QueryGPUFence(s_gpuDevice, s_screenshotFence)) {
                screenshotFence = s_screenshotFence;
                s_screenshotFence = nullptr;
            }
        }
    }

    if (screenshotFence) {
        ScreenshotCallback callback = nullptr;
        void* user = nullptr;
        Uint32 ssW = 0;
        Uint32 ssH = 0;
        {
            std::lock_guard<std::mutex> lock(s_screenshotMutex);
            callback = s_screenshotCallback;
            user = s_screenshotUser;
            ssW = s_screenshotWidth;
            ssH = s_screenshotHeight;
        }

        unsigned char* pixels = nullptr;
        if (SDL_WaitForGPUFences(s_gpuDevice, true, &screenshotFence, 1) &&
            callback && s_screenshotBuffer && ssW > 0 && ssH > 0) {
            gpu::DeviceScopeLock lock;
            void* mapped = SDL_MapGPUTransferBuffer(s_gpuDevice, s_screenshotBuffer, false);
            if (mapped) {
                size_t byteCount = (size_t)ssW * (size_t)ssH * 4;
                pixels = (unsigned char*)malloc(byteCount);
                if (pixels) {
                    memcpy(pixels, mapped, byteCount);
                    if (s_colorFormat == SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM ||
                        s_colorFormat == SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB) {
                        for (size_t i = 0; i < byteCount; i += 4) {
                            unsigned char tmp = pixels[i];
                            pixels[i] = pixels[i + 2];
                            pixels[i + 2] = tmp;
                        }
                    }
                }
                SDL_UnmapGPUTransferBuffer(s_gpuDevice, s_screenshotBuffer);
            }
        }

        {
            gpu::DeviceScopeLock lock;
            SDL_ReleaseGPUFence(s_gpuDevice, screenshotFence);
        }

        if (pixels) {
            callback(pixels, (int)ssW, (int)ssH, user);
            free(pixels);
        }

        {
            std::lock_guard<std::mutex> lock(s_screenshotMutex);
            s_screenshotPending = false;
            s_screenshotCallback = nullptr;
            s_screenshotUser = nullptr;
        }
    }

    if (s_threadedState.currentWriteFrame == 0xFFFFFFFFu) return false;

#if RAINFALL_DEV_MODE
    rainfall::dev::overlayBeginFrame();
#endif
    return true;
}

void rendererEndFrame() {
    if (!s_initialized) return;
    if (s_threadedState.currentWriteFrame == 0xFFFFFFFFu) return;

    static bool s_pipelineFailuresReported = false;
    if (!s_pipelineFailuresReported) {
        s_pipelineFailuresReported = true;
        rainfall::gpu::pipelineReportFailures();
    }

    const u32 submittedFrame = s_threadedState.currentWriteFrame;
    gpu::FrameData* submitFrame = &s_frameQueue.frames[submittedFrame];
    rainfall::dev::frameSnapshotApply(submitFrame);
    snapshotFrameClearColor(submitFrame);
    s_lastPreMergeCount = submitFrame->commandCount;
    s_lastVertexBytes = submitFrame->cpuWriteOffset;
    submitFrame->preMergeCommandCount = submitFrame->commandCount;
    finalizeCommands(submitFrame);
    u32 merged = rainfall::dev::frameSnapshotActive() ? 0 : mergeCommands(submitFrame);
    s_lastDrawCount = submitFrame->commandCount - merged;
    submitFrame->postMergeCommandCount = s_lastDrawCount;

#if RAINFALL_DEV_MODE
    submitFrame->imguiDrawData = rainfall::dev::overlayEndFrameUI();
#endif
    {
        std::lock_guard<std::mutex> lock(s_threadedState.frameMutex);
        rainfall::gpu::threadedEnqueueFrameLocked(&s_threadedState, submittedFrame);
    }
    s_threadedState.frameCv.notify_all();

    u32 nextFrame = rainfall::gpu::threadedAcquireWriteFrameIndexBlocking(&s_threadedState);
    if (nextFrame == 0xFFFFFFFFu) {
        s_threadedState.currentWriteFrame = 0xFFFFFFFFu;
        g_rfRenderState.frameData = nullptr;
        rainfall::gpu::setGPUFrameData(nullptr);
        return;
    }

#if RAINFALL_DEV_MODE
    {
        dev::GXOverrides* ov = rainfall::dev::tweakerGetOverrides();
        if (!ov || !ov->freezeFrame) {
            reset(&s_frameQueue.frames[nextFrame]);
        }
    }
#else
    reset(&s_frameQueue.frames[nextFrame]);
#endif

    s_threadedState.currentWriteFrame = nextFrame;
    gpu::FrameData* frameData = &s_frameQueue.frames[nextFrame];
    g_rfRenderState.frameData = frameData;
    rainfall::gpu::setGPUFrameData(frameData);
}
} // namespace rainfall::sdlgpu


namespace rainfall::sdl {
static void onWindowEvent(void* event, void* userdata) {
    (void)userdata;
    if (static_cast<SDL_Event*>(event)->type == SDL_EVENT_LOW_MEMORY) {
        rainfall::logging::warn("sdl", "low memory");
        g_rfTextureCache.invalidateAll();
    }
#if RAINFALL_DEV_MODE
    rainfall::dev::overlayProcessEvent(static_cast<SDL_Event*>(event));
#endif
    if (rainfall::sdlgpu::s_onEvent) {
        rainfall::sdlgpu::s_onEvent(event);
    }
}
} // namespace rainfall::sdl


namespace rainfall::sdlgpu {
bool rendererProcessEvents() {
    if (!s_initialized) return false;
    if (!s_ownsWindow) return true;
    return rainfall::window::pollEvent(rainfall::sdl::onWindowEvent, nullptr);
}

void* getIndexBuffer()       { return s_indexBuffer; }
} // namespace rainfall::sdlgpu

void* rainfall::renderer::getDevice()         { return rainfall::sdlgpu::s_gpuDevice; }
void* rainfall::renderer::getQueue()          { return nullptr; }
void* rainfall::renderer::getCommandBuffer()  { return rainfall::sdlgpu::s_cmdBuf; }
void* rainfall::renderer::getOffscreenColor() { return rainfall::sdlgpu::s_offscreenColorSlots[rainfall::sdlgpu::s_curSlot]; }
void* rainfall::renderer::getDepthTexture()   { return rainfall::sdlgpu::s_depthTextureSlots[rainfall::sdlgpu::s_curSlot]; }
void* rainfall::renderer::getVertexBuffer()   { return rainfall::sdlgpu::s_vertexBuffer; }

int rainfall::renderer::getDepthFormat()    { return (int)rainfall::sdlgpu::s_depthFormat; }
int rainfall::renderer::getColorFormat()    { return (int)rainfall::sdlgpu::s_colorFormat; }

namespace rainfall::sdlgpu {
bool requestScreenshot(ScreenshotCallback callback, void* user) {
    if (!s_initialized || !s_gpuDevice || !callback) return false;
    std::lock_guard<std::mutex> lock(s_screenshotMutex);
    if (s_screenshotRequested || s_screenshotPending) return false;
    s_screenshotCallback = callback;
    s_screenshotUser = user;
    s_screenshotRequested = true;
    return true;
}

void setGameAspectRatio(float aspect) {
    rainfall::renderer::helpers::setGameAspect(s_gameAspectRatio, aspect);
}
} // namespace rainfall::sdlgpu

