#pragma once

#include "dolphin/types.h"
#include "rainfall/render/backend.h"
#include "rainfall/render/gpu/gpu.h"
#include "rainfall/render/texture/texture_pack_backend.h"

namespace rainfall::gl {
inline constexpr int kDrawUniformStreamSize = (32 * 1024 * 1024);
inline constexpr int kInstUniformStreamSize = (4 * 1024 * 1024);
inline constexpr int kFrameUniformStreamSize = (rainfall::gpu::kUniformBufferSize + (512 * 1024));
inline constexpr int kMaxDrawInstances = rainfall::gpu::kMaxDrawInstances;
#if RAINFALL_USE_GLES3
inline constexpr const char* kGlslVersion = "#version 310 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n";
#else
inline constexpr const char* kGlslVersion = "#version 330 core\n";
#endif
} // namespace rainfall::gl


namespace rainfall::gl {
void efbNoteIsCtf(const void* destPtr, u8 isCtf);
int  efbIsCtfDest(const void* destPtr);

gpu::Handle efbGetOrCreate(const void* destPtr, u16 w, u16 h, u8 isDepth);
void efbComputeCap(u8 isDepth, u16 w, u16 h, u16* outW, u16* outH);
// The texture behind an EFB copy and its real (upscaled) size, for CPU readback; 0 if none.
unsigned int efbTextureForReadback(const void* destPtr, u16 w, u16 h, u16* texW, u16* texH);
void textureFlushUploads();

void resetPersistentVertices(void* state);

void pipelineSetShaderCacheDir(const char* dir);
void pipelineSetGameBase(float w, float h);
void backendBootstrapInit();
bool reversedDepthActive();
void backendBootstrapShutdown();
bool acquireContext();
bool tryAcquireContext();
void releaseContext();
bool isContextHeld();
void flushDeferredTextureCreates();
unsigned int packTextureCreatePooled(unsigned int internalFormat, const PackTexUpload& upload);
void invalidateCachedDrawState();
void invalidateRasterStateAfterPass();
void invalidateFlushTextureCache();
void prepareUniformStreamsForFrame(gpu::FrameData* frame);
unsigned int resolveVertexArrayHandle(u64 vertexBufferHandle);
unsigned int resolveVertexBufferHandle(u64 vertexBufferHandle);
void setInstancingAllowed(bool isAllowed);
void prepareDrawCommandRange(gpu::FrameData* frame, u32 startCmd, u32 endCmd);
unsigned int getSceneDepthSnapshot();
void flushDrawCommandRangeInternal(unsigned int vertexBuffer,
                                        unsigned int vertexArray,
                                        struct gpu::FrameData* frame,
                                        u32 startCmd, u32 endCmd,
                                        int winVpX, int winVpY,
                                        int winVpW, int winVpH);
} // namespace rainfall::gl

