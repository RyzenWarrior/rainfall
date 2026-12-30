#pragma once

#ifndef RAINFALL_GPU_H
#define RAINFALL_GPU_H

#include "dolphin/types.h"
#include "rainfall/render/gx_internal/shader.h"
#include <cstring>

namespace rainfall::gpu {
inline constexpr int kRingBufferSize = (32 * 1024 * 1024);
inline constexpr int kMaxDrawCommands = 65536;
} // namespace rainfall::gpu
namespace rainfall::gpu {
inline constexpr int kUniformBufferSize = (4 * 1024 * 1024);
inline constexpr int kRenderCommandBufferSize = (4 * 1024 * 1024);
inline constexpr int kMaxEfbCopies = 64;
inline constexpr int kFrameQueueDepth = 3;
inline constexpr int kTextureDestroyDelay = (2 * rainfall::gpu::kFrameQueueDepth + 2);
inline constexpr int kPeekzMax = 64;
} // namespace rainfall::gpu

namespace rainfall::gpu {
inline constexpr int kCacheVersion = 21;
} // namespace rainfall::gpu

namespace rainfall::gpu {
inline constexpr int kFixedVertexStride = 60;
inline constexpr u32 kBoneMask = 0xFFu;
inline constexpr int kTexmtxShift = 8;
inline constexpr int kTexmtxSlots = 6;
inline constexpr int kMaxTexmtxSlots = 10;
inline constexpr u32 kTexmtxIdentity = 0xFu;
inline constexpr int kMaxBoneMatrices = 20;
inline constexpr int kStateVtxDedupMax = 64;
} // namespace rainfall::gpu

#if defined(__APPLE__)
#define RF_GPU_MOTION_VECTORS 1
#else
#define RF_GPU_MOTION_VECTORS 0
#endif


namespace rainfall::gpu {
inline constexpr int kDrawUniformBlockLimit = 16384;
} // namespace rainfall::gpu
#if RF_GPU_MOTION_VECTORS
namespace rainfall::gpu {
inline constexpr int kMaxDrawInstances = 64;
} // namespace rainfall::gpu
#else
namespace rainfall::gpu {
inline constexpr int kMaxDrawInstances = 128;
} // namespace rainfall::gpu
#endif

namespace rainfall::gpu {
inline constexpr int kAttrPosition = 0;
inline constexpr int kAttrNormal = 1;
inline constexpr int kAttrColor0 = 2;
inline constexpr int kAttrColor1 = 3;
inline constexpr int kAttrTex0 = 4;
inline constexpr int kAttrTex1 = 5;
inline constexpr int kAttrTex2 = 6;
inline constexpr int kAttrTex3 = 7;
inline constexpr int kAttrTex4 = 8;
inline constexpr int kAttrTex5 = 9;
inline constexpr int kAttrTex6 = 10;
inline constexpr int kAttrTex7 = 11;
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct LightData {
    float pos[4];
    float dir[4];
    float color[4];
    float cosAtt[4];
    float distAtt[4];
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct VertUniforms {
    float projection[16];
    float modelView[16];
    float texMtx[10][16];
    float ptTexMtx[10][16];
    rainfall::gpu::LightData lights[8];
    float matColor[2][4];
    float ambColor[2][4];
    u32 lightMask[4];
    float normalMatrix[16];
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct DrawVtxUniforms {
    float modelView[16];
#if RF_GPU_MOTION_VECTORS
    float prevModelView[16];
#endif
    float normalMtx[3][4];
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct BoneVtxUniforms {
    float boneMtx[kMaxBoneMatrices][16];
#if RF_GPU_MOTION_VECTORS
    float prevBoneMtx[kMaxBoneMatrices][16];
    float prevProjection[16];
#endif
    u32   hasBones;
    u32   _pad[3];
    float boneNrmMtx[kMaxBoneMatrices][3][4];
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct StateVtxUniforms {
    float projection[16];
    float texMtx[10][16];
    float ptTexMtx[10][16];
    rainfall::gpu::LightData lights[8];
    float matColor[2][4];
    float ambColor[2][4];
    u32 lightMask[4];
    float time;
    float resolutionX;
    float resolutionY;
    float _timePad;
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct FragUniforms {
    float tevReg[4][4];
    float kColor[4][4];
    float matColor[2][4];
    float ambColor[2][4];
    float fogColor[4];
    float fogParams[4];
    float indTexMtx[3][4];
    float indTexMtxScale[3][4];
    float texCoordManual[4];
    float texSize[8][4];
    float time;
    float _timePad[3];
    float texCoordScale[8][4];
    float fogRangeK[3][4];
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct FragPaletteUniforms {
    float palette[256][4];
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct RenderState {
    u8 blendMode;
    u8 srcFactor;
    u8 dstFactor;
    u8 logicOp;
    u8 depthTest;
    u8 depthFunc;
    u8 depthWrite;
    u8 cullMode;
    u8 colorWrite;
    u8 alphaWrite;
    u8 dstAlphaEnabled;
    u8 depthClip;
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
inline constexpr u32 kPaletteSnapshotNone = 0xFFFFu;
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct TexBinding {
    void* texture;
    void* sampler;
    const void* sourceData;
    u16 width;
    u16 height;
    u8 wrapS;
    u8 wrapT;
    u8 minFilter;
    u8 magFilter;
    u8 format;
    u8 maxAniso;
    u16 tlutIdx;
    u16 paletteSnapshotIdx;
    u8 maxLOD;
    u8 biasClamp;
    u8 doEdgeLod;
    u8 indexedMemory;
    f32 minLOD;
    f32 maxLODFloat;
    f32 lodBias;
};

inline bool texBindingEqual(const TexBinding& a, const TexBinding& b) {
    return a.texture == b.texture && a.sampler == b.sampler && a.sourceData == b.sourceData &&
           a.width == b.width && a.height == b.height && a.wrapS == b.wrapS && a.wrapT == b.wrapT &&
           a.minFilter == b.minFilter && a.magFilter == b.magFilter && a.format == b.format &&
           a.maxAniso == b.maxAniso && a.tlutIdx == b.tlutIdx &&
           a.paletteSnapshotIdx == b.paletteSnapshotIdx && a.lodBias == b.lodBias &&
           a.indexedMemory == b.indexedMemory;
}
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct PaletteSnapshotHeader {
    u64 contentHash;
    u32 rgbaOffset;
    u16 numEntries;
    u8  format;
    u8  _pad;
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct Viewport {
    float x, y, w, h;
    float minDepth, maxDepth;
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct Scissor {
    s32 x, y, w, h;
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
inline constexpr u32 kClonedFromPrev = 0x01u;
inline constexpr u32 kHashFinalized = 0x02u;
inline constexpr u32 kSceneDepth = 0x04u;
inline constexpr u32 kTexbindingsOffsetNone = 0xFFFFFFFFu;
inline constexpr u32 kTexbindingsSlotStride = ((u32)(8u * sizeof(rainfall::gpu::TexBinding)));
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct DrawCommand {
    u32 vertexOffset;
    u32 vertexCount;
    u32 indexOffset;
    u32 indexCount;
    u64 vertexBufferHandle;
    u8 primitiveType;
    u8 numTexBindings;
    u8 orthographicProjection;
    u8 flags;
    u64 shaderHash;
    u32 shaderConfigOffset;
    u32 drawVtxUniformOffset;
    u32 boneVtxUniformOffset;
    u32 stateVtxUniformOffset;
    u32 fragUniformOffset;
    u32 fragPaletteUniformOffset;
    u32 texBindingsOffset;
    u64 pipelineKey;
    u64 texBindingsHash;
    void* resolvedPipeline;
    rainfall::gpu::RenderState renderState;
    rainfall::gpu::Viewport viewport;
    rainfall::gpu::Scissor scissor;
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct EFBCopyCmd {
    u32 afterCommandIndex;
    u16 srcX, srcY, srcW, srcH;
    u16 dstW, dstH;
    const void* destPtr;
    u8 clear;
    u8 isDepth;
    u8 nearestFilter;
    u8 isCtf;
    u8 clearR, clearG, clearB, clearA;
    u8 kind;
};
} // namespace rainfall::gpu

namespace rainfall::efb {
inline constexpr int kCopyKindTexture = 0;
inline constexpr int kCopyKindSaveColor = 1;
inline constexpr int kCopyKindRestoreColor = 2;
} // namespace rainfall::efb

namespace rainfall::gpu {
enum class RenderCommandOpcode {
    Invalid = 0,
    GxSetZmode,
    GxSetZcomploc,
    GxSetZtexture,
    GxSetBlendMode,
    GxSetColorUpdate,
    GxSetAlphaUpdate,
    GxSetDstAlpha,
    GxSetCullMode,
    GxSetTexCopySrc,
    GxSetTexCopyDst,
    GxSetCopyClear,
    GxSetVtxDesc,
    GxSetVtxDescv,
    GxClearVtxDesc,
    GxSetVtxAttrFmt,
    GxSetVtxAttrFmtv,
    GxSetArray,
    GxSetArrayNativeEndian,
    GxSetTexCoordGen2,
    GxSetNumTexGens,
    GxSetProjection,
    GxLoadPosMtxImm,
    GxLoadNrmMtxImm,
    GxLoadNrmMtxImm3x3,
    GxSetCurrentMtx,
    GxLoadTexMtxImm,
    GxSetViewport,
    GxSetScissor,
    GxSetClipMode,
    GxSetNumChans,
    GxSetChanCtrl,
    GxSetChanAmbColor,
    GxSetChanMatColor,
    GxLoadLightObjImm,
    GxSetFog,
    GxSetFogColor,
    GxSetFogRangeAdj,
    GxSetTevColorIn,
    GxSetTevAlphaIn,
    GxSetTevColorOp,
    GxSetTevAlphaOp,
    GxSetTevColor,
    GxSetTevColorS10,
    GxSetTevKcolor,
    GxSetTevKcolorSel,
    GxSetTevKalphaSel,
    GxSetTevSwapMode,
    GxSetTevSwapModeTable,
    GxSetTevOrder,
    GxSetNumTevStages,
    GxSetAlphaCompare,
    GxSetNumIndStages,
    GxSetIndTexOrder,
    GxSetIndTexCoordScale,
    GxSetIndTexMtx,
    GxSetTevDirect,
    GxSetTevIndirect,
    GxLoadTexObj,
    GxLoadTlut,
    GxCallDisplayList,
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct FrameData {
    u8* cpuBuffer;
    u32 cpuBufferCapacity;
    u32 cpuWriteOffset;

    u8* cpuIndexBuffer;
    u32 indexBufferCapacity;
    u32 indexWriteOffset;

    u8* uniformBuffer;
    u32 uniformBufferCapacity;
    u32 uniformWriteOffset;

    rainfall::gpu::DrawCommand* commands;
    u32 commandCapacity;
    u32 commandCount;
    u32 preMergeCommandCount;
    u32 postMergeCommandCount;

    rainfall::gpu::EFBCopyCmd efbCopies[kMaxEfbCopies];
    u32 efbCopyCount;

    u8* renderCommandBuffer;
    u32 renderCommandBufferCapacity;
    u32 renderCommandWriteOffset;

    u8* texBindingsPool;
    u32 texBindingsPoolCapacity;
    u32 texBindingsPoolWriteOffset;
    u32 cachedTexBindingsOffset;
    u8  cachedTexBindingsCount;
    u8  _texBindingsPad[3];

    u8* paletteArena;
    u32 paletteArenaCapacity;
    u32 paletteArenaWriteOffset;
    rainfall::gpu::PaletteSnapshotHeader* paletteSnapshots;
    u32 paletteSnapshotCount;
    u32 paletteSnapshotCapacity;

    u32 cachedDrawVtxOffset;
    u32 cachedBoneVtxOffset;
    u32 cachedStateVtxOffset;
    u32 stateVtxDedupOffsets[kStateVtxDedupMax];
    u64 stateVtxDedupHashes[kStateVtxDedupMax];
    u32 stateVtxDedupCount;
    u32 cachedFragOffset;
    u32 cachedShaderConfigOffset;
    u64 cachedShaderConfigHash;
    float clearColor[4];
    u8 needsDepthReadback;
    u8 peekZRequestCount;
    u8 _peekZPad[3];
    s16 peekZRequestX[kPeekzMax];
    s16 peekZRequestY[kPeekzMax];
    const void* readbackDest;  // EFB copy to read back to the CPU after this frame (or null)
    u16 readbackW;
    u16 readbackH;
    void* imguiDrawData;
    u8 mirrorMode;
    u8 viBlack;
};
} // namespace rainfall::gpu

namespace rainfall::gpu {
struct FrameTripleBuffer {
    rainfall::gpu::FrameData frames[kFrameQueueDepth];
    u32 cpuWriteIndex;
    u32 submitIndex;
    u32 gpuReadIndex;
};
} // namespace rainfall::gpu

namespace rainfall::gpu {

u64  hashBytes64(const void* data, u32 size, u64 seed);

int asyncPipelinePending();

void setMotionXformKey(u64 key);
u64  getMotionXformKey();
void motionXformBeginFrame();
void setMotionVelocityMRT(int enabled);
int  motionVelocityMRTEnabled();

u64 hashTexBindings(const TexBinding* texBindings, u8 numTexBindings);

} // namespace rainfall::gpu

namespace rainfall::frame {

void init(gpu::FrameData* frame, u32 ringSize, u32 uniformSize, u32 maxCommands);
void shutdown(gpu::FrameData* frame);
void reset(gpu::FrameData* frame);
void setClearColor(gpu::FrameData* frame, float r, float g, float b, float a);
u8* allocRenderCommandBytes(gpu::FrameData* frame, u32 size);
void growRenderCommand(gpu::FrameData* frame, u32 needed);

static inline void pushByte(gpu::FrameData* frame, u8 value) {
    if (!frame || !frame->renderCommandBuffer) return;
    if (frame->renderCommandWriteOffset + 1 > frame->renderCommandBufferCapacity) {
        growRenderCommand(frame, frame->renderCommandWriteOffset + 1);
        if (!frame->renderCommandBuffer ||
            frame->renderCommandWriteOffset + 1 > frame->renderCommandBufferCapacity) {
            return;
        }
    }
    frame->renderCommandBuffer[frame->renderCommandWriteOffset++] = value;
}

static inline void pushBytes(gpu::FrameData* frame, const void* data, u32 size) {
    if (!frame || !frame->renderCommandBuffer || !data || size == 0) return;
    if (frame->renderCommandWriteOffset + size > frame->renderCommandBufferCapacity) {
        growRenderCommand(frame, frame->renderCommandWriteOffset + size);
        if (!frame->renderCommandBuffer ||
            frame->renderCommandWriteOffset + size > frame->renderCommandBufferCapacity) {
            return;
        }
    }
    memcpy(frame->renderCommandBuffer + frame->renderCommandWriteOffset, data, size);
    frame->renderCommandWriteOffset += size;
}

u8*  allocVertices(gpu::FrameData* frame, u32 numVerts, u32* outOffset);
void trimVertices(gpu::FrameData* frame, u32 reservedVerts, u32 actualVerts);
u32* allocIndices(gpu::FrameData* frame, u32 numIndices, u32* outByteOffset);
void trimIndices(gpu::FrameData* frame, u32 reservedIndices, u32 actualIndices);
void setLastDrawIndexed(gpu::FrameData* frame, u32 indexByteOffset, u32 indexCount);
void addDrawCommand(gpu::FrameData* frame,
                               u64 vertexBufferHandle,
                               u32 vertexOffset, u32 vertexCount, u8 primitiveType,
                               u64 shaderHash,
                               const shader::Config* shaderConfig,
                               const gpu::DrawVtxUniforms* drawVtxUniforms,
                               const gpu::BoneVtxUniforms* boneVtxUniforms,
                               int boneVtxDirty,
                               const gpu::StateVtxUniforms* stateVtxUniforms,
                               int stateVtxDirty,
                               const gpu::FragUniforms* fragUniforms,
                               int fragDirty,
                               const gpu::FragPaletteUniforms* fragPaletteUniforms,
                               const gpu::RenderState* renderState,
                               const gpu::TexBinding* texBindings, u8 numTexBindings,
                               const gpu::Viewport* viewport, const gpu::Scissor* scissor,
                               u8 orthographicProjection,
                               u64 cachedPipelineKey);

void addDrawCommandClone(gpu::FrameData* frame,
                                    u64 vertexBufferHandle,
                                    u32 vertexOffset, u32 vertexCount,
                                    u8 primitiveType);

u16 snapshotPalette(gpu::FrameData* frame, const u8* rgba, u16 numEntries, u8 format);
const u8* getPaletteSnapshot(const gpu::FrameData* frame, u16 idx,
                                       u8* outFormat, u16* outEntries, u64* outHash);
void* decodeTexBinding(const gpu::FrameData* frame, const gpu::TexBinding& binding, bool* outIsEFB);

void finalizeCommands(gpu::FrameData* frame);

gpu::FrameData* getData(gpu::FrameData* frame);
u32 mergeCommands(gpu::FrameData* frame);
void tripleBufferInit(gpu::FrameTripleBuffer* tripleBuffer,
                                 u32 ringSize, u32 uniformSize, u32 maxCommands);
void tripleBufferShutdown(gpu::FrameTripleBuffer* tripleBuffer);

} // namespace rainfall::frame

#endif
