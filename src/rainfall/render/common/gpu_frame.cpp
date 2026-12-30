#include "rainfall/render/gpu/gpu.h"
#include "rainfall/render/backend.h"
#include "rainfall/render/texture/texture_cache.h"
#include "rainfall/render/gpu/rf_overflow_log.h"
#include "rainfall/heap_diag.h"
#include "rainfall/log.h"
#include <cstring>
#include <thread>
#include <chrono>
#include <cstdlib>
#include <atomic>
#include <algorithm>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include "cpu_track.h"

#ifndef RF_GPU_STATE_VTX_DEDUP
#define RF_GPU_STATE_VTX_DEDUP 0
#endif
#include "rainfall/render/common/gpu_threaded_internal.h"

rainfall::OverflowStats g_rfOverflowStats = {};

namespace rainfall::renderthread {
std::atomic<unsigned int> g_rfAsyncPipelineBuilds { 0 };

static int s_motionVelocityMRT = 0;
} // namespace rainfall::renderthread


namespace rainfall::gpu {

int asyncPipelinePending() {
    return rainfall::renderthread::g_rfAsyncPipelineBuilds.load(std::memory_order_relaxed) != 0 ? 1 : 0;
}

void setMotionVelocityMRT(int enabled) { rainfall::renderthread::s_motionVelocityMRT = enabled ? 1 : 0; }
int motionVelocityMRTEnabled() { return rainfall::renderthread::s_motionVelocityMRT; }

} // namespace rainfall::gpu

namespace rainfall::renderthread {
std::atomic<unsigned int> g_rfRenderThreadFramesDone { 0 };
std::atomic<unsigned int> g_rfRenderThreadFramesSubmitted { 0 };
std::atomic<bool> g_rfRenderThreadActive { false };

static std::mutex s_rfRenderThreadIdleMutex;
static std::condition_variable s_rfRenderThreadIdleCv;
} // namespace rainfall::renderthread


namespace rainfall::renderthread {
unsigned int framesDone() {
    return g_rfRenderThreadFramesDone.load(std::memory_order_acquire);
}

unsigned int framesSubmitted() {
    return g_rfRenderThreadFramesSubmitted.load(std::memory_order_acquire);
}

void noteFrameSubmitted() {
    g_rfRenderThreadFramesSubmitted.fetch_add(1, std::memory_order_release);
}

void noteFrameDone() {
    {
        std::lock_guard<std::mutex> lock(s_rfRenderThreadIdleMutex);
        g_rfRenderThreadFramesDone.fetch_add(1, std::memory_order_release);
    }
    s_rfRenderThreadIdleCv.notify_all();
}

void noteRenderThreadActive(bool active) {
    {
        std::lock_guard<std::mutex> lock(s_rfRenderThreadIdleMutex);
        g_rfRenderThreadActive.store(active, std::memory_order_release);
    }
    s_rfRenderThreadIdleCv.notify_all();
}

bool waitIdle(unsigned int timeoutMs) {
    const unsigned int target = g_rfRenderThreadFramesSubmitted.load(std::memory_order_acquire);
    auto isIdle = [target]() {
        return !g_rfRenderThreadActive.load(std::memory_order_acquire) ||
               (int)(g_rfRenderThreadFramesDone.load(std::memory_order_acquire) - target) >= 0;
    };
    if (isIdle()) {
        return true;
    }

    std::unique_lock<std::mutex> lock(s_rfRenderThreadIdleMutex);
    if (s_rfRenderThreadIdleCv.wait_for(lock, std::chrono::milliseconds(timeoutMs), isIdle)) {
        return true;
    }

    static unsigned int s_timeoutCount = 0;
    if ((s_timeoutCount++ % 16) == 0) {
        rainfall::logging::warn("render", "renderthread::waitIdle TIMED OUT (submitted=%u done=%u); "
                "the render thread may still be reading game memory",
                target, g_rfRenderThreadFramesDone.load(std::memory_order_acquire));
    }
    return false;
}
} // namespace rainfall::renderthread


namespace rainfall::gpu {

static inline u64 hashMix64(u64 value) {
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdULL;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ULL;
    value ^= value >> 33;
    return value;
}

u64 hashBytes64(const void* data, u32 size, u64 seed) {
    const u8* bytes = (const u8*)data;
    u64 hash = seed ^ size;

    const u32 chunkCount = size >> 3;
    for (u32 i = 0; i < chunkCount; i++) {
        u64 chunk;
        memcpy(&chunk, bytes + (i << 3), sizeof(chunk));
        hash ^= chunk;
        hash *= 0x100000001b3ULL;
    }

    const u32 tail = size & 7u;
    if (tail) {
        u64 tailValue = 0;
        memcpy(&tailValue, bytes + (chunkCount << 3), tail);
        hash ^= tailValue;
        hash *= 0x100000001b3ULL;
    }

    return hashMix64(hash);
}

u64 hashTexBindings(const TexBinding* texBindings, u8 numTexBindings) {
    if (!texBindings || numTexBindings == 0) {
        return 0;
    }
    return hashBytes64(texBindings,
                            (u32)numTexBindings * (u32)sizeof(TexBinding),
                            0xcbf29ce484222325ULL ^ numTexBindings);
}

} // namespace rainfall::gpu

namespace rainfall::frame {

#if defined(__SWITCH__)
inline constexpr u32 kTexbindingsPoolInitialCapacity = (64u * 1024u);
inline constexpr u32 kPaletteArenaInitialCapacity = (64u * 1024u);
#else
inline constexpr u32 kTexbindingsPoolInitialCapacity = (256u * 1024u);
inline constexpr u32 kPaletteArenaInitialCapacity = (256u * 1024u);
#endif
inline constexpr u32 kPaletteSnapshotsInitialCount = 256u;
inline constexpr u32 kPaletteMaxEntries = 16384u;

void init(gpu::FrameData* frame, u32 ringSize, u32 uniformSize, u32 maxCommands) {
    memset(frame, 0, sizeof(*frame));

    frame->cpuBufferCapacity = ringSize;
    frame->cpuBuffer = (u8*)malloc(frame->cpuBufferCapacity);
    if (!frame->cpuBuffer) {
        frame->cpuBufferCapacity = 0;
        return;
    }

    frame->indexBufferCapacity = ringSize / 4;
    frame->cpuIndexBuffer = (u8*)malloc(frame->indexBufferCapacity);
    if (!frame->cpuIndexBuffer) {
        free(frame->cpuBuffer);
        frame->cpuBuffer = nullptr;
        frame->cpuBufferCapacity = 0;
        return;
    }

    frame->uniformBufferCapacity = uniformSize;
    frame->uniformBuffer = (u8*)malloc(frame->uniformBufferCapacity);
    if (!frame->uniformBuffer) {
        free(frame->cpuBuffer);
        frame->cpuBuffer = nullptr;
        frame->cpuBufferCapacity = 0;
        return;
    }

    frame->commandCapacity = maxCommands;
    frame->commands = (gpu::DrawCommand*)malloc(frame->commandCapacity * sizeof(gpu::DrawCommand));
    if (!frame->commands) {
        free(frame->cpuBuffer);
        free(frame->uniformBuffer);
        frame->cpuBuffer = nullptr;
        frame->cpuBufferCapacity = 0;
        frame->uniformBuffer = nullptr;
        frame->uniformBufferCapacity = 0;
        return;
    }

    frame->renderCommandBufferCapacity = gpu::kRenderCommandBufferSize;
    frame->renderCommandBuffer = (u8*)malloc(frame->renderCommandBufferCapacity);
    if (!frame->renderCommandBuffer) {
        free(frame->commands);
        free(frame->cpuBuffer);
        free(frame->uniformBuffer);
        frame->commands = nullptr;
        frame->commandCapacity = 0;
        frame->cpuBuffer = nullptr;
        frame->cpuBufferCapacity = 0;
        frame->uniformBuffer = nullptr;
        frame->uniformBufferCapacity = 0;
        return;
    }

    frame->texBindingsPoolCapacity = kTexbindingsPoolInitialCapacity;
    frame->texBindingsPool = (u8*)malloc(frame->texBindingsPoolCapacity);
    if (!frame->texBindingsPool) {
        free(frame->renderCommandBuffer);
        free(frame->commands);
        free(frame->cpuBuffer);
        free(frame->uniformBuffer);
        frame->renderCommandBuffer = nullptr;
        frame->renderCommandBufferCapacity = 0;
        frame->commands = nullptr;
        frame->commandCapacity = 0;
        frame->cpuBuffer = nullptr;
        frame->cpuBufferCapacity = 0;
        frame->uniformBuffer = nullptr;
        frame->uniformBufferCapacity = 0;
        return;
    }
    frame->texBindingsPoolWriteOffset = 0;
    frame->cachedTexBindingsOffset = gpu::kTexbindingsOffsetNone;
    frame->cachedTexBindingsCount = 0;

    frame->paletteArenaCapacity = kPaletteArenaInitialCapacity;
    frame->paletteArena = (u8*)malloc(frame->paletteArenaCapacity);
    frame->paletteArenaWriteOffset = 0;
    frame->paletteSnapshotCapacity = kPaletteSnapshotsInitialCount;
    frame->paletteSnapshots = (gpu::PaletteSnapshotHeader*)malloc(
        frame->paletteSnapshotCapacity * sizeof(gpu::PaletteSnapshotHeader));
    frame->paletteSnapshotCount = 0;
    if (!frame->paletteArena || !frame->paletteSnapshots) {
        free(frame->paletteArena);
        free(frame->paletteSnapshots);
        frame->paletteArena = nullptr;
        frame->paletteSnapshots = nullptr;
        frame->paletteArenaCapacity = 0;
        frame->paletteSnapshotCapacity = 0;
    }
}

void shutdown(gpu::FrameData* frame) {
    free(frame->cpuBuffer);
    free(frame->cpuIndexBuffer);
    free(frame->uniformBuffer);
    free(frame->commands);
    free(frame->renderCommandBuffer);
    free(frame->texBindingsPool);
    free(frame->paletteArena);
    free(frame->paletteSnapshots);
    memset(frame, 0, sizeof(*frame));
}

void reset(gpu::FrameData* frame) {
    frame->cpuWriteOffset = 0;
    frame->indexWriteOffset = 0;
    frame->uniformWriteOffset = 0;
    frame->commandCount = 0;
    frame->preMergeCommandCount = 0;
    frame->postMergeCommandCount = 0;
    frame->efbCopyCount = 0;
    frame->renderCommandWriteOffset = 0;
    frame->texBindingsPoolWriteOffset = 0;
    frame->cachedTexBindingsOffset = gpu::kTexbindingsOffsetNone;
    frame->cachedTexBindingsCount = 0;
    frame->cachedDrawVtxOffset = 0xFFFFFFFF;
    frame->cachedBoneVtxOffset = 0xFFFFFFFF;
    frame->cachedStateVtxOffset = 0xFFFFFFFF;
    frame->stateVtxDedupCount = 0;
    frame->cachedFragOffset = 0xFFFFFFFF;
    frame->cachedShaderConfigOffset = 0xFFFFFFFF;
    frame->cachedShaderConfigHash = 0;
    frame->paletteArenaWriteOffset = 0;
    frame->paletteSnapshotCount = 0;
    frame->clearColor[0] = 0.0f;
    frame->clearColor[1] = 0.0f;
    frame->clearColor[2] = 0.0f;
    frame->clearColor[3] = 1.0f;
    frame->needsDepthReadback = 0;
    frame->peekZRequestCount = 0;
    frame->readbackDest = nullptr;
    frame->readbackW = 0;
    frame->readbackH = 0;
    frame->imguiDrawData = nullptr;
    frame->mirrorMode = 0;
    frame->viBlack = 0;
}

#if RF_GPU_STATE_VTX_DEDUP
static u32 frameFindStateVtx(const gpu::FrameData* frame, const void* src, u64 hash) {
    for (u32 i = 0; i < frame->stateVtxDedupCount; i++) {
        if (frame->stateVtxDedupHashes[i] != hash) continue;
        const u32 off = frame->stateVtxDedupOffsets[i];
        if (memcmp(frame->uniformBuffer + off, src, sizeof(gpu::StateVtxUniforms)) == 0) {
            return off;
        }
    }
    return 0xFFFFFFFF;
}

static void frameRecordStateVtx(gpu::FrameData* frame, u32 offset, u64 hash) {
    if (frame->stateVtxDedupCount >= gpu::kStateVtxDedupMax) return;
    frame->stateVtxDedupOffsets[frame->stateVtxDedupCount] = offset;
    frame->stateVtxDedupHashes[frame->stateVtxDedupCount] = hash;
    frame->stateVtxDedupCount++;
}
#endif

static u32 frameAllocTexBindings(gpu::FrameData* frame,
                                      const gpu::TexBinding* src,
                                      u8 numTexBindings) {
    if (!frame || !src || numTexBindings == 0) {
        return gpu::kTexbindingsOffsetNone;
    }

    if (frame->cachedTexBindingsOffset != gpu::kTexbindingsOffsetNone &&
        frame->cachedTexBindingsCount == numTexBindings) {
        const u8* prev = frame->texBindingsPool + frame->cachedTexBindingsOffset;
        if (memcmp(prev, src, (size_t)numTexBindings * sizeof(gpu::TexBinding)) == 0) {
            return frame->cachedTexBindingsOffset;
        }
    }

    if (frame->texBindingsPoolWriteOffset + gpu::kTexbindingsSlotStride >
        frame->texBindingsPoolCapacity) {
        u32 newCap = frame->texBindingsPoolCapacity;
        while (newCap < frame->texBindingsPoolWriteOffset + gpu::kTexbindingsSlotStride) {
            newCap *= 2;
        }
        u8* newBuf = (u8*)realloc(frame->texBindingsPool, newCap);
        if (!newBuf) {
            g_rfOverflowStats.texBindingsAllocFail++;
            RF_OVERFLOW_WARN("texBindings pool realloc failed: newCap=%u (textures unbound)", newCap);
            return gpu::kTexbindingsOffsetNone;
        }
        frame->texBindingsPool = newBuf;
        frame->texBindingsPoolCapacity = newCap;
    }

    const u32 offset = frame->texBindingsPoolWriteOffset;
    u8* dst = frame->texBindingsPool + offset;
    const u32 activeBytes = (u32)numTexBindings * (u32)sizeof(gpu::TexBinding);
    memcpy(dst, src, activeBytes);
    if (activeBytes < gpu::kTexbindingsSlotStride) {
        memset(dst + activeBytes, 0, gpu::kTexbindingsSlotStride - activeBytes);
    }

    frame->texBindingsPoolWriteOffset += gpu::kTexbindingsSlotStride;
    frame->cachedTexBindingsOffset = offset;
    frame->cachedTexBindingsCount = numTexBindings;
    return offset;
}

u16 snapshotPalette(gpu::FrameData* frame, const u8* rgba, u16 numEntries, u8 format) {
    if (!frame || !frame->paletteArena || !frame->paletteSnapshots || !rgba || numEntries == 0) {
        return gpu::kPaletteSnapshotNone;
    }
    if (numEntries > kPaletteMaxEntries) {
        numEntries = (u16)kPaletteMaxEntries;
    }

    const u32 bytes = (u32)numEntries * 4u;
    const u64 contentHash = rainfall::gpu::hashBytes64(rgba, bytes, 0x9e3779b97f4a7c15ULL ^ numEntries);

    for (u32 i = 0; i < frame->paletteSnapshotCount; i++) {
        const gpu::PaletteSnapshotHeader& h = frame->paletteSnapshots[i];
        if (h.contentHash == contentHash && h.numEntries == numEntries && h.format == format) {
            return (u16)i;
        }
    }

    if (frame->paletteSnapshotCount >= gpu::kPaletteSnapshotNone) {
        return gpu::kPaletteSnapshotNone;
    }

    if (frame->paletteArenaWriteOffset + bytes > frame->paletteArenaCapacity) {
        u32 newCap = frame->paletteArenaCapacity ? frame->paletteArenaCapacity : bytes;
        while (newCap < frame->paletteArenaWriteOffset + bytes) newCap *= 2;
        u8* newBuf = (u8*)realloc(frame->paletteArena, newCap);
        if (!newBuf) {
            return gpu::kPaletteSnapshotNone;
        }
        frame->paletteArena = newBuf;
        frame->paletteArenaCapacity = newCap;
    }

    if (frame->paletteSnapshotCount >= frame->paletteSnapshotCapacity) {
        u32 newCap = frame->paletteSnapshotCapacity ? frame->paletteSnapshotCapacity * 2 : 64u;
        gpu::PaletteSnapshotHeader* newArr = (gpu::PaletteSnapshotHeader*)realloc(
            frame->paletteSnapshots, newCap * sizeof(gpu::PaletteSnapshotHeader));
        if (!newArr) {
            return gpu::kPaletteSnapshotNone;
        }
        frame->paletteSnapshots = newArr;
        frame->paletteSnapshotCapacity = newCap;
    }

    const u32 rgbaOffset = frame->paletteArenaWriteOffset;
    memcpy(frame->paletteArena + rgbaOffset, rgba, bytes);
    frame->paletteArenaWriteOffset += bytes;

    const u16 idx = (u16)frame->paletteSnapshotCount;
    gpu::PaletteSnapshotHeader& h = frame->paletteSnapshots[idx];
    h.contentHash = contentHash;
    h.rgbaOffset = rgbaOffset;
    h.numEntries = numEntries;
    h.format = format;
    h._pad = 0;
    frame->paletteSnapshotCount++;
    return idx;
}

const u8* getPaletteSnapshot(const gpu::FrameData* frame, u16 idx,
                                       u8* outFormat, u16* outEntries, u64* outHash) {
    if (!frame || !frame->paletteSnapshots || idx >= frame->paletteSnapshotCount) {
        return nullptr;
    }
    const gpu::PaletteSnapshotHeader& h = frame->paletteSnapshots[idx];
    if (outFormat) *outFormat = h.format;
    if (outEntries) *outEntries = h.numEntries;
    if (outHash) *outHash = h.contentHash;
    return frame->paletteArena + h.rgbaOffset;
}

void* decodeTexBinding(const gpu::FrameData* frame, const gpu::TexBinding& binding, bool* outIsEFB) {
    if (binding.indexedMemory) {
        return g_rfTextureCache.getOrDecodeIndexed(
            binding.sourceData, binding.width, binding.height, binding.format, binding.wrapS,
            binding.wrapT, binding.minFilter, binding.magFilter, binding.maxLOD, outIsEFB);
    }
    u8 snapFmt = 0;
    u16 snapEntries = 0;
    u64 snapHash = 0;
    const u8* snapRGBA = nullptr;
    if (binding.paletteSnapshotIdx != gpu::kPaletteSnapshotNone) {
        snapRGBA = getPaletteSnapshot(frame, binding.paletteSnapshotIdx, &snapFmt, &snapEntries, &snapHash);
    }
    if (snapRGBA) {
        return g_rfTextureCache.getOrDecodeWithPalette(
            binding.sourceData, binding.width, binding.height, binding.format, binding.wrapS,
            binding.wrapT, binding.minFilter, binding.magFilter, snapRGBA, snapFmt, snapEntries,
            snapHash, binding.maxLOD, outIsEFB, nullptr, binding.tlutIdx);
    }
    return g_rfTextureCache.getOrDecode(
        binding.sourceData, binding.width, binding.height, binding.format, binding.wrapS,
        binding.wrapT, binding.minFilter, binding.magFilter, binding.tlutIdx, binding.maxLOD,
        outIsEFB);
}

void setClearColor(gpu::FrameData* frame, float r, float g, float b, float a) {
    if (!frame) return;
    frame->clearColor[0] = r;
    frame->clearColor[1] = g;
    frame->clearColor[2] = b;
    frame->clearColor[3] = a;
}

void growRenderCommand(gpu::FrameData* frame, u32 needed) {
    if (!frame || needed == 0) {
        return;
    }
    if (needed > (256u * 1024 * 1024)) {
        g_rfOverflowStats.renderCommandGrowFail++;
        RF_OVERFLOW_WARN("renderCommandBuffer grow refused: needed=%u > 256MB cap", needed);
        return;
    }
    u32 newCap = frame->renderCommandBufferCapacity;
    if (newCap == 0) {
        newCap = gpu::kRenderCommandBufferSize;
    }
    u32 prevCap = 0;
    while (newCap < needed) {
        if (newCap <= prevCap) {
            g_rfOverflowStats.renderCommandGrowFail++;
            RF_OVERFLOW_WARN("renderCommandBuffer grow stuck: needed=%u cap=%u",
                             needed, frame->renderCommandBufferCapacity);
            return;
        }
        prevCap = newCap;
        newCap *= 2;
    }
    u8* newBuf = (u8*)realloc(frame->renderCommandBuffer, newCap);
    if (!newBuf) {
        g_rfOverflowStats.renderCommandGrowFail++;
        RF_OVERFLOW_WARN("renderCommandBuffer realloc failed: newCap=%u", newCap);
        return;
    }
    frame->renderCommandBuffer = newBuf;
    frame->renderCommandBufferCapacity = newCap;
}

u8* allocRenderCommandBytes(gpu::FrameData* frame, u32 size) {
    if (!frame || !frame->renderCommandBuffer || size == 0) {
        return nullptr;
    }
    if (frame->renderCommandWriteOffset + size > frame->renderCommandBufferCapacity) {
        growRenderCommand(frame, frame->renderCommandWriteOffset + size);
        if (!frame->renderCommandBuffer ||
            frame->renderCommandWriteOffset + size > frame->renderCommandBufferCapacity) {
            return nullptr;
        }
    }
    u8* ptr = frame->renderCommandBuffer + frame->renderCommandWriteOffset;
    frame->renderCommandWriteOffset += size;
    return ptr;
}

u8* allocVertices(gpu::FrameData* frame, u32 numVerts, u32* outOffset) {
    u32 size = numVerts * gpu::kFixedVertexStride;

    if (frame->cpuWriteOffset + size > frame->cpuBufferCapacity) {
        const u32 kMaxVertexRing = gpu::kRingBufferSize;
        u32 need = frame->cpuWriteOffset + size;
        if (need > kMaxVertexRing) {
            g_rfOverflowStats.vertexRingExhausted++;
            RF_OVERFLOW_WARN("vertex ring exhausted: used=%u cap=%u need=%u (draw dropped)",
                             frame->cpuWriteOffset, frame->cpuBufferCapacity, size);
            return nullptr;
        }
        u32 newCap = frame->cpuBufferCapacity ? frame->cpuBufferCapacity : (1024u * 1024u);
        while (newCap < need) {
            if (newCap >= kMaxVertexRing / 2u) {
                newCap = kMaxVertexRing;
                break;
            }
            newCap *= 2u;
        }
        u8* newBuf = (u8*)realloc(frame->cpuBuffer, newCap);
        if (!newBuf) {
            g_rfOverflowStats.vertexRingGrowFail++;
            RF_OVERFLOW_WARN("vertex ring grow failed: need=%u newCap=%u", size, newCap);
            return nullptr;
        }
        frame->cpuBuffer = newBuf;
        frame->cpuBufferCapacity = newCap;
    }

    *outOffset = frame->cpuWriteOffset;
    u8* ptr = frame->cpuBuffer + frame->cpuWriteOffset;

    frame->cpuWriteOffset += size;
    return ptr;
}

void trimVertices(gpu::FrameData* frame, u32 reservedVerts, u32 actualVerts) {
    u32 trimBytes = (reservedVerts - actualVerts) * gpu::kFixedVertexStride;
    if (trimBytes > 0 && frame->cpuWriteOffset >= trimBytes)
        frame->cpuWriteOffset -= trimBytes;
}

u32* allocIndices(gpu::FrameData* frame, u32 numIndices, u32* outByteOffset) {
    u32 size = numIndices * 4;

    if (frame->indexWriteOffset + size > frame->indexBufferCapacity) {
        if (frame->indexWriteOffset == 0) {
            u32 newCap = frame->indexBufferCapacity;
            while (newCap < size) newCap *= 2;
            u8* newBuf = (u8*)realloc(frame->cpuIndexBuffer, newCap);
            if (!newBuf) {
                g_rfOverflowStats.vertexRingGrowFail++;
                RF_OVERFLOW_WARN("index ring grow failed: need=%u newCap=%u", size, newCap);
                return nullptr;
            }
            frame->cpuIndexBuffer = newBuf;
            frame->indexBufferCapacity = newCap;
        } else {
            g_rfOverflowStats.vertexRingExhausted++;
            RF_OVERFLOW_WARN("index ring exhausted mid-frame: used=%u cap=%u need=%u (draw dropped)",
                             frame->indexWriteOffset, frame->indexBufferCapacity, size);
            return nullptr;
        }
    }

    *outByteOffset = frame->indexWriteOffset;
    u32* ptr = (u32*)(frame->cpuIndexBuffer + frame->indexWriteOffset);

    frame->indexWriteOffset += size;
    return ptr;
}

void trimIndices(gpu::FrameData* frame, u32 reservedIndices, u32 actualIndices) {
    u32 trimBytes = (reservedIndices - actualIndices) * 4;
    if (trimBytes > 0 && frame->indexWriteOffset >= trimBytes)
        frame->indexWriteOffset -= trimBytes;
}

void setLastDrawIndexed(gpu::FrameData* frame, u32 indexByteOffset, u32 indexCount) {
    if (!frame || frame->commandCount == 0) return;
    gpu::DrawCommand& cmd = frame->commands[frame->commandCount - 1];
    cmd.indexOffset = indexByteOffset;
    cmd.indexCount = indexCount;
}

static u32 frameAllocUniform(gpu::FrameData* frame, u32 size) {
    u32 aligned = (size + 15) & ~15u;
    if (frame->uniformWriteOffset + aligned > frame->uniformBufferCapacity) {
        u32 newCap = frame->uniformBufferCapacity;
        while (newCap < frame->uniformWriteOffset + aligned) newCap *= 2;
        u8* newBuf = (u8*)realloc(frame->uniformBuffer, newCap);
        if (!newBuf) {
            g_rfOverflowStats.uniformAllocFail++;
            RF_OVERFLOW_WARN("uniform buffer realloc failed: newCap=%u (draw dropped)", newCap);
            return 0xFFFFFFFF;
        }
        frame->uniformBuffer = newBuf;
        frame->uniformBufferCapacity = newCap;
    }
    u32 offset = frame->uniformWriteOffset;
    frame->uniformWriteOffset += aligned;
    return offset;
}

static bool frameEnsureDrawCommandCapacity(gpu::FrameData* frame) {
    if (!frame) {
        return false;
    }
    if (frame->commandCount < frame->commandCapacity) {
        return true;
    }
    constexpr u32 kMaxDrawCommands = 131072u;
    if (frame->commandCapacity >= kMaxDrawCommands) {
        g_rfOverflowStats.drawCommandArrayFull++;
        RF_OVERFLOW_WARN("draw command array full: cap=%u (draw dropped)",
                         frame->commandCapacity);
        return false;
    }
    u32 newCap = frame->commandCapacity ? frame->commandCapacity * 2u : 1024u;
    if (newCap > kMaxDrawCommands) {
        newCap = kMaxDrawCommands;
    }
    gpu::DrawCommand* grown =
        (gpu::DrawCommand*)realloc(frame->commands, newCap * sizeof(gpu::DrawCommand));
    if (!grown) {
        g_rfOverflowStats.drawCommandArrayFull++;
        RF_OVERFLOW_WARN("draw command array grow failed: cap=%u (draw dropped)",
                         frame->commandCapacity);
        return false;
    }
    frame->commands = grown;
    frame->commandCapacity = newCap;
    return true;
}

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
                               u64 cachedPipelineKey) {
    if (!frameEnsureDrawCommandCapacity(frame)) {
        return;
    }

    u32 shaderConfigOff = 0xFFFFFFFF;
    if (shaderHash != 0 && shaderConfig) {
        if (frame->cachedShaderConfigOffset != 0xFFFFFFFF &&
            frame->cachedShaderConfigHash == shaderHash) {
            shaderConfigOff = frame->cachedShaderConfigOffset;
        } else {
            shaderConfigOff = frameAllocUniform(frame, sizeof(shader::Config));
            if (shaderConfigOff == 0xFFFFFFFF) return;
            memcpy(frame->uniformBuffer + shaderConfigOff, shaderConfig, sizeof(shader::Config));
            frame->cachedShaderConfigOffset = shaderConfigOff;
            frame->cachedShaderConfigHash = shaderHash;
        }
    }

    u32 drawOff;
    if (drawVtxUniforms && frame->cachedDrawVtxOffset != 0xFFFFFFFF) {
        const void* prev = frame->uniformBuffer + frame->cachedDrawVtxOffset;
        if (memcmp(prev, drawVtxUniforms, sizeof(gpu::DrawVtxUniforms)) == 0) {
            drawOff = frame->cachedDrawVtxOffset;
        } else {
            drawOff = frameAllocUniform(frame, sizeof(gpu::DrawVtxUniforms));
            if (drawOff == 0xFFFFFFFF) return;
            memcpy(frame->uniformBuffer + drawOff, drawVtxUniforms, sizeof(gpu::DrawVtxUniforms));
            frame->cachedDrawVtxOffset = drawOff;
        }
    } else {
        drawOff = frameAllocUniform(frame, sizeof(gpu::DrawVtxUniforms));
        if (drawOff == 0xFFFFFFFF) return;
        if (drawVtxUniforms) {
            memcpy(frame->uniformBuffer + drawOff, drawVtxUniforms, sizeof(gpu::DrawVtxUniforms));
        } else {
            gpu::DrawVtxUniforms* du = (gpu::DrawVtxUniforms*)(frame->uniformBuffer + drawOff);
            memset(du, 0, sizeof(gpu::DrawVtxUniforms));
            du->modelView[0] = du->modelView[5] = du->modelView[10] = du->modelView[15] = 1.0f;
            du->normalMtx[0][0] = du->normalMtx[1][1] = du->normalMtx[2][2] = 1.0f;
        }
        frame->cachedDrawVtxOffset = drawOff;
    }

    u32 boneOff = 0xFFFFFFFFu;
    if (boneVtxUniforms) {
        if (!boneVtxDirty && frame->cachedBoneVtxOffset != 0xFFFFFFFFu) {
            boneOff = frame->cachedBoneVtxOffset;
        } else {
            boneOff = frameAllocUniform(frame, sizeof(gpu::BoneVtxUniforms));
            if (boneOff == 0xFFFFFFFFu) return;
            memcpy(frame->uniformBuffer + boneOff, boneVtxUniforms, sizeof(gpu::BoneVtxUniforms));
            frame->cachedBoneVtxOffset = boneOff;
        }
    }

    u32 stateOff = 0xFFFFFFFF;
#if RF_GPU_STATE_VTX_DEDUP
    u64 stateHash = 0;
#endif
    if (!stateVtxDirty && frame->cachedStateVtxOffset != 0xFFFFFFFF) {
        stateOff = frame->cachedStateVtxOffset;
    }
    else if (stateVtxUniforms && frame->cachedStateVtxOffset != 0xFFFFFFFF &&
               memcmp(frame->uniformBuffer + frame->cachedStateVtxOffset,
                      stateVtxUniforms, sizeof(gpu::StateVtxUniforms)) == 0) {
        stateOff = frame->cachedStateVtxOffset;
    }
#if RF_GPU_STATE_VTX_DEDUP
    else if (stateVtxUniforms) {
        stateHash = hashBytes64(stateVtxUniforms, sizeof(gpu::StateVtxUniforms),
                                     0x9e3779b97f4a7c15ULL);
        stateOff = frameFindStateVtx(frame, stateVtxUniforms, stateHash);
        if (stateOff != 0xFFFFFFFF) {
            frame->cachedStateVtxOffset = stateOff;
        }
    }
#endif

    if (stateOff == 0xFFFFFFFF) {
        stateOff = frameAllocUniform(frame, sizeof(gpu::StateVtxUniforms));
        if (stateOff == 0xFFFFFFFF) return;
        if (stateVtxUniforms) {
            memcpy(frame->uniformBuffer + stateOff, stateVtxUniforms, sizeof(gpu::StateVtxUniforms));
#if RF_GPU_STATE_VTX_DEDUP
            frameRecordStateVtx(frame, stateOff, stateHash);
#endif
        } else {
            gpu::StateVtxUniforms* su = (gpu::StateVtxUniforms*)(frame->uniformBuffer + stateOff);
            memset(su, 0, sizeof(gpu::StateVtxUniforms));
            su->projection[0] = su->projection[5] = su->projection[10] = su->projection[15] = 1.0f;
            for (int i = 0; i < 10; i++) {
                su->texMtx[i][0] = su->texMtx[i][5] = su->texMtx[i][10] = su->texMtx[i][15] = 1.0f;
            }
        }
        frame->cachedStateVtxOffset = stateOff;
    }

    u32 fragOff;
    if (!fragDirty && frame->cachedFragOffset != 0xFFFFFFFF) {
        fragOff = frame->cachedFragOffset;
    }
#if RF_GPU_STATE_VTX_DEDUP
    else if (fragUniforms && frame->cachedFragOffset != 0xFFFFFFFF &&
               memcmp(frame->uniformBuffer + frame->cachedFragOffset,
                      fragUniforms, sizeof(gpu::FragUniforms)) == 0) {
        fragOff = frame->cachedFragOffset;
    }
#endif
    else {
        fragOff = frameAllocUniform(frame, sizeof(gpu::FragUniforms));
        if (fragOff == 0xFFFFFFFF) return;
        if (fragUniforms) {
            memcpy(frame->uniformBuffer + fragOff, fragUniforms, sizeof(gpu::FragUniforms));
        } else {
            memset(frame->uniformBuffer + fragOff, 0, sizeof(gpu::FragUniforms));
        }
        frame->cachedFragOffset = fragOff;
    }

    u32 palOff = 0xFFFFFFFF;
    if (fragPaletteUniforms) {
        palOff = frameAllocUniform(frame, sizeof(gpu::FragPaletteUniforms));
        if (palOff == 0xFFFFFFFF) return;
        memcpy(frame->uniformBuffer + palOff, fragPaletteUniforms, sizeof(gpu::FragPaletteUniforms));
    }

    gpu::DrawCommand& cmd = frame->commands[frame->commandCount++];
    cmd.vertexBufferHandle = vertexBufferHandle;
    cmd.vertexOffset = vertexOffset;
    cmd.vertexCount = vertexCount;
    cmd.indexOffset = 0;
    cmd.indexCount = 0;
    cmd.primitiveType = primitiveType;
    cmd.orthographicProjection  = orthographicProjection;
    cmd.flags = 0;
    if (shaderHash != 0 && shaderConfig && shaderConfig->efbIndirectDepthMask)
        cmd.flags |= gpu::kSceneDepth;
    cmd.shaderHash = shaderHash;
    cmd.shaderConfigOffset = shaderConfigOff;
    cmd.drawVtxUniformOffset = drawOff;
    cmd.boneVtxUniformOffset = boneOff;
    cmd.stateVtxUniformOffset = stateOff;
    cmd.fragUniformOffset = fragOff;
    cmd.fragPaletteUniformOffset = palOff;
    if (cachedPipelineKey != 0) {
        cmd.pipelineKey = cachedPipelineKey;
    } else {
        cmd.pipelineKey = g_rfBackend
            ? g_rfBackend->hashPipelineKey(shaderHash, primitiveType, renderState)
            : 0;
    }
    cmd.resolvedPipeline = nullptr;

    if (renderState) {
        memcpy(&cmd.renderState, renderState, sizeof(gpu::RenderState));
    } else {
        memset(&cmd.renderState, 0, sizeof(gpu::RenderState));
        cmd.renderState.depthFunc = 3;
        cmd.renderState.depthTest = 1;
        cmd.renderState.depthWrite = 1;
        cmd.renderState.colorWrite = 1;
        cmd.renderState.alphaWrite = 1;
    }
    cmd.numTexBindings = numTexBindings;
    if (texBindings && cmd.numTexBindings > 0) {
        cmd.texBindingsOffset = frameAllocTexBindings(frame, texBindings, cmd.numTexBindings);
    } else {
        cmd.texBindingsOffset = gpu::kTexbindingsOffsetNone;
    }
    if (viewport) {
        cmd.viewport = *viewport;
    } else {
        memset(&cmd.viewport, 0, sizeof(cmd.viewport));
    }
    if (scissor) {
        cmd.scissor = *scissor;
    } else {
        memset(&cmd.scissor, 0, sizeof(cmd.scissor));
    }

    cmd.texBindingsHash = 0;
}

void addDrawCommandClone(gpu::FrameData* frame,
                                    u64 vertexBufferHandle,
                                    u32 vertexOffset, u32 vertexCount,
                                    u8 primitiveType) {
    if (!frame) return;
    if (frame->commandCount == 0) return;
    if (!frameEnsureDrawCommandCapacity(frame)) return;

    const gpu::DrawCommand& src = frame->commands[frame->commandCount - 1];
    gpu::DrawCommand& cmd = frame->commands[frame->commandCount];

    cmd = src;
    cmd.vertexBufferHandle = vertexBufferHandle;
    cmd.vertexOffset = vertexOffset;
    cmd.vertexCount = vertexCount;
    cmd.resolvedPipeline = nullptr;
    cmd.flags = (u8)(src.flags | gpu::kClonedFromPrev);

    if (primitiveType != src.primitiveType) {
        cmd.primitiveType = primitiveType;
        cmd.pipelineKey = g_rfBackend
            ? g_rfBackend->hashPipelineKey(cmd.shaderHash,
                                           primitiveType, &cmd.renderState)
            : src.pipelineKey;
    }

    frame->commandCount++;
}

void finalizeCommands(gpu::FrameData* frame) {
    if (!frame) return;
    gpu::DrawCommand* cmds = frame->commands;
    const u32 count = frame->commandCount;
    if (count == 0) return;

    u32 lastHashedOffset = gpu::kTexbindingsOffsetNone - 1;
    u64 lastHash = 0;
    for (u32 i = 0; i < count; i++) {
        gpu::DrawCommand& cmd = cmds[i];
        if (cmd.numTexBindings == 0 ||
            cmd.texBindingsOffset == gpu::kTexbindingsOffsetNone) {
            cmd.texBindingsHash = 0;
            } else if (cmd.texBindingsOffset == lastHashedOffset) {
                cmd.texBindingsHash = lastHash;
            } else {
                const gpu::TexBinding* bindings =
                    (const gpu::TexBinding*)(frame->texBindingsPool + cmd.texBindingsOffset);
                lastHash = rainfall::gpu::hashTexBindings(bindings, cmd.numTexBindings);
                lastHashedOffset = cmd.texBindingsOffset;
                cmd.texBindingsHash = lastHash;
            }
        cmd.flags |= gpu::kHashFinalized;
    }
}

gpu::FrameData* getData(gpu::FrameData* frame) {
    return frame;
}

u32 mergeCommands(gpu::FrameData* frame) {
    u32 cmdCount = frame->commandCount;
    if (cmdCount < 2) return 0;

    gpu::DrawCommand* cmds = frame->commands;
    u32 merged = 0;
    u32 copyIdx = 0;

    for (u32 i = 0; i < cmdCount - 1; ) {
        gpu::DrawCommand& base = cmds[i];
        if (base.vertexCount == 0 || base.primitiveType != 0) {
            i++;
            continue;
        }

        while (copyIdx < frame->efbCopyCount &&
               frame->efbCopies[copyIdx].afterCommandIndex <= i) {
            copyIdx++;
        }
        u32 mergeLimit = (copyIdx < frame->efbCopyCount)
            ? frame->efbCopies[copyIdx].afterCommandIndex : cmdCount;

        u32 j = i + 1;
        while (j < mergeLimit) {
            gpu::DrawCommand& next = cmds[j];
            if (next.vertexCount == 0) { j++; continue; }

            if (next.pipelineKey != base.pipelineKey) break;
            if (next.shaderHash != base.shaderHash) break;
            if (next.vertexBufferHandle != base.vertexBufferHandle) break;
            if (next.drawVtxUniformOffset != base.drawVtxUniformOffset) break;
            if (next.boneVtxUniformOffset != base.boneVtxUniformOffset) break;
            if (next.stateVtxUniformOffset != base.stateVtxUniformOffset) break;
            if (next.fragUniformOffset != base.fragUniformOffset) break;
            if (next.fragPaletteUniformOffset != base.fragPaletteUniformOffset) break;
            if (memcmp(&next.renderState, &base.renderState, sizeof(gpu::RenderState)) != 0) break;
            if (next.numTexBindings != base.numTexBindings) break;
            if (next.numTexBindings > 0) {
                if (next.texBindingsOffset == gpu::kTexbindingsOffsetNone ||
                    base.texBindingsOffset == gpu::kTexbindingsOffsetNone) break;
                if ((base.flags & gpu::kHashFinalized) &&
                    (next.flags & gpu::kHashFinalized) &&
                    next.texBindingsHash != base.texBindingsHash) {
                    break;
                }
                if (next.texBindingsOffset != base.texBindingsOffset) {
                    const gpu::TexBinding* nextBindings =
                        (const gpu::TexBinding*)(frame->texBindingsPool + next.texBindingsOffset);
                    const gpu::TexBinding* baseBindings =
                        (const gpu::TexBinding*)(frame->texBindingsPool + base.texBindingsOffset);
                    const size_t bindingBytes =
                        (size_t)next.numTexBindings * sizeof(gpu::TexBinding);
                    if (memcmp(nextBindings, baseBindings, bindingBytes) != 0) break;
                }
            } else {
                if (next.texBindingsOffset != base.texBindingsOffset &&
                    next.texBindingsOffset != gpu::kTexbindingsOffsetNone &&
                    base.texBindingsOffset != gpu::kTexbindingsOffsetNone) {
                    break;
                }
            }
            if (memcmp(&next.viewport, &base.viewport, sizeof(gpu::Viewport)) != 0) break;
            if (memcmp(&next.scissor, &base.scissor, sizeof(gpu::Scissor)) != 0) break;
            if (next.orthographicProjection != base.orthographicProjection) break;

            if ((base.indexCount > 0) != (next.indexCount > 0)) break;
            if (base.indexCount > 0) {
                if (next.indexOffset != base.indexOffset + base.indexCount * 4) break;
            } else {
                u32 expectedOffset = base.vertexOffset + base.vertexCount * gpu::kFixedVertexStride;
                if (next.vertexOffset != expectedOffset) break;
            }

            base.vertexCount += next.vertexCount;
            base.indexCount += next.indexCount;
            next.vertexCount = 0;
            next.indexCount = 0;
            merged++;
            j++;
        }
        i = j;
    }

    return merged;
}

void tripleBufferInit(gpu::FrameTripleBuffer* tripleBuffer,
                                 u32 ringSize, u32 uniformSize, u32 maxCommands) {
    if (!tripleBuffer) return;
    memset(tripleBuffer, 0, sizeof(*tripleBuffer));
    for (u32 i = 0; i < gpu::kFrameQueueDepth; i++) {
        init(&tripleBuffer->frames[i], ringSize, uniformSize, maxCommands);
    }
}

void tripleBufferShutdown(gpu::FrameTripleBuffer* tripleBuffer) {
    if (!tripleBuffer) return;
    for (u32 i = 0; i < gpu::kFrameQueueDepth; i++) {
        shutdown(&tripleBuffer->frames[i]);
    }
    memset(tripleBuffer, 0, sizeof(*tripleBuffer));
}

} // namespace rainfall::frame
