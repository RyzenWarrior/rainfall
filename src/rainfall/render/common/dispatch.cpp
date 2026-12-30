#include "rainfall/render/texture/texture_pack_backend.h"
#include "rainfall/render/backend.h"
#include "rainfall/render/rf_host_alloc.h"
#include "rainfall/render/rf/renderer.h"
#include "rainfall/render/rf/post_process.h"
#include "rainfall/render/rf/widescreen.h"
#include "rainfall/render/gpu/gpu.h"
#include "rainfall/window.h"
#include "rainfall/vi.h"
#include "rainfall/profiling.h"
#include "rainfall/log.h"
#include <atomic>
#include <vector>
#include <mutex>
#include <cstring>

IRFBackend*            g_rfBackend     = nullptr;
rainfall::RendererSharedState  g_rfRenderState = {0};

namespace rainfall::renderer {
static std::atomic<u32> g_rfRendererResourceGeneration{0};
} // namespace rainfall::renderer

std::atomic<int> s_pendingVSync = -1;
std::atomic<float> s_pendingRenderScale = -1.0f;
namespace rainfall::renderer {
static std::atomic<rainfall::WindowMode> s_windowMode{rainfall::WindowMode::Windowed};
static std::atomic<bool> s_mirrorMode{false};
static std::atomic<bool> s_bloomBlur{false};
static std::atomic<bool> s_pixelFmtEmulation{false};
static std::atomic<bool> s_frameRecording{false};
static std::mutex s_depthCacheMutex;

static rainfall::Window* g_rfActiveWindow = nullptr;
} // namespace rainfall::renderer


namespace rainfall::renderer {
void resetDepthCache() {
    std::lock_guard<std::mutex> lock(s_depthCacheMutex);
    g_rfRenderState.peekZSparseCount = 0;
    memset(g_rfRenderState.peekZSparsePx, 0,
           sizeof(g_rfRenderState.peekZSparsePx));
    memset(g_rfRenderState.peekZSparsePyTop, 0,
           sizeof(g_rfRenderState.peekZSparsePyTop));
    for (float& depth : g_rfRenderState.peekZSparseDepth) {
        depth = 1.0f;
    }
}
} // namespace rainfall::renderer


void rainfall::window::setActive(rainfall::Window* window) {
    rainfall::renderer::g_rfActiveWindow = window;
}

rainfall::Window& rainfall::renderer::getWindow() {
    static rainfall::Window s_fallback;
    return g_rfActiveWindow ? *g_rfActiveWindow : s_fallback;
}

namespace rainfall::backend {
static void fillBackendInitParams(const RendererConfig* cfg,
                                    InitParams*     out) {
    memset(out, 0, sizeof(*out));
    out->gameWidth     = cfg->gameWidth     ? cfg->gameWidth     : 640;
    out->gameHeight    = cfg->gameHeight    ? cfg->gameHeight    : 480;
    out->windowWidth   = cfg->windowWidth   ? cfg->windowWidth   : out->gameWidth;
    out->windowHeight  = cfg->windowHeight  ? cfg->windowHeight  : out->gameHeight;
    out->renderScale   = cfg->renderScale > 0.0f ? cfg->renderScale : 1.0f;
    out->windowMode    = cfg->windowMode;
    out->windowTitle   = cfg->windowTitle   ? cfg->windowTitle   : "Rainfall";
    out->shaderCacheDir = cfg->shaderCacheDir ? cfg->shaderCacheDir : "";
    out->gpuDriver     = cfg->gpuDriver;
    out->window        = cfg->hostWindow;
    out->getClearColor = cfg->getClearColor;
    out->onEvent       = (void (*)(void*))cfg->onEvent;
    out->onSwapchainOverlay = (void*)cfg->onSwapchainOverlay;
    out->onDepthEFBCopy = (void*)cfg->onDepthEFBCopy;
    out->onGLPresentOverlay = cfg->onGLPresentOverlay;
    out->onDeko3dPresentOverlay = cfg->onDeko3dPresentOverlay;
    out->onRenderThreadStart = cfg->onRenderThreadStart;
    out->renderThreadUserData = cfg->renderThreadUserData;
}

static const char* backendChoiceName(Choice c) {
    switch (c) {
        case Choice::Auto:    return "auto";
        case Choice::Sdl3gpu: return "sdl3gpu";
        case Choice::Opengl:  return "opengl";
        case Choice::Deko3d:  return "deko3d";
    }
    return "?";
}

IRFBackend* backendSelect(Choice          choice,
                            const InitParams* params) {
    IRFBackend* backend = nullptr;

#if HAS_SDL3_GPU
    if (choice == Choice::Sdl3gpu || choice == Choice::Auto) {
        backend = rainfall::backend::createSDL3();
        if (backend) {
            if (backend->init(params)) {
                rainfall::logging::info("render", "backend = %s", backend->name);
                return backend;
            }
            backend->shutdown();
            backend = nullptr;
            if (choice == Choice::Sdl3gpu) {
                rainfall::logging::error("render", "hardcoded backend 'sdl3gpu' failed to init");
                return nullptr;
            }
        } else if (choice == Choice::Sdl3gpu) {
            rainfall::logging::error("render", "backend 'sdl3gpu' is not built into this binary");
            return nullptr;
        }
    }
#endif

#if HAS_OPENGL_BACKEND
    if (choice == Choice::Opengl || choice == Choice::Auto) {
        backend = rainfall::backend::createGL();
        if (backend) {
            if (backend->init(params)) {
                rainfall::logging::info("render", "backend = %s", backend->name);
                return backend;
            }
            backend->shutdown();
            backend = nullptr;
            if (choice == Choice::Opengl) {
                rainfall::logging::error("render", "hardcoded backend 'opengl' failed to init");
                return nullptr;
            }
        } else if (choice == Choice::Opengl) {
            rainfall::logging::error("render", "backend 'opengl' is not built into this binary");
            return nullptr;
        }
    }
#endif

#if HAS_DEKO3D_BACKEND
    if (choice == Choice::Deko3d || choice == Choice::Auto) {
        backend = rainfall::backend::createDeko3d();
        if (backend) {
            if (backend->init(params)) {
                printf("[rainfall] backend = %s\n", backend->name);
                return backend;
            }
            backend->shutdown();
            backend = nullptr;
            if (choice == Choice::Deko3d) {
                fprintf(stderr,
                        "[rainfall] hardcoded backend 'deko3d' failed to init\n");
                return nullptr;
            }
        } else if (choice == Choice::Deko3d) {
            fprintf(stderr,
                    "[rainfall] backend 'deko3d' is not built into this binary\n");
            return nullptr;
        }
    }
#endif

    if (choice == Choice::Auto) {
        rainfall::logging::error("render", "auto-detect failed: no backend could initialize");
    } else {
        rainfall::logging::error("render", "unknown backend choice: %s",
                 rainfall::backend::backendChoiceName(choice));
    }
    return nullptr;
}
} // namespace rainfall::backend


bool rainfall::renderer::setVSync(bool enabled) {
    s_pendingVSync.store(enabled ? 1 : 0, std::memory_order_release);
    return true;
}

void rainfall::renderer::setBloomBlur(bool enabled) {
    s_bloomBlur.store(enabled, std::memory_order_release);
}

bool rainfall::renderer::isBloomBlurEnabled() {
    return s_bloomBlur.load(std::memory_order_acquire);
}

void rainfall::renderer::setPixelFormatEmulation(bool enabled) {
    s_pixelFmtEmulation.store(enabled, std::memory_order_release);
}

bool rainfall::renderer::isPixelFormatEmulationEnabled() {
    return s_pixelFmtEmulation.load(std::memory_order_acquire);
}

void rainfall::renderer::setMirrorMode(bool enabled) {
    s_mirrorMode.store(enabled, std::memory_order_release);
}

bool rainfall::renderer::isMirrorModeEnabled() {
    if (s_frameRecording.load(std::memory_order_acquire)) {
        rainfall::gpu::FrameData* frameData = rainfall::renderer::getFrameData();
        if (frameData) return frameData->mirrorMode != 0;
    }
    return s_mirrorMode.load(std::memory_order_acquire);
}

namespace rainfall::renderer {
void publishDepthSamples(u32 count, const s16* px,
                                                const s16* py,
                                                const float* depth) {
    if (count == 0 || !px || !py || !depth) return;

    const u32 capacity = (u32)(sizeof(g_rfRenderState.peekZSparseDepth) /
                               sizeof(g_rfRenderState.peekZSparseDepth[0]));
    if (count > capacity) count = capacity;

    std::lock_guard<std::mutex> lock(s_depthCacheMutex);
    for (u32 i = 0; i < count; i++) {
        g_rfRenderState.peekZSparsePx[i] = (u32)px[i];
        g_rfRenderState.peekZSparsePyTop[i] = (u32)py[i];
        g_rfRenderState.peekZSparseDepth[i] = depth[i];
    }
    g_rfRenderState.peekZSparseCount = count;
}

u32 copyPublishedDepthSamples(u32 capacity, u32* px,
                                                     u32* py, float* depth) {
    std::lock_guard<std::mutex> lock(s_depthCacheMutex);
    u32 count = g_rfRenderState.peekZSparseCount;
    if (count > capacity) count = capacity;
    if (count > 0 && px) {
        memcpy(px, g_rfRenderState.peekZSparsePx, count * sizeof(px[0]));
    }
    if (count > 0 && py) {
        memcpy(py, g_rfRenderState.peekZSparsePyTop, count * sizeof(py[0]));
    }
    if (count > 0 && depth) {
        memcpy(depth, g_rfRenderState.peekZSparseDepth,
               count * sizeof(depth[0]));
    }
    return count;
}
} // namespace rainfall::renderer


bool rainfall::renderer::init(const rainfall::RendererConfig* config) {
    if (!config) return false;
    if (g_rfBackend) {
        rainfall::logging::warn("render", "renderer::init called twice");
        return false;
    }

    rainfall::renderer::resetDepthCache();

    g_rfRenderState.gameWidth        = config->gameWidth   ? config->gameWidth   : 640;
    g_rfRenderState.gameHeight       = config->gameHeight  ? config->gameHeight  : 480;
    g_rfRenderState.windowWidth      = config->windowWidth ? config->windowWidth : g_rfRenderState.gameWidth;
    g_rfRenderState.windowHeight     = config->windowHeight ? config->windowHeight : g_rfRenderState.gameHeight;
    g_rfRenderState.renderWidth      = (int)(g_rfRenderState.gameWidth  * (config->renderScale > 0.0f ? config->renderScale : 1.0f));
    g_rfRenderState.renderHeight     = (int)(g_rfRenderState.gameHeight * (config->renderScale > 0.0f ? config->renderScale : 1.0f));
    g_rfRenderState.gameAspectRatio  = (float)g_rfRenderState.gameWidth / (float)g_rfRenderState.gameHeight;

    rainfall::backend::InitParams params;
    rainfall::backend::fillBackendInitParams(config, &params);

    g_rfBackend = rainfall::backend::backendSelect(config->backendChoice, &params);
    if (!g_rfBackend) {
        fprintf(stderr, "[rainfall] renderer::init backend select failed\n");
        fflush(stderr);
        return false;
    }

    rainfall::texturepack::texPackSetBackend(g_rfBackend->texturePackBackend());

    rainfall::renderer::setMirrorMode(config->mirrorMode);
    rainfall::postprocess::init();

    g_rfRendererResourceGeneration++;
    if (g_rfRendererResourceGeneration == 0) {
        g_rfRendererResourceGeneration = 1;
    }
    g_rfRenderState.initialized = true;
    s_windowMode.store(config->windowMode, std::memory_order_relaxed);
    return true;
}

void rainfall::renderer::shutdown() {
    rainfall::postprocess::shutdown();
    rainfall::texturepack::texPackSetBackend(nullptr);
    if (g_rfBackend) {
        g_rfBackend->shutdown();
        g_rfBackend = nullptr;
    }
    g_rfRenderState.initialized = false;
    s_frameRecording.store(false, std::memory_order_release);
    rainfall::renderer::resetDepthCache();
    rainfall::renderer::setMirrorMode(false);
}

bool rainfall::renderer::beginFrame() {
    RF_ZONE_NAMED("renderer::beginFrame");
    if (!g_rfBackend) return false;
    rainfall::widescreen::update();
    if (!g_rfBackend->beginFrame()) return false;

    rainfall::gpu::FrameData* frameData = rainfall::renderer::getFrameData();
    if (!frameData) return false;
    frameData->mirrorMode = s_mirrorMode.load(std::memory_order_acquire) ? 1 : 0;
    s_frameRecording.store(true, std::memory_order_release);
    return true;
}

void rainfall::renderer::endFrame() {
    RF_ZONE_NAMED("renderer::endFrame");
    if (!g_rfBackend) return;
    if (rainfall::gpu::FrameData* frameData = rainfall::renderer::getFrameData()) {
        frameData->viBlack = rainfall::vi::isBlack() ? 1 : 0;
    }
    s_frameRecording.store(false, std::memory_order_release);
    g_rfBackend->endFrame();
}

bool rainfall::renderer::processEvents() {
    if (!g_rfBackend) return false;
    return g_rfBackend->processEvents();
}

static std::mutex s_efbReadbackMutex;
static rainfall::ScreenshotCallback s_efbReadbackCallback = nullptr;
static void* s_efbReadbackUser = nullptr;

void rainfall::renderer::setEfbReadbackCallback(rainfall::ScreenshotCallback callback, void* user) {
    std::lock_guard<std::mutex> lock(s_efbReadbackMutex);
    s_efbReadbackCallback = callback;
    s_efbReadbackUser = user;
}

void rainfall::renderer::deliverEfbReadback(const unsigned char* rgba, int width, int height) {
    std::lock_guard<std::mutex> lock(s_efbReadbackMutex);
    if (s_efbReadbackCallback && rgba && width > 0 && height > 0)
        s_efbReadbackCallback(rgba, width, height, s_efbReadbackUser);
}

bool rainfall::renderer::requestScreenshot(rainfall::ScreenshotCallback callback, void* user) {
    return g_rfBackend && callback && g_rfBackend->requestScreenshot(callback, user);
}

int  rainfall::renderer::getRenderWidth()  { return g_rfRenderState.renderWidth;  }
int  rainfall::renderer::getRenderHeight() { return g_rfRenderState.renderHeight; }
int  rainfall::renderer::getWindowWidth()  { return g_rfRenderState.windowWidth;  }
int  rainfall::renderer::getWindowHeight() { return g_rfRenderState.windowHeight; }
int  rainfall::renderer::getGameWidth()    { return g_rfRenderState.gameWidth;    }
int  rainfall::renderer::getGameHeight()   { return g_rfRenderState.gameHeight;   }

void rainfall::renderer::getViewport(int* x, int* y, int* w, int* h) {
    if (x) *x = g_rfRenderState.viewportX;
    if (y) *y = g_rfRenderState.viewportY;
    if (w) *w = g_rfRenderState.viewportWidth;
    if (h) *h = g_rfRenderState.viewportHeight;
}

bool rainfall::renderer::isInitialized()   { return g_rfRenderState.initialized;       }
const char* rainfall::renderer::getBackend() { return g_rfRenderState.backendName;      }
bool rainfall::renderer::depthIsSampleable() { return g_rfRenderState.depthIsSampleable; }
bool rainfall::renderer::hasStencil()      { return g_rfRenderState.hasStencil;        }

float* rainfall::renderer::getCPUDepthBuffer() { return g_rfRenderState.cpuDepthBuffer; }
u32 rainfall::renderer::getDepthBufferWidth()  { return g_rfRenderState.peekZWidth;     }
u32 rainfall::renderer::getDepthBufferHeight() { return g_rfRenderState.peekZHeight;    }

namespace rainfall::renderer {
static const int s_peekZSlotMatchDistSq = 32 * 32;
} // namespace rainfall::renderer


float rainfall::renderer::readDepth(u16 x, u16 y, bool* hit) {
    float result = 1.0f;
    int bestDistSq = 999999;
    int bestIdx = -1;

    rainfall::gpu::FrameData* frameData = rainfall::renderer::getFrameData();
    u32 slot = frameData ? frameData->peekZRequestCount : rainfall::gpu::kPeekzMax;

    {
        std::lock_guard<std::mutex> lock(s_depthCacheMutex);
        if (slot < g_rfRenderState.peekZSparseCount) {
            int dx = (int)g_rfRenderState.peekZSparsePx[slot] - (int)x;
            int dy = (int)g_rfRenderState.peekZSparsePyTop[slot] - (int)y;
            if (dx * dx + dy * dy <= s_peekZSlotMatchDistSq) {
                bestIdx = (int)slot;
            }
        }

        if (bestIdx == -1) {
            for (u32 i = 0; i < g_rfRenderState.peekZSparseCount; i++) {
                int dx = (int)g_rfRenderState.peekZSparsePx[i] - (int)x;
                int dy = (int)g_rfRenderState.peekZSparsePyTop[i] - (int)y;
                int distSq = dx * dx + dy * dy;
                if (distSq <= 25 && distSq < bestDistSq) {
                    bestDistSq = distSq;
                    bestIdx = (int)i;
                }
            }
        }

        if (bestIdx != -1) {
            result = g_rfRenderState.peekZSparseDepth[bestIdx];
        }
    }

    if (hit) *hit = (bestIdx != -1);

    if (frameData && frameData->peekZRequestCount < rainfall::gpu::kPeekzMax) {
        u8 idx = frameData->peekZRequestCount++;
        frameData->peekZRequestX[idx] = (s16)x;
        frameData->peekZRequestY[idx] = (s16)y;
        frameData->needsDepthReadback = 1;
    }

    return result;
}

void rainfall::renderer::getStats(u32* drawCount, u32* preMergeCount, u32* vertexBytes) {
    if (drawCount)    *drawCount    = g_rfRenderState.lastDrawCount;
    if (preMergeCount) *preMergeCount = g_rfRenderState.lastPreMergeCount;
    if (vertexBytes)  *vertexBytes  = g_rfRenderState.lastVertexBytes;
}

void rainfall::renderer::getDebugStats(float* renderFrameMs, float* gameThreadWaitMs,
                                       u32* gameThreadWaitCount, float* renderThreadWaitMs) {
    if (renderFrameMs)       *renderFrameMs = g_rfRenderState.lastRenderFrameMs;
    if (gameThreadWaitMs)    *gameThreadWaitMs = g_rfRenderState.lastGameThreadWaitMs;
    if (gameThreadWaitCount) *gameThreadWaitCount = g_rfRenderState.lastGameThreadWaitCount;
    if (renderThreadWaitMs)  *renderThreadWaitMs = g_rfRenderState.lastRenderThreadWaitMs;
}

void rainfall::renderer::setGameAspectRatio(float aspect) {
    if (aspect > 0.01f) {
        g_rfRenderState.gameAspectRatio = aspect;
    }
    if (g_rfBackend) {
        g_rfBackend->setGameAspectRatio(aspect);
    }
}

namespace rainfall::renderer {
static std::atomic<int> s_clipDepthRemapEnabled{0};
} // namespace rainfall::renderer


void rainfall::renderer::setClipDepthRemapEnabled(int enabled) {
    s_clipDepthRemapEnabled.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

int rainfall::renderer::clipDepthRemapEnabled() {
    return s_clipDepthRemapEnabled.load(std::memory_order_relaxed);
}

int rainfall::renderer::reversedDepthActive() {
    return (g_rfBackend != nullptr && g_rfBackend->reversedDepth) ? 1 : 0;
}

void rainfall::renderer::setWindowMode(rainfall::WindowMode mode) {
    if (mode < rainfall::WindowMode::Windowed || mode > rainfall::WindowMode::Fullscreen) {
        mode = rainfall::WindowMode::Windowed;
    }
    s_windowMode.store(mode, std::memory_order_relaxed);
    if (!g_rfRenderState.initialized) {
        return;
    }
    int w = g_rfRenderState.windowWidth;
    int h = g_rfRenderState.windowHeight;
    if (w <= 0) w = 1280;
    if (h <= 0) h = 720;
    rainfall::renderer::getWindow().applyWindowMode(mode, w, h);
}

rainfall::WindowMode rainfall::renderer::getWindowMode() {
    return s_windowMode.load(std::memory_order_relaxed);
}

bool rainfall::renderer::setRenderScale(float scale) {
    s_pendingRenderScale.store(scale, std::memory_order_release);
    return true;
}

rainfall::gpu::FrameData* rainfall::renderer::getFrameData() {
    return g_rfRenderState.frameData;
}

namespace rainfall::renderer {
u32 getResourceGeneration() {
    return g_rfRendererResourceGeneration.load(std::memory_order_acquire);
}

void bumpResourceGeneration() {
    u32 next = g_rfRendererResourceGeneration.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (next == 0) {
        g_rfRendererResourceGeneration.store(1, std::memory_order_release);
    }
}
} // namespace rainfall::renderer


namespace rainfall {
struct DeferredReleaseEntry {
    void (*callback)(void*);
    void* userdata;
};
} // namespace rainfall
namespace rainfall::renderer {
static std::vector<rainfall::DeferredReleaseEntry, rainfall::HostAllocator<rainfall::DeferredReleaseEntry> > s_deferredReleases;
static std::mutex s_deferredReleasesMutex;
static std::atomic<size_t> s_deferredReleasesCount{0};
} // namespace rainfall::renderer


namespace rainfall::deferred {
void deferRelease(void (*callback)(void*), void* userdata) {
    if (!callback) return;
    {
        std::lock_guard<std::mutex> lock(rainfall::renderer::s_deferredReleasesMutex);
        try {
            rainfall::renderer::s_deferredReleases.push_back({callback, userdata});
        } catch (const std::bad_alloc&) {
            callback(userdata);
            return;
        }
    }
    rainfall::renderer::s_deferredReleasesCount.fetch_add(1, std::memory_order_release);
}

void flushDeferredReleases() {
    if (rainfall::renderer::s_deferredReleasesCount.load(std::memory_order_acquire) == 0) {
        return;
    }

    static std::vector<DeferredReleaseEntry, HostAllocator<DeferredReleaseEntry> > s_localReleases;
    s_localReleases.clear();

    {
        std::lock_guard<std::mutex> lock(rainfall::renderer::s_deferredReleasesMutex);
        if (rainfall::renderer::s_deferredReleases.empty()) {
            rainfall::renderer::s_deferredReleasesCount.store(0, std::memory_order_release);
            return;
        }
        s_localReleases.swap(rainfall::renderer::s_deferredReleases);
        rainfall::renderer::s_deferredReleasesCount.store(0, std::memory_order_release);
    }
    for (const auto& entry : s_localReleases) {
        entry.callback(entry.userdata);
    }
}
} // namespace rainfall::deferred


namespace rainfall::renderer {
static std::recursive_mutex s_gpuDeviceMutex;
} // namespace rainfall::renderer


namespace rainfall::gpu {
void deviceLock() {
    rainfall::renderer::s_gpuDeviceMutex.lock();
}

void deviceUnlock() {
    rainfall::renderer::s_gpuDeviceMutex.unlock();
}

void setCustomHLSLSources(const char* vsSource, const char* fsSource) {
    if (g_rfBackend) {
        g_rfBackend->setCustomHLSLSources(vsSource, fsSource);
    }
}

void setCustomHLSLSource(const char* source) {
    rainfall::gpu::setCustomHLSLSources(nullptr, source);
}

void shaderPrecompileCustomHLSLSources(const char* vsSource, const char* fsSource) {
    if (g_rfBackend) {
        g_rfBackend->precompileCustomHLSLSources(vsSource, fsSource);
    }
}

void shaderPrecompileCustomHLSL(const char* customHLSL) {
    rainfall::gpu::shaderPrecompileCustomHLSLSources(nullptr, customHLSL);
}
} // namespace rainfall::gpu

