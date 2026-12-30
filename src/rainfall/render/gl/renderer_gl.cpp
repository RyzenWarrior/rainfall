#include "rainfall/render/backend.h"
#include "rainfall/render/common/persistent_vertex_pool.h"
#include "rainfall/render/gx_internal/internal.h"
#include "rainfall/render/gpu/viewport_math.h"
#include "rainfall/render/common/renderer_helpers.h"
#include "rainfall/render/common/draw_batching.h"
#include "rainfall/render/gpu/peekz_ring.h"
#include "rainfall/render/common/efb_copy_policy.h"
#include "rainfall/render/common/efb_poke_z.h"
#include "rainfall/render/common/efb_frame_split.h"
#include "rainfall/render/common/efb_frame_executor.h"
#include "rainfall/render/common/fog_coefs.h"
#include "rainfall/render/texture/texture_cache.h"
#include "rainfall/window.h"
#include "rainfall/platform.h"
#include "rainfall/render/common/gpu_threaded_internal.h"
#include "backend_gl_internal.h"
#include "backend_gl.h"

namespace rainfall::deferred {
void flushDeferredReleases();
} // namespace rainfall::deferred

#include "rainfall/heap_diag.h"
#include "rainfall/log.h"
#include "rainfall/dev/dev.h"
#include "rainfall/dev/snapshot.h"
#include "post_process_gl_internal.h"
#include "bloom_blur_gl.h"
#include "rainfall/render/rf/renderer.h"
#include "rainfall/render/rf/post_process.h"
#include "rainfall/render/common/shader_gen_common.h"

#include <glad/glad.h>

#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <thread>
#include <mutex>
#include <atomic>
#include <condition_variable>
#include <string>
#include <new>

namespace rainfall::gl {
using namespace rainfall::gx::state;
using namespace rainfall::frame;
} // namespace rainfall::gl


namespace rainfall::gl {
void backendBootstrapInit();
void backendBootstrapShutdown();
void backendSetupVertexAttribs();
void flushDrawCommandRangeInternal(unsigned int vertexBuffer,
                                                    unsigned int vertexArray,
                                                    gpu::FrameData* frame,
                                                    u32 startCmd, u32 endCmd,
                                                    int winVpX, int winVpY,
                                                    int winVpW, int winVpH);
} // namespace rainfall::gl


namespace rainfall::gl {
static bool                s_initialized    = false;
#if RAINFALL_DEV_MODE
static bool                s_devInitialized = false;
#endif
static rainfall::backend::InitParams s_initParams     = {};
static void (*s_onEvent)(void*)             = nullptr;
static void (*s_getClearColor)(float*, float*, float*, float*) = nullptr;
static void (*s_onGLPresentOverlay)(int, int) = nullptr;

static rainfall::Window      s_ownedWindow;
static rainfall::Window*     s_window = nullptr;
static bool          s_ownsWindow = false;
static void*         s_glctx = nullptr;
} // namespace rainfall::gl


namespace rainfall::gl {
static void* procAddressLoader(const char* name) {
    return s_window ? s_window->getGLProcAddress(name) : nullptr;
}
} // namespace rainfall::gl


namespace rainfall::gl {
using ViewportIndexedfProc = void (GLAD_API_PTR *)(GLuint index, GLfloat x, GLfloat y, GLfloat w, GLfloat h);
} // namespace rainfall::gl
namespace rainfall::gl {
static rainfall::gl::ViewportIndexedfProc s_viewportIndexedf = nullptr;
} // namespace rainfall::gl


namespace rainfall::gl {
bool setViewportF(float x, float y, float w, float h) {
    if (!s_viewportIndexedf) return false;
    s_viewportIndexedf(0, x, y, w, h);
    return true;
}

static bool parseVersionString(const char* version, int* outMajor, int* outMinor, bool* outGles) {
    if (outMajor) *outMajor = 0;
    if (outMinor) *outMinor = 0;
    if (outGles) *outGles = false;
    if (!version) return false;

    const char* numeric = version;
    static constexpr const char* kGlesPrefix = "OpenGL ES ";
    static constexpr const char* kGlesCmPrefix = "OpenGL ES-CM ";
    static constexpr const char* kGlesClPrefix = "OpenGL ES-CL ";

    if (strncmp(version, kGlesPrefix, strlen(kGlesPrefix)) == 0) {
        numeric = version + strlen(kGlesPrefix);
        if (outGles) *outGles = true;
    } else if (strncmp(version, kGlesCmPrefix, strlen(kGlesCmPrefix)) == 0) {
        numeric = version + strlen(kGlesCmPrefix);
        if (outGles) *outGles = true;
    } else if (strncmp(version, kGlesClPrefix, strlen(kGlesClPrefix)) == 0) {
        numeric = version + strlen(kGlesClPrefix);
        if (outGles) *outGles = true;
    }

    int major = 0;
    int minor = 0;
    if (sscanf(numeric, "%d.%d", &major, &minor) != 2) return false;
    if (outMajor) *outMajor = major;
    if (outMinor) *outMinor = minor;
    return true;
}

static bool hasExtension(const char* name) {
    GLint count = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &count);
    for (GLint i = 0; i < count; i++) {
        const char* ext = (const char*)glGetStringi(GL_EXTENSIONS, (GLuint)i);
        if (ext && strcmp(ext, name) == 0) return true;
    }
    return false;
}

static bool enableClipControl(int major, int minor, bool isGles) {
    using ClipControlProc = void (GLAD_API_PTR *)(GLenum origin, GLenum depth);
    static constexpr GLenum kGLZeroToOne = 0x935F;

    ClipControlProc clipControl = nullptr;
    if (isGles) {
        if (rainfall::gl::hasExtension("GL_EXT_clip_control")) {
            clipControl = (ClipControlProc)rainfall::gl::procAddressLoader("glClipControlEXT");
        }
    } else if (major > 4 || (major == 4 && minor >= 5) || rainfall::gl::hasExtension("GL_ARB_clip_control")) {
        clipControl = (ClipControlProc)rainfall::gl::procAddressLoader("glClipControl");
    }
    if (!clipControl) return false;

    while (glGetError() != GL_NO_ERROR) {
    }
    clipControl(GL_LOWER_LEFT, kGLZeroToOne);
    return glGetError() == GL_NO_ERROR;
}
} // namespace rainfall::gl


namespace rainfall::gl {
static int   s_renderWidth   = 640;
static int   s_renderHeight  = 480;
static int   s_windowWidth   = 640;
static int   s_windowHeight  = 480;
static int   s_gameW         = 640;
static int   s_gameH         = 480;

static std::atomic<float> s_gameAspectRatio = 4.0f / 3.0f;

static rainfall::renderer::helpers::ViewportRect s_viewport{0, 0, 640, 480};

static GLuint s_offscreenFbo      = 0;
static GLuint s_offscreenColorTex = 0;
static GLuint s_offscreenDepthTex = 0;

static GLuint s_resolveFbo       = 0;
static GLuint s_resolveColorTex  = 0;
static GLuint s_resolveDepthTex  = 0;

static GLuint s_efbCopyFbo = 0;

static GLuint s_sceneDepthSnapshotTex   = 0;
static GLuint s_sceneDepthSnapshotFbo   = 0;
static bool   s_sceneDepthSnapshotValid = false;
static GLuint s_efbSavedColorRbo        = 0;
static GLuint s_efbSavedColorFbo        = 0;

static std::mutex            s_screenshotMutex;
static rainfall::ScreenshotCallback  s_screenshotCallback = nullptr;
static void*                 s_screenshotUser     = nullptr;
} // namespace rainfall::gl


bool rainfall::backend::GL::requestScreenshot(rainfall::ScreenshotCallback callback, void* user) {
    if (!rainfall::gl::s_initialized || !callback) return false;
    std::lock_guard<std::mutex> lock(rainfall::gl::s_screenshotMutex);
    if (rainfall::gl::s_screenshotCallback) return false;
    rainfall::gl::s_screenshotCallback = callback;
    rainfall::gl::s_screenshotUser = user;
    return true;
}

namespace rainfall::gl {
// EFB copy readback (rainfall::render::requestEfbCopyReadback), on the GL thread right after the
// frame that made the copy. Synchronous: the copy is small (a second screen) and asked for at most
// once a frame. EFB copy textures keep the game's row order (top row first), like the SDL backend.
static GLuint s_readbackFbo = 0;
static void serviceEfbReadback(const gpu::FrameData* frameData) {
    if (!frameData->readbackDest) return;
    u16 tw = 0, th = 0;
    GLuint tex = rainfall::gl::efbTextureForReadback(frameData->readbackDest, frameData->readbackW,
                                                     frameData->readbackH, &tw, &th);
    if (!tex || tw == 0 || th == 0) return;
    if (!s_readbackFbo) glGenFramebuffers(1, &s_readbackFbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_readbackFbo);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    std::vector<unsigned char> pixels((size_t)tw * th * 4);
    if (glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, tw, th, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    } else {
        pixels.clear();
    }
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
    if (!pixels.empty()) rainfall::renderer::deliverEfbReadback(pixels.data(), tw, th);
}

static void serviceScreenshot() {
    ScreenshotCallback callback = nullptr;
    void* user = nullptr;
    {
        std::lock_guard<std::mutex> lock(s_screenshotMutex);
        callback = s_screenshotCallback;
        user = s_screenshotUser;
        s_screenshotCallback = nullptr;
        s_screenshotUser = nullptr;
    }
    if (!callback || s_renderWidth <= 0 || s_renderHeight <= 0) return;

    const size_t rowBytes = (size_t)s_renderWidth * 4;
    std::vector<unsigned char> raw(rowBytes * s_renderHeight);
    std::vector<unsigned char> flipped(raw.size());
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_resolveFbo);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, s_renderWidth, s_renderHeight, GL_RGBA, GL_UNSIGNED_BYTE, raw.data());
    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
    for (int y = 0; y < s_renderHeight; y++) {
        memcpy(&flipped[(size_t)y * rowBytes], &raw[(size_t)(s_renderHeight - 1 - y) * rowBytes], rowBytes);
    }
    callback(flipped.data(), s_renderWidth, s_renderHeight, user);
}
} // namespace rainfall::gl


namespace rainfall::gl {
static GLuint s_vertexBuffers[4] = {};
static GLuint s_vaos[4]          = {};
static u32    s_vertexBufferIdx  = 0;
static GLuint s_vertexBuffer = 0;
static GLuint s_indexBufferGL = 0;
static GLuint s_vao          = 0;

static GLsync s_vertexBufferFences[4] = {};

static constexpr u64 RF_GL_VERTEX_FENCE_MAX_WAIT_NS = 100000000ULL;
} // namespace rainfall::gl


namespace rainfall::gl {
static void waitAndClearVertexBufferFence(GLsync* fence) {
    if (!fence || !*fence) return;
    const u64 deadlineNs = rainfall::platform::getTicksNS() + RF_GL_VERTEX_FENCE_MAX_WAIT_NS;
    GLenum waitResult =
        glClientWaitSync(*fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0);
    while (waitResult == GL_TIMEOUT_EXPIRED) {
        if (rainfall::platform::getTicksNS() >= deadlineNs) break;
        std::this_thread::yield();
        waitResult =
            glClientWaitSync(*fence, GL_SYNC_FLUSH_COMMANDS_BIT, 500000ULL); // 500µs
    }
    glDeleteSync(*fence);
    *fence = nullptr;
}
} // namespace rainfall::gl


namespace rainfall::gl {
static constexpr u32 RF_GL_PERSISTENT_VERTEX_PAGE_SIZE = 16u * 1024u * 1024u;
static constexpr u32 RF_GL_MAX_PERSISTENT_VERTEX_PAGES = 128u;
} // namespace rainfall::gl


namespace rainfall::gl {
struct PersistentVertexPage {
    GLuint buffer = 0;
    GLuint vao = 0;
    u32 capacity = 0;
    u32 writeOffset = 0;
    u32 uploadedOffset = 0;
    std::vector<u8> shadow;
};
} // namespace rainfall::gl

namespace rainfall::gl {
struct RetiredVertexPage {
    rainfall::gl::PersistentVertexPage page;
    u32 generation = 0;
    u32 index = 0;
    u64 retiredFrame = 0;
};
} // namespace rainfall::gl

namespace rainfall::gl {
static constexpr u64 RF_GL_RETIRED_VERTEX_PAGE_FRAMES = 4u;

static rainfall::gpu::PersistentVertexPool<rainfall::gl::PersistentVertexPage, RF_GL_MAX_PERSISTENT_VERTEX_PAGES> s_vertexPool;
static std::vector<rainfall::gl::RetiredVertexPage> s_retiredVertexPages;
} // namespace rainfall::gl

namespace rainfall::gl {

static float* s_cpuDepthBuffer = nullptr;
static u32    s_peekZWidth     = 0;
static u32    s_peekZHeight    = 0;
} // namespace rainfall::gl

namespace rainfall::gl {
static GLuint s_peekZPbo[rainfall::gpu::kPeekzDlSlots] = {};
static rainfall::gpu::PeekzRing s_peekZRing = {};

static void peekZDestroyPbos() {
    for (int i = 0; i < rainfall::gpu::kPeekzDlSlots; i++) {
        if (s_peekZPbo[i]) {
            glDeleteBuffers(1, &s_peekZPbo[i]);
            s_peekZPbo[i] = 0;
        }
    }
    rainfall::gpu::peekzRingReset(s_peekZRing);
}

static void peekZCreatePbos() {
    peekZDestroyPbos();
    glGenBuffers(rainfall::gpu::kPeekzDlSlots, s_peekZPbo);
    for (int i = 0; i < rainfall::gpu::kPeekzDlSlots; i++) {
        glBindBuffer(GL_PIXEL_PACK_BUFFER, s_peekZPbo[i]);
        glBufferData(GL_PIXEL_PACK_BUFFER, rainfall::gpu::kPeekzMax * sizeof(float), nullptr,
                     GL_STREAM_READ);
    }
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
}

static int peekZAcquireDlSlot() {
    const int slot = rainfall::gpu::peekzRingAcquire(s_peekZRing);
    return slot >= 0 && s_peekZPbo[slot] ? slot : -1;
}
} // namespace rainfall::gl

namespace rainfall::gl {
static void destroyPokeZ();
} // namespace rainfall::gl


namespace rainfall::gl {
static GLuint s_depthToIA8Program    = 0;
static GLuint s_depthToIA8Vao        = 0;
static GLint  s_depthToIA8_uDepthTex = -1;
static GLint  s_depthToIA8_uSrcRect  = -1;
static GLint  s_depthToIA8_uDstSize  = -1;

static rainfall::gpu::FrameTripleBuffer s_frameQueue = {};
static bool                   s_pipelinesReady = false;

static std::thread             s_renderThread = {};
static std::recursive_mutex    s_glContextMutex;
static rainfall::gpu::ThreadedSubmissionState s_threadedState = {};
static thread_local int        s_glContextLockDepth = 0;

struct GFRenderThreadGuard {
    ~GFRenderThreadGuard() {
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
static GFRenderThreadGuard s_renderThreadGuard;

static std::atomic<u32> s_lastDrawCount{0};
static std::atomic<u32> s_lastPreMergeCount{0};
static std::atomic<u32> s_lastVertexBytes{0};

static int s_flushVpX = 0, s_flushVpY = 0, s_flushVpW = 640, s_flushVpH = 480;

static void recalculateViewport(int windowWidth, int windowHeight) {
    rainfall::renderer::helpers::applyLetterbox(
        windowWidth, windowHeight, s_gameAspectRatio.load(std::memory_order_relaxed), &s_viewport);
}

static void refreshWindowViewportFromWindow() {
    if (!s_window || !*s_window) return;

    int newW = 0;
    int newH = 0;
    if (!rainfall::renderer::helpers::queryWindowPixelSize(s_window, &newW, &newH)) return;

    s_windowWidth = newW;
    s_windowHeight = newH;
    recalculateViewport(newW, newH);
}

static void snapshotFrameClearColor(rainfall::gpu::FrameData* frameData) {
    rainfall::renderer::helpers::snapshotFrameClearColor(frameData, s_getClearColor);
}
} // namespace rainfall::gl


namespace rainfall::gl {
} // namespace rainfall::gl


bool rainfall::backend::GL::allocPersistentVertices(const void* data, u32 size,
                                            u64* outBufferHandle, u32* outOffset) {
    if (!data || size == 0 || !outBufferHandle || !outOffset) return false;
    return rainfall::gl::s_vertexPool.alloc(data, size, rainfall::gl::RF_GL_PERSISTENT_VERTEX_PAGE_SIZE,
                                            outBufferHandle, outOffset, []() { return false; });
}

namespace rainfall::gl {
static void deleteVertexPageObjects(PersistentVertexPage& page) {
    if (page.buffer) glDeleteBuffers(1, &page.buffer);
    if (page.vao) glDeleteVertexArrays(1, &page.vao);
    page = {};
}

static void deleteRetiredVertexPagesLocked(bool all) {
    for (auto it = s_retiredVertexPages.begin(); it != s_retiredVertexPages.end();) {
        if (all || it->retiredFrame + RF_GL_RETIRED_VERTEX_PAGE_FRAMES < s_vertexPool.frame) {
            rainfall::gl::deleteVertexPageObjects(it->page);
            it = s_retiredVertexPages.erase(it);
        } else {
            ++it;
        }
    }
}

static void uploadVertexPage(PersistentVertexPage& page) {
    if (page.uploadedOffset >= page.writeOffset) return;

    if (!page.buffer) {
        glGenBuffers(1, &page.buffer);
        glBindBuffer(GL_ARRAY_BUFFER, page.buffer);
        glBufferData(GL_ARRAY_BUFFER, page.capacity, nullptr, GL_STATIC_DRAW);
        glGenVertexArrays(1, &page.vao);
        glBindVertexArray(page.vao);
        rainfall::gl::backendSetupVertexAttribs();
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_indexBufferGL);
    } else {
        glBindBuffer(GL_ARRAY_BUFFER, page.buffer);
    }

    const u32 uploadOffset = page.uploadedOffset;
    const u32 uploadSize = page.writeOffset - uploadOffset;
    glBufferSubData(GL_ARRAY_BUFFER, (GLintptr)uploadOffset, (GLsizeiptr)uploadSize,
                    page.shadow.data() + uploadOffset);
    page.uploadedOffset = page.writeOffset;
}

static void flushPersistentVertexUploads() {
    std::lock_guard<std::mutex> lock(s_vertexPool.mutex);

    for (RetiredVertexPage& retired : s_retiredVertexPages) {
        rainfall::gl::uploadVertexPage(retired.page);
    }

    const u32 pageCount = s_vertexPool.count.load(std::memory_order_relaxed);
    for (u32 i = 0; i < pageCount; i++) {
        rainfall::gl::uploadVertexPage(s_vertexPool.pages[i]);
    }

    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    s_vertexPool.frame++;
    rainfall::gl::deleteRetiredVertexPagesLocked(false);
}

static void discardPersistentVertexPages() {
    std::lock_guard<std::mutex> lock(s_vertexPool.mutex);

    s_retiredVertexPages.clear();

    const u32 pageCount = s_vertexPool.count.load(std::memory_order_relaxed);
    for (u32 i = 0; i < pageCount; i++) {
        s_vertexPool.pages[i] = {};
    }
    s_vertexPool.count.store(0, std::memory_order_release);
}

static void destroyPersistentVertexPages() {
    std::lock_guard<std::mutex> lock(s_vertexPool.mutex);

    rainfall::gl::deleteRetiredVertexPagesLocked(true);

    const u32 pageCount = s_vertexPool.count.load(std::memory_order_relaxed);
    for (u32 i = 0; i < pageCount; i++) {
        PersistentVertexPage& page = s_vertexPool.pages[i];
        if (page.buffer) {
            glDeleteBuffers(1, &page.buffer);
        }
        if (page.vao) {
            glDeleteVertexArrays(1, &page.vao);
        }
        page = {};
    }
    s_vertexPool.count.store(0, std::memory_order_release);
}

void resetPersistentVertices(void*) {
    std::lock_guard<std::mutex> lock(s_vertexPool.mutex);

    const u32 pageCount = s_vertexPool.count.load(std::memory_order_relaxed);
    const u32 generation = s_vertexPool.generation.load(std::memory_order_relaxed);
    for (u32 i = 0; i < pageCount; i++) {
        PersistentVertexPage& page = s_vertexPool.pages[i];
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
}

static const PersistentVertexPage* findVertexPage(u64 vertexBufferHandle) {
    const u32 pageIndex = (u32)(vertexBufferHandle & 0xFFFFFFFFu) - 1u;
    const u32 generation = (u32)(vertexBufferHandle >> 32);
    if (generation == s_vertexPool.generation.load(std::memory_order_acquire)) {
        const u32 pageCount = s_vertexPool.count.load(std::memory_order_acquire);
        if (pageIndex < pageCount) return &s_vertexPool.pages[pageIndex];
    }
    std::lock_guard<std::mutex> lock(s_vertexPool.mutex);
    for (const RetiredVertexPage& retired : s_retiredVertexPages) {
        if (retired.generation == generation && retired.index == pageIndex) return &retired.page;
    }
    if (generation == s_vertexPool.generation.load(std::memory_order_relaxed) &&
        pageIndex < s_vertexPool.count.load(std::memory_order_relaxed)) {
        return &s_vertexPool.pages[pageIndex];
    }
    return nullptr;
}

unsigned int resolveVertexArrayHandle(u64 vertexBufferHandle) {
    if (vertexBufferHandle == 0) return s_vao;
    const PersistentVertexPage* page = rainfall::gl::findVertexPage(vertexBufferHandle);
    return page ? page->vao : 0;
}

unsigned int resolveVertexBufferHandle(u64 vertexBufferHandle) {
    if (vertexBufferHandle == 0) return s_vertexBuffer;
    const PersistentVertexPage* page = rainfall::gl::findVertexPage(vertexBufferHandle);
    return page ? page->buffer : 0;
}

bool acquireContext() {
    if (!s_window || !*s_window || !s_glctx) return false;
    if (s_glContextLockDepth++ == 0) {
        s_glContextMutex.lock();
        if (!s_window->makeGLCurrent(s_glctx)) {
            rainfall::logging::error("gl", "SDL_GL_MakeCurrent failed");
            s_glContextMutex.unlock();
            s_glContextLockDepth = 0;
            return false;
        }
    }
    return true;
}

bool tryAcquireContext() {
    if (!s_window || !s_glctx) return false;
    if (s_glContextLockDepth > 0) {
        s_glContextLockDepth++;
        return true;
    }
    if (!s_glContextMutex.try_lock()) {
        return false;
    }
    if (!s_window->makeGLCurrent(s_glctx)) {
        rainfall::logging::error("gl", "SDL_GL_MakeCurrent failed");
        s_glContextMutex.unlock();
        return false;
    }
    s_glContextLockDepth = 1;
    return true;
}

void releaseContext() {
    if (s_glContextLockDepth <= 0) return;
    if (--s_glContextLockDepth == 0) {
        s_window->releaseGLCurrent();
        s_glContextMutex.unlock();
    }
}

bool isContextHeld() {
    return s_glContextLockDepth > 0;
}
} // namespace rainfall::gl


namespace rainfall::gl {
static GLuint compileStage(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        rainfall::logging::error("gl", "shader error:\n%s", log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static GLuint linkSimple(GLuint vs, GLuint fs) {
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        rainfall::logging::error("gl", "link error:\n%s", log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

static void createDepthToIA8Pipeline() {
    rainfall::shader::DepthToIA8Target target;
    target.language = rainfall::shader::Lang::Glsl;
    target.explicitBindings = false;
    target.flipDepth = rainfall::gl::reversedDepthActive();

    std::string vsSrc = std::string(rainfall::gl::kGlslVersion) +
                        rainfall::shader::depthToIA8Vertex(target);
    std::string fsSrc = std::string(rainfall::gl::kGlslVersion) +
                        rainfall::shader::depthToIA8Fragment(target);

    GLuint vs = compileStage(GL_VERTEX_SHADER,   vsSrc.c_str());
    GLuint fs = compileStage(GL_FRAGMENT_SHADER, fsSrc.c_str());
    if (!vs || !fs) { glDeleteShader(vs); glDeleteShader(fs); return; }

    s_depthToIA8Program = linkSimple(vs, fs);
    glDeleteShader(vs);
    glDeleteShader(fs);
    if (!s_depthToIA8Program) return;

    s_depthToIA8_uDepthTex = glGetUniformLocation(s_depthToIA8Program, "uDepthTex");
    s_depthToIA8_uSrcRect  = glGetUniformLocation(s_depthToIA8Program, "uSrcRect");
    s_depthToIA8_uDstSize  = glGetUniformLocation(s_depthToIA8Program, "uDstSize");

    glGenVertexArrays(1, &s_depthToIA8Vao);
}

static void createOffscreenTargets() {
    glGenTextures(1, &s_offscreenColorTex);
    glBindTexture(GL_TEXTURE_2D, s_offscreenColorTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8,
                 s_renderWidth, s_renderHeight, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glGenTextures(1, &s_offscreenDepthTex);
    glBindTexture(GL_TEXTURE_2D, s_offscreenDepthTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F,
                 s_renderWidth, s_renderHeight, 0,
                 GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE);
    glBindTexture(GL_TEXTURE_2D, 0);

    glGenFramebuffers(1, &s_offscreenFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, s_offscreenColorTex, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                           GL_TEXTURE_2D, s_offscreenDepthTex, 0);
    {
        const GLenum drawBufs[] = { GL_COLOR_ATTACHMENT0 };
        glDrawBuffers(1, drawBufs);
    }
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE)
        rainfall::logging::error("gl", "offscreen FBO incomplete: 0x%X", status);

    glGenTextures(1, &s_resolveColorTex);
    glBindTexture(GL_TEXTURE_2D, s_resolveColorTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8,
                 s_renderWidth, s_renderHeight, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glGenTextures(1, &s_resolveDepthTex);
    glBindTexture(GL_TEXTURE_2D, s_resolveDepthTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F,
                 s_renderWidth, s_renderHeight, 0,
                 GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE);
    glBindTexture(GL_TEXTURE_2D, 0);

    glGenFramebuffers(1, &s_resolveFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s_resolveFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, s_resolveColorTex, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                           GL_TEXTURE_2D, s_resolveDepthTex, 0);
    {
        const GLenum drawBufs[] = { GL_COLOR_ATTACHMENT0 };
        glDrawBuffers(1, drawBufs);
    }
    status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE)
        rainfall::logging::error("gl", "resolve FBO incomplete: 0x%X", status);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glGenFramebuffers(1, &s_efbCopyFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s_efbCopyFbo);
    {
        const GLenum drawBufs[] = { GL_COLOR_ATTACHMENT0 };
        glDrawBuffers(1, drawBufs);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glGenTextures(1, &s_sceneDepthSnapshotTex);
    glBindTexture(GL_TEXTURE_2D, s_sceneDepthSnapshotTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F,
                 s_renderWidth, s_renderHeight, 0,
                 GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE);
    glBindTexture(GL_TEXTURE_2D, 0);

    glGenFramebuffers(1, &s_sceneDepthSnapshotFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s_sceneDepthSnapshotFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                           GL_TEXTURE_2D, s_sceneDepthSnapshotTex, 0);
    {
        const GLenum drawBufs[] = { GL_NONE };
        glDrawBuffers(1, drawBufs);
        glReadBuffer(GL_NONE);
    }
    status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        rainfall::logging::error("gl", "scene depth snapshot FBO incomplete: 0x%X", status);
        glDeleteFramebuffers(1, &s_sceneDepthSnapshotFbo);
        s_sceneDepthSnapshotFbo = 0;
    }
    s_sceneDepthSnapshotValid = false;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

#if RF_POST_PROCESSING
    rainfall::postprocess::glInit();
#endif
}

static void deleteOffscreenTargets() {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    rainfall::gl::destroyPokeZ();
    if (s_depthToIA8Program) { glDeleteProgram(s_depthToIA8Program);      s_depthToIA8Program = 0; }
    if (s_depthToIA8Vao)     { glDeleteVertexArrays(1, &s_depthToIA8Vao); s_depthToIA8Vao     = 0; }

    if (s_resolveColorTex)   { glDeleteTextures(1,     &s_resolveColorTex);   s_resolveColorTex   = 0; }
    if (s_resolveDepthTex)   { glDeleteTextures(1,     &s_resolveDepthTex);   s_resolveDepthTex   = 0; }
    if (s_resolveFbo)        { glDeleteFramebuffers(1, &s_resolveFbo);        s_resolveFbo        = 0; }

    if (s_offscreenColorTex) { glDeleteTextures(1,     &s_offscreenColorTex); s_offscreenColorTex = 0; }
    if (s_offscreenDepthTex) { glDeleteTextures(1,     &s_offscreenDepthTex); s_offscreenDepthTex = 0; }
    if (s_offscreenFbo)      { glDeleteFramebuffers(1, &s_offscreenFbo);      s_offscreenFbo      = 0; }
    if (s_efbCopyFbo)        { glDeleteFramebuffers(1, &s_efbCopyFbo);        s_efbCopyFbo        = 0; }

    s_sceneDepthSnapshotValid = false;
    if (s_sceneDepthSnapshotFbo) { glDeleteFramebuffers(1, &s_sceneDepthSnapshotFbo); s_sceneDepthSnapshotFbo = 0; }
    if (s_sceneDepthSnapshotTex) { glDeleteTextures(1,     &s_sceneDepthSnapshotTex); s_sceneDepthSnapshotTex = 0; }
    if (s_efbSavedColorFbo)      { glDeleteFramebuffers(1, &s_efbSavedColorFbo);      s_efbSavedColorFbo      = 0; }
    if (s_efbSavedColorRbo)      { glDeleteRenderbuffers(1, &s_efbSavedColorRbo);     s_efbSavedColorRbo      = 0; }
#if RF_POST_PROCESSING
    rainfall::postprocess::glShutdown();
#endif
    rainfall::efb::bloomBlurGLShutdown();
}

static void uploadFrameVertices(const rainfall::gpu::FrameData* frame) {
    if (!frame || (frame->cpuWriteOffset == 0 && frame->indexWriteOffset == 0) || !s_vertexBuffers[0]) return;
    u32 uploadSize = frame->cpuWriteOffset;
    if (uploadSize > rainfall::gpu::kRingBufferSize) uploadSize = rainfall::gpu::kRingBufferSize;
    s_vertexBufferIdx = (s_vertexBufferIdx + 1) & 3;
    s_vertexBuffer = s_vertexBuffers[s_vertexBufferIdx];
    s_vao = s_vaos[s_vertexBufferIdx];
    rainfall::gl::waitAndClearVertexBufferFence(&s_vertexBufferFences[s_vertexBufferIdx]);
    glBindBuffer(GL_ARRAY_BUFFER, s_vertexBuffer);
    if (uploadSize > 0) {
        void* mapped = glMapBufferRange(GL_ARRAY_BUFFER, 0, uploadSize,
                                        GL_MAP_WRITE_BIT |
                                        GL_MAP_INVALIDATE_BUFFER_BIT |
                                        GL_MAP_UNSYNCHRONIZED_BIT);
        if (mapped) {
            memcpy(mapped, frame->cpuBuffer, uploadSize);
            glUnmapBuffer(GL_ARRAY_BUFFER);
        } else {
            glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)uploadSize, frame->cpuBuffer, GL_STREAM_DRAW);
        }
    }

    if (frame->indexWriteOffset > 0 && s_indexBufferGL) {
        glBindVertexArray(s_vao);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)frame->indexWriteOffset,
                     frame->cpuIndexBuffer, GL_STREAM_DRAW);
        glBindVertexArray(0);
    }
}
} // namespace rainfall::gl


namespace rainfall::gl {
struct TexCopyState {
    u16 srcLeft, srcTop, srcWd, srcHt;
    u16 dstWd, dstHt;
    GXTexFmt dstFmt;
};
} // namespace rainfall::gl

namespace rainfall::gl {
static rainfall::gl::TexCopyState s_cmdTexCopyState = {};
static GXPaletteEntry* s_sharedPalettes = g_palettes;
} // namespace rainfall::gl


namespace rainfall::gl {
struct ReplayState {
    rainfall::gx::State gxState;
    GXPaletteEntry palettes[GX_MAX_PALETTES];
    GXBool nativeEndianArrays;
};
} // namespace rainfall::gl

namespace rainfall::gl {
static rainfall::gl::ReplayState s_renderReplayState = {};
} // namespace rainfall::gl


namespace rainfall::gl {
struct CmdReader {
    const u8* data;
    u32 size;
    u32 offset;
};
} // namespace rainfall::gl

namespace rainfall::gl {
static inline void cmdReadBytes(CmdReader* reader, void* out, u32 size) {
    memcpy(out, reader->data + reader->offset, size);
    reader->offset += size;
}

static inline u8 cmdReadU8(CmdReader* reader) {
    return reader->data[reader->offset++];
}

static inline u16 cmdReadU16(CmdReader* reader) {
    u16 value;
    rainfall::gl::cmdReadBytes(reader, &value, sizeof(value));
    return value;
}

static inline u32 cmdReadU32(CmdReader* reader) {
    u32 value;
    rainfall::gl::cmdReadBytes(reader, &value, sizeof(value));
    return value;
}

static inline s8 cmdReadS8(CmdReader* reader) {
    s8 value;
    rainfall::gl::cmdReadBytes(reader, &value, sizeof(value));
    return value;
}

static inline f32 cmdReadF32(CmdReader* reader) {
    f32 value;
    rainfall::gl::cmdReadBytes(reader, &value, sizeof(value));
    return value;
}

static void replayDisplayListToReplayState(const void* list, u32 nbytes) {
    rainfall::gx::replayDisplayListStateOnlyEx(&s_renderReplayState.gxState,
                                     s_renderReplayState.nativeEndianArrays,
                                     list, nbytes);
}
} // namespace rainfall::gl


#define g_gxState s_renderReplayState.gxState
#define g_palettes s_renderReplayState.palettes
#define s_nativeEndianArrays s_renderReplayState.nativeEndianArrays

namespace rainfall::gl {
static void decodeRenderCommands(const rainfall::gpu::FrameData* frame) {
    if (!frame || !frame->renderCommandBuffer) return;

    rainfall::gl::CmdReader reader = {
        frame->renderCommandBuffer,
        frame->renderCommandWriteOffset,
        0
    };

    while (reader.offset < reader.size) {
        switch ((rainfall::gpu::RenderCommandOpcode)rainfall::gl::cmdReadU8(&reader)) {
            case rainfall::gpu::RenderCommandOpcode::GxSetZmode:
                g_gxState.zMode.enable = (GXBool)rainfall::gl::cmdReadU8(&reader);
                g_gxState.zMode.func = (GXCompare)rainfall::gl::cmdReadU8(&reader);
                g_gxState.zMode.updateEnable = (GXBool)rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Zmode);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetZcomploc:
                g_gxState.zCompLoc = (GXBool)rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Ztex);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetZtexture:
                g_gxState.zTexture.op = (GXZTexOp)rainfall::gl::cmdReadU8(&reader);
                g_gxState.zTexture.fmt = (GXTexFmt)rainfall::gl::cmdReadU8(&reader);
                g_gxState.zTexture.bias = rainfall::gl::cmdReadU32(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Ztex);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetBlendMode:
                g_gxState.blend.mode = (GXBlendMode)rainfall::gl::cmdReadU8(&reader);
                g_gxState.blend.srcFactor = (GXBlendFactor)rainfall::gl::cmdReadU8(&reader);
                g_gxState.blend.dstFactor = (GXBlendFactor)rainfall::gl::cmdReadU8(&reader);
                g_gxState.blend.logicOp = (GXLogicOp)rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Blend);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetColorUpdate:
                g_gxState.colorUpdate = (GXBool)rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Blend);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetAlphaUpdate:
                g_gxState.alphaUpdate = (GXBool)rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Blend);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetDstAlpha:
                g_gxState.dstAlphaEnabled = (GXBool)rainfall::gl::cmdReadU8(&reader);
                g_gxState.dstAlpha = rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Tev | rainfall::gx::dirty::Blend);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetCullMode:
                g_gxState.cullMode = (GXCullMode)rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Cull);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetTexCopySrc:
                s_cmdTexCopyState.srcLeft = rainfall::gl::cmdReadU16(&reader);
                s_cmdTexCopyState.srcTop = rainfall::gl::cmdReadU16(&reader);
                s_cmdTexCopyState.srcWd = rainfall::gl::cmdReadU16(&reader);
                s_cmdTexCopyState.srcHt = rainfall::gl::cmdReadU16(&reader);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetTexCopyDst:
                s_cmdTexCopyState.dstWd = rainfall::gl::cmdReadU16(&reader);
                s_cmdTexCopyState.dstHt = rainfall::gl::cmdReadU16(&reader);
                s_cmdTexCopyState.dstFmt = (GXTexFmt)rainfall::gl::cmdReadU8(&reader);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetCopyClear:
                rainfall::gl::cmdReadBytes(&reader, &g_gxState.clearColor, sizeof(g_gxState.clearColor));
                g_gxState.clearZ = rainfall::gl::cmdReadU32(&reader);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetVtxDesc: {
                GXAttr attr = (GXAttr)rainfall::gl::cmdReadU8(&reader);
                GXAttrType type = (GXAttrType)rainfall::gl::cmdReadU8(&reader);
                if (attr < GX_VA_MAX_ATTR) {
                    g_gxState.vtxDesc[attr] = type;
                    setDirty(&g_gxState, rainfall::gx::dirty::Vertex);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetVtxDescv: {
                u8 count = rainfall::gl::cmdReadU8(&reader);
                for (u8 i = 0; i < count; i++) {
                    GXAttr attr = (GXAttr)rainfall::gl::cmdReadU8(&reader);
                    GXAttrType type = (GXAttrType)rainfall::gl::cmdReadU8(&reader);
                    if (attr < GX_VA_MAX_ATTR) g_gxState.vtxDesc[attr] = type;
                }
                setDirty(&g_gxState, rainfall::gx::dirty::Vertex);
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxClearVtxDesc:
                for (int i = 0; i < GX_VA_MAX_ATTR; i++) g_gxState.vtxDesc[i] = GX_NONE;
                setDirty(&g_gxState, rainfall::gx::dirty::Vertex);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetVtxAttrFmt: {
                GXVtxFmt vtxfmt = (GXVtxFmt)rainfall::gl::cmdReadU8(&reader);
                GXAttr attr = (GXAttr)rainfall::gl::cmdReadU8(&reader);
                GXCompCnt cnt = (GXCompCnt)rainfall::gl::cmdReadU8(&reader);
                GXCompType type = (GXCompType)rainfall::gl::cmdReadU8(&reader);
                u8 frac = rainfall::gl::cmdReadU8(&reader);
                if (vtxfmt < GX_MAX_VTXFMT && attr < GX_VA_MAX_ATTR) {
                    g_gxState.vtxFmts[vtxfmt].attrs[attr].cnt = cnt;
                    g_gxState.vtxFmts[vtxfmt].attrs[attr].type = type;
                    g_gxState.vtxFmts[vtxfmt].attrs[attr].frac = frac;
                    setDirty(&g_gxState, rainfall::gx::dirty::Vertex);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetVtxAttrFmtv: {
                GXVtxFmt vtxfmt = (GXVtxFmt)rainfall::gl::cmdReadU8(&reader);
                u8 count = rainfall::gl::cmdReadU8(&reader);
                for (u8 i = 0; i < count; i++) {
                    GXAttr attr = (GXAttr)rainfall::gl::cmdReadU8(&reader);
                    GXCompCnt cnt = (GXCompCnt)rainfall::gl::cmdReadU8(&reader);
                    GXCompType type = (GXCompType)rainfall::gl::cmdReadU8(&reader);
                    u8 frac = rainfall::gl::cmdReadU8(&reader);
                    if (vtxfmt < GX_MAX_VTXFMT && attr < GX_VA_MAX_ATTR) {
                        g_gxState.vtxFmts[vtxfmt].attrs[attr].cnt = cnt;
                        g_gxState.vtxFmts[vtxfmt].attrs[attr].type = type;
                        g_gxState.vtxFmts[vtxfmt].attrs[attr].frac = frac;
                    }
                }
                setDirty(&g_gxState, rainfall::gx::dirty::Vertex);
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetArray: {
                GXAttr attr = (GXAttr)rainfall::gl::cmdReadU8(&reader);
                const void* dataPtr = nullptr;
                rainfall::gl::cmdReadBytes(&reader, &dataPtr, sizeof(dataPtr));
                u8 stride = rainfall::gl::cmdReadU8(&reader);
                if (attr < GX_VA_MAX_ATTR) {
                    g_gxState.vtxArrays[attr].data = dataPtr;
                    g_gxState.vtxArrays[attr].stride = stride;
                    setDirty(&g_gxState, rainfall::gx::dirty::Vertex);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetArrayNativeEndian:
                s_nativeEndianArrays = (GXBool)rainfall::gl::cmdReadU8(&reader);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetTexCoordGen2: {
                GXTexCoordID dst = (GXTexCoordID)rainfall::gl::cmdReadU8(&reader);
                GXTexGenType func = (GXTexGenType)rainfall::gl::cmdReadU8(&reader);
                GXTexGenSrc src = (GXTexGenSrc)rainfall::gl::cmdReadU8(&reader);
                u32 mtx = rainfall::gl::cmdReadU32(&reader);
                GXBool normalize = (GXBool)rainfall::gl::cmdReadU8(&reader);
                u32 pt = rainfall::gl::cmdReadU32(&reader);
                if (dst >= GX_TEXCOORD0 && dst <= GX_TEXCOORD7) {
                    u32 idx = dst - GX_TEXCOORD0;
                    g_gxState.texCoordGens[idx].type = func;
                    g_gxState.texCoordGens[idx].src = src;
                    g_gxState.texCoordGens[idx].mtx = (GXTexMtx)mtx;
                    g_gxState.texCoordGens[idx].postMtx = (GXPTTexMtx)pt;
                    g_gxState.texCoordGens[idx].normalize = normalize;
                    setDirty(&g_gxState, rainfall::gx::dirty::Texgen);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetNumTexGens:
                g_gxState.numTexGens = rainfall::gl::cmdReadU8(&reader);
                for (int i = 0; i < 8; i++) g_gxState.texCoordGens[i].type = GX_TG_MTX2x4;
                setDirty(&g_gxState, rainfall::gx::dirty::Texgen);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetProjection:
                g_gxState.projType = (GXProjectionType)rainfall::gl::cmdReadU8(&reader);
                rainfall::gl::cmdReadBytes(&reader, g_gxState.projection, sizeof(rainfall::Mtx44));
                setDirty(&g_gxState, rainfall::gx::dirty::Matrix);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxLoadPosMtxImm: {
                u32 id = rainfall::gl::cmdReadU32(&reader);
                u32 idx = id / 3;
                if (idx < rainfall::gx::kPnmtx) {
                    rainfall::gl::cmdReadBytes(&reader, g_gxState.pnMtx[idx].pos, sizeof(rainfall::Mtx34));
                    setDirty(&g_gxState, rainfall::gx::dirty::Posmtx);
                } else {
                    reader.offset += sizeof(rainfall::Mtx34);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxLoadNrmMtxImm: {
                u32 id = rainfall::gl::cmdReadU32(&reader);
                u32 idx = id / 3;
                if (idx < rainfall::gx::kPnmtx) {
                    f32 tmp[3][4];
                    rainfall::gl::cmdReadBytes(&reader, tmp, sizeof(rainfall::Mtx34));
                    for (u32 r = 0; r < 3; r++) {
                        for (u32 c = 0; c < 3; c++) g_gxState.pnMtx[idx].nrm[r][c] = tmp[r][c];
                        g_gxState.pnMtx[idx].nrm[r][3] = 0.0f;
                    }
                    setDirty(&g_gxState, rainfall::gx::dirty::Posmtx);
                } else {
                    reader.offset += sizeof(rainfall::Mtx34);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxLoadNrmMtxImm3x3: {
                u32 id = rainfall::gl::cmdReadU32(&reader);
                f32 mtx[3][3];
                rainfall::gl::cmdReadBytes(&reader, mtx, sizeof(mtx));
                u32 idx = id / 3;
                if (idx < rainfall::gx::kPnmtx) {
                    for (int i = 0; i < 3; i++) {
                        for (int j = 0; j < 3; j++) g_gxState.pnMtx[idx].nrm[i][j] = mtx[i][j];
                        g_gxState.pnMtx[idx].nrm[i][3] = 0.0f;
                    }
                    setDirty(&g_gxState, rainfall::gx::dirty::Posmtx);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetCurrentMtx: {
                u32 id = rainfall::gl::cmdReadU32(&reader);
                u32 idx = id / 3;
                if (idx < rainfall::gx::kPnmtx) {
                    g_gxState.currentPnMtx = idx;
                    setDirty(&g_gxState, rainfall::gx::dirty::Posmtx);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxLoadTexMtxImm: {
                u32 id = rainfall::gl::cmdReadU32(&reader);
                GXTexMtxType type = (GXTexMtxType)rainfall::gl::cmdReadU8(&reader);
                f32 temp34[3][4] = {};
                if (type == GX_MTX3x4) {
                    rainfall::gl::cmdReadBytes(&reader, temp34, sizeof(temp34));
                } else {
                    f32 temp24[2][4];
                    rainfall::gl::cmdReadBytes(&reader, temp24, sizeof(temp24));
                    for (int i = 0; i < 2; i++)
                        for (int j = 0; j < 4; j++)
                            temp34[i][j] = temp24[i][j];
                    for (int j = 0; j < 4; j++)
                        temp34[2][j] = (j == 2) ? 1.0f : 0.0f;
                }

                if (id >= GX_PTTEXMTX0) {
                    u32 ptIdx = (id - GX_PTTEXMTX0) / 3;
                    if (ptIdx < rainfall::gx::kPttexmtx) {
                        memcpy(g_gxState.ptTexMtx[ptIdx], temp34, sizeof(temp34));
                        g_gxState.ptTexMtxValid[ptIdx] = GX_TRUE;
                        setDirty(&g_gxState, rainfall::gx::dirty::Matrix);
                    }
                } else {
                    u32 slotIdx = (id >= 30) ? (id - 30) / 3 : id;
                    if (slotIdx < rainfall::gx::kTexmtx) {
                        memcpy(g_gxState.texMtx[slotIdx], temp34, sizeof(temp34));
                        g_gxState.texMtxValid[slotIdx] = GX_TRUE;
                        setDirty(&g_gxState, rainfall::gx::dirty::Matrix);
                    }
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetViewport:
                g_gxState.vpLeft = rainfall::gl::cmdReadF32(&reader);
                g_gxState.vpTop = rainfall::gl::cmdReadF32(&reader);
                g_gxState.vpWidth = rainfall::gl::cmdReadF32(&reader);
                g_gxState.vpHeight = rainfall::gl::cmdReadF32(&reader);
                g_gxState.vpNearZ = rainfall::gl::cmdReadF32(&reader);
                g_gxState.vpFarZ = rainfall::gl::cmdReadF32(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Viewport);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetScissor:
                g_gxState.scissorLeft = rainfall::gl::cmdReadU32(&reader);
                g_gxState.scissorTop = rainfall::gl::cmdReadU32(&reader);
                g_gxState.scissorWidth = rainfall::gl::cmdReadU32(&reader);
                g_gxState.scissorHeight = rainfall::gl::cmdReadU32(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Viewport);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetClipMode:
                g_gxState.clipMode = (GXClipMode)rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Blend);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetNumChans:
                g_gxState.numChans = rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Lighting);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetChanCtrl: {
                GXChannelID chan = (GXChannelID)rainfall::gl::cmdReadU8(&reader);
                GXBool enable = (GXBool)rainfall::gl::cmdReadU8(&reader);
                GXColorSrc amb = (GXColorSrc)rainfall::gl::cmdReadU8(&reader);
                GXColorSrc mat = (GXColorSrc)rainfall::gl::cmdReadU8(&reader);
                u32 lightMask = rainfall::gl::cmdReadU32(&reader);
                GXDiffuseFn diff = (GXDiffuseFn)rainfall::gl::cmdReadU8(&reader);
                GXAttnFn attn = (GXAttnFn)rainfall::gl::cmdReadU8(&reader);
                int idx = -1;
                switch (chan) {
                    case GX_COLOR0: idx = 0; break;
                    case GX_ALPHA0: idx = 1; break;
                    case GX_COLOR1: idx = 2; break;
                    case GX_ALPHA1: idx = 3; break;
                    default: break;
                }
                if (idx >= 0) {
                    g_gxState.channelConfig[idx].lightingEnabled = enable ? GX_TRUE : GX_FALSE;
                    g_gxState.channelConfig[idx].ambSrc = amb;
                    g_gxState.channelConfig[idx].matSrc = mat;
                    g_gxState.channelConfig[idx].lightMask = lightMask;
                    g_gxState.channelConfig[idx].diffFn = diff;
                    g_gxState.channelConfig[idx].attnFn = attn;
                    setDirty(&g_gxState, rainfall::gx::dirty::Lighting);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetChanAmbColor: {
                GXChannelID chan = (GXChannelID)rainfall::gl::cmdReadU8(&reader);
                GXColor color;
                rainfall::gl::cmdReadBytes(&reader, &color, sizeof(color));
                int idx = -1;
                switch (chan) {
                    case GX_COLOR0: idx = 0; break;
                    case GX_ALPHA0: idx = 1; break;
                    case GX_COLOR1: idx = 2; break;
                    case GX_ALPHA1: idx = 3; break;
                    default: break;
                }
                if (idx >= 0) {
                    g_gxState.chanAmbColor[idx] = color;
                    setDirty(&g_gxState, rainfall::gx::dirty::Lighting);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetChanMatColor: {
                GXChannelID chan = (GXChannelID)rainfall::gl::cmdReadU8(&reader);
                GXColor color;
                rainfall::gl::cmdReadBytes(&reader, &color, sizeof(color));
                int idx = -1;
                switch (chan) {
                    case GX_COLOR0: idx = 0; break;
                    case GX_ALPHA0: idx = 1; break;
                    case GX_COLOR1: idx = 2; break;
                    case GX_ALPHA1: idx = 3; break;
                    default: break;
                }
                if (idx >= 0) {
                    g_gxState.chanMatColor[idx] = color;
                    setDirty(&g_gxState, rainfall::gx::dirty::Lighting);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxLoadLightObjImm: {
                GXLightID light = (GXLightID)rainfall::gl::cmdReadU8(&reader);
                u32 idx = 0;
                u32 id = (u32)light;
                while (id > 1) { id >>= 1; idx++; }
                rainfall::LightState lightState = {};
                lightState.posX = rainfall::gl::cmdReadF32(&reader);
                lightState.posY = rainfall::gl::cmdReadF32(&reader);
                lightState.posZ = rainfall::gl::cmdReadF32(&reader);
                lightState.dirX = rainfall::gl::cmdReadF32(&reader);
                lightState.dirY = rainfall::gl::cmdReadF32(&reader);
                lightState.dirZ = rainfall::gl::cmdReadF32(&reader);
                GXColor color;
                rainfall::gl::cmdReadBytes(&reader, &color, sizeof(color));
                lightState.color.r = color.r * (1.0f / 255.0f);
                lightState.color.g = color.g * (1.0f / 255.0f);
                lightState.color.b = color.b * (1.0f / 255.0f);
                lightState.color.a = color.a * (1.0f / 255.0f);
                lightState.a0 = rainfall::gl::cmdReadF32(&reader);
                lightState.a1 = rainfall::gl::cmdReadF32(&reader);
                lightState.a2 = rainfall::gl::cmdReadF32(&reader);
                lightState.k0 = rainfall::gl::cmdReadF32(&reader);
                lightState.k1 = rainfall::gl::cmdReadF32(&reader);
                lightState.k2 = rainfall::gl::cmdReadF32(&reader);
                if (idx < rainfall::gx::kLights) {
                    g_gxState.lights[idx] = lightState;
                    setDirty(&g_gxState, rainfall::gx::dirty::Lighting);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetFog: {
                GXColor color;
                g_gxState.fog.type = (GXFogType)rainfall::gl::cmdReadU8(&reader);
                g_gxState.fog.startZ = rainfall::gl::cmdReadF32(&reader);
                g_gxState.fog.endZ = rainfall::gl::cmdReadF32(&reader);
                g_gxState.fog.nearZ = rainfall::gl::cmdReadF32(&reader);
                g_gxState.fog.farZ = rainfall::gl::cmdReadF32(&reader);
                rainfall::gl::cmdReadBytes(&reader, &color, sizeof(color));
                g_gxState.fog.color.r = color.r * (1.0f / 255.0f);
                g_gxState.fog.color.g = color.g * (1.0f / 255.0f);
                g_gxState.fog.color.b = color.b * (1.0f / 255.0f);
                g_gxState.fog.color.a = color.a * (1.0f / 255.0f);
                {
                    f32 coef[3];
                    rainfall::render::fog::computeCoefs(
                        (u8)g_gxState.fog.type, g_gxState.fog.startZ, g_gxState.fog.endZ,
                        g_gxState.fog.nearZ, g_gxState.fog.farZ, coef);
                    rainfall::dl::setFogCoefs(coef[0], coef[1], coef[2]);
                }
                setDirty(&g_gxState, rainfall::gx::dirty::Fog);
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetFogColor: {
                GXColor color;
                rainfall::gl::cmdReadBytes(&reader, &color, sizeof(color));
                g_gxState.fog.color.r = color.r * (1.0f / 255.0f);
                g_gxState.fog.color.g = color.g * (1.0f / 255.0f);
                g_gxState.fog.color.b = color.b * (1.0f / 255.0f);
                g_gxState.fog.color.a = color.a * (1.0f / 255.0f);
                setDirty(&g_gxState, rainfall::gx::dirty::Fog);
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetFogRangeAdj: {
                g_gxState.fog.rangeAdjEnable = rainfall::gl::cmdReadU8(&reader);
                g_gxState.fog.rangeAdjCenter = rainfall::gl::cmdReadU16(&reader);
                rainfall::gl::cmdReadBytes(&reader, g_gxState.fog.rangeAdjTable, sizeof(g_gxState.fog.rangeAdjTable));
                setDirty(&g_gxState, rainfall::gx::dirty::Fog);
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevColorIn: {
                GXTevStageID stage = (GXTevStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_TEVSTAGE) {
                    g_gxState.tevStages[stage].colorIn.a = (GXTevColorArg)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].colorIn.b = (GXTevColorArg)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].colorIn.c = (GXTevColorArg)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].colorIn.d = (GXTevColorArg)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                } else {
                    reader.offset += 4;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevAlphaIn: {
                GXTevStageID stage = (GXTevStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_TEVSTAGE) {
                    g_gxState.tevStages[stage].alphaIn.a = (GXTevAlphaArg)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].alphaIn.b = (GXTevAlphaArg)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].alphaIn.c = (GXTevAlphaArg)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].alphaIn.d = (GXTevAlphaArg)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                } else {
                    reader.offset += 4;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevColorOp: {
                GXTevStageID stage = (GXTevStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_TEVSTAGE) {
                    g_gxState.tevStages[stage].colorOp.op = (GXTevOp)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].colorOp.bias = (GXTevBias)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].colorOp.scale = (GXTevScale)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].colorOp.clamp = (GXBool)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].colorOp.outReg = (GXTevRegID)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                } else {
                    reader.offset += 5;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevAlphaOp: {
                GXTevStageID stage = (GXTevStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_TEVSTAGE) {
                    g_gxState.tevStages[stage].alphaOp.op = (GXTevOp)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].alphaOp.bias = (GXTevBias)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].alphaOp.scale = (GXTevScale)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].alphaOp.clamp = (GXBool)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].alphaOp.outReg = (GXTevRegID)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                } else {
                    reader.offset += 5;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevColor: {
                GXTevRegID id = (GXTevRegID)rainfall::gl::cmdReadU8(&reader);
                GXColor color;
                rainfall::gl::cmdReadBytes(&reader, &color, sizeof(color));
                if (id < GX_MAX_TEVREG) {
                    g_gxState.tevRegs[id].r = color.r;
                    g_gxState.tevRegs[id].g = color.g;
                    g_gxState.tevRegs[id].b = color.b;
                    g_gxState.tevRegs[id].a = color.a;
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevColorS10: {
                GXTevRegID id = (GXTevRegID)rainfall::gl::cmdReadU8(&reader);
                GXColorS10 color;
                rainfall::gl::cmdReadBytes(&reader, &color, sizeof(color));
                if (id < GX_MAX_TEVREG) {
                    g_gxState.tevRegs[id] = color;
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevKcolor: {
                GXTevKColorID id = (GXTevKColorID)rainfall::gl::cmdReadU8(&reader);
                GXColor color;
                rainfall::gl::cmdReadBytes(&reader, &color, sizeof(color));
                if (id < GX_MAX_KCOLOR) {
                    g_gxState.tevKColors[id] = color;
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevKcolorSel: {
                GXTevStageID stage = (GXTevStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_TEVSTAGE) {
                    g_gxState.tevStages[stage].kcSel = (GXTevKColorSel)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                } else {
                    reader.offset += 1;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevKalphaSel: {
                GXTevStageID stage = (GXTevStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_TEVSTAGE) {
                    g_gxState.tevStages[stage].kaSel = (GXTevKAlphaSel)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                } else {
                    reader.offset += 1;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevSwapMode: {
                GXTevStageID stage = (GXTevStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_TEVSTAGE) {
                    g_gxState.tevStages[stage].rasSwap = (GXTevSwapSel)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].texSwap = (GXTevSwapSel)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                } else {
                    reader.offset += 2;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevSwapModeTable: {
                GXTevSwapSel table = (GXTevSwapSel)rainfall::gl::cmdReadU8(&reader);
                if (table < GX_MAX_TEVSWAP) {
                    g_gxState.tevSwapTable[table].red = (GXTevColorChan)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevSwapTable[table].green = (GXTevColorChan)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevSwapTable[table].blue = (GXTevColorChan)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevSwapTable[table].alpha = (GXTevColorChan)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                } else {
                    reader.offset += 4;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevOrder: {
                GXTevStageID stage = (GXTevStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_TEVSTAGE) {
                    g_gxState.tevStages[stage].texCoordId = (GXTexCoordID)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].texMapId = (GXTexMapID)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.tevStages[stage].channelId = (GXChannelID)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                } else {
                    reader.offset += 3;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetNumTevStages:
                g_gxState.numTevStages = rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Tev);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetAlphaCompare:
                g_gxState.alphaCompare.comp0 = (GXCompare)rainfall::gl::cmdReadU8(&reader);
                g_gxState.alphaCompare.ref0 = rainfall::gl::cmdReadU8(&reader);
                g_gxState.alphaCompare.op = (GXAlphaOp)rainfall::gl::cmdReadU8(&reader);
                g_gxState.alphaCompare.comp1 = (GXCompare)rainfall::gl::cmdReadU8(&reader);
                g_gxState.alphaCompare.ref1 = rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Alpha);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetNumIndStages:
                g_gxState.numIndStages = rainfall::gl::cmdReadU8(&reader);
                setDirty(&g_gxState, rainfall::gx::dirty::Indirect);
                break;

            case rainfall::gpu::RenderCommandOpcode::GxSetIndTexOrder: {
                GXIndTexStageID stage = (GXIndTexStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_INDTEXSTAGE) {
                    g_gxState.indStages[stage].texCoordId = (GXTexCoordID)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.indStages[stage].texMapId = (GXTexMapID)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Indirect);
                } else {
                    reader.offset += 2;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetIndTexCoordScale: {
                GXIndTexStageID stage = (GXIndTexStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_INDTEXSTAGE) {
                    g_gxState.indStages[stage].scaleS = (GXIndTexScale)rainfall::gl::cmdReadU8(&reader);
                    g_gxState.indStages[stage].scaleT = (GXIndTexScale)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Indirect);
                } else {
                    reader.offset += 2;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetIndTexMtx: {
                GXIndTexMtxID mtxId = (GXIndTexMtxID)rainfall::gl::cmdReadU8(&reader);
                f32 offset[2][3];
                rainfall::gl::cmdReadBytes(&reader, offset, sizeof(offset));
                s8 scaleExp = rainfall::gl::cmdReadS8(&reader);
                if (mtxId >= GX_ITM_0 && mtxId <= GX_ITM_2) {
                    int idx = mtxId - GX_ITM_0;
                    memcpy(g_gxState.indTexMtx[idx].mtx, offset, sizeof(offset));
                    g_gxState.indTexMtx[idx].scaleExp = (s8)((((s32)scaleExp + 17) & 0x1F) - 17);
                    setDirty(&g_gxState, rainfall::gx::dirty::Indirect);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevDirect: {
                GXTevStageID stage = (GXTevStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_TEVSTAGE) {
                    rainfall::TevStage* tev = &g_gxState.tevStages[stage];
                    tev->indTexStage = GX_INDTEXSTAGE0;
                    tev->indTexFormat = GX_ITF_8;
                    tev->indTexBiasSel = GX_ITB_NONE;
                    tev->indTexAlphaSel = GX_ITBA_OFF;
                    tev->indTexMtxId = GX_ITM_OFF;
                    tev->indTexWrapS = GX_ITW_OFF;
                    tev->indTexWrapT = GX_ITW_OFF;
                    tev->indTexUseOrigLOD = GX_FALSE;
                    tev->indTexAddPrev = GX_FALSE;
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev | rainfall::gx::dirty::Indirect);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxSetTevIndirect: {
                GXTevStageID stage = (GXTevStageID)rainfall::gl::cmdReadU8(&reader);
                if (stage < GX_MAX_TEVSTAGE) {
                    rainfall::TevStage* tev = &g_gxState.tevStages[stage];
                    tev->indTexStage = (GXIndTexStageID)rainfall::gl::cmdReadU8(&reader);
                    tev->indTexFormat = (GXIndTexFormat)rainfall::gl::cmdReadU8(&reader);
                    tev->indTexBiasSel = (GXIndTexBiasSel)rainfall::gl::cmdReadU8(&reader);
                    tev->indTexMtxId = (GXIndTexMtxID)rainfall::gl::cmdReadU8(&reader);
                    tev->indTexWrapS = (GXIndTexWrap)rainfall::gl::cmdReadU8(&reader);
                    tev->indTexWrapT = (GXIndTexWrap)rainfall::gl::cmdReadU8(&reader);
                    tev->indTexAddPrev = (GXBool)rainfall::gl::cmdReadU8(&reader);
                    tev->indTexUseOrigLOD = (GXBool)rainfall::gl::cmdReadU8(&reader);
                    tev->indTexAlphaSel = (GXIndTexAlphaSel)rainfall::gl::cmdReadU8(&reader);
                    setDirty(&g_gxState, rainfall::gx::dirty::Tev | rainfall::gx::dirty::Indirect);
                } else {
                    reader.offset += 9;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxLoadTexObj: {
                GXTexMapID id = (GXTexMapID)rainfall::gl::cmdReadU8(&reader);
                const void* dataPtr = nullptr;
                rainfall::gl::cmdReadBytes(&reader, &dataPtr, sizeof(dataPtr));
                u16 width = rainfall::gl::cmdReadU16(&reader);
                u16 height = rainfall::gl::cmdReadU16(&reader);
                u8 format = rainfall::gl::cmdReadU8(&reader);
                u8 wrapS = rainfall::gl::cmdReadU8(&reader);
                u8 wrapT = rainfall::gl::cmdReadU8(&reader);
                u8 minFilter = rainfall::gl::cmdReadU8(&reader);
                u8 magFilter = rainfall::gl::cmdReadU8(&reader);
                u32 tlutIdx = rainfall::gl::cmdReadU32(&reader);
                f32 lodBias = rainfall::gl::cmdReadF32(&reader);
                u8 maxAniso = rainfall::gl::cmdReadU8(&reader);
                f32 minLOD = rainfall::gl::cmdReadF32(&reader);
                f32 maxLOD = rainfall::gl::cmdReadF32(&reader);
                if (id < GX_MAX_TEXMAP) {
                    g_gxState.textures[id].valid = GX_TRUE;
                    g_gxState.textures[id].data = dataPtr;
                    g_gxState.textures[id].width = width;
                    g_gxState.textures[id].height = height;
                    g_gxState.textures[id].format = (GXTexFmt)format;
                    g_gxState.textures[id].wrapS = (GXTexWrapMode)wrapS;
                    g_gxState.textures[id].wrapT = (GXTexWrapMode)wrapT;
                    g_gxState.textures[id].minFilter = (GXTexFilter)minFilter;
                    g_gxState.textures[id].magFilter = (GXTexFilter)magFilter;
                    g_gxState.textures[id].tlutName = tlutIdx;
                    g_gxState.textures[id].lodBias = lodBias;
                    g_gxState.textures[id].maxAniso = maxAniso;
                    g_gxState.textures[id].minLOD = minLOD;
                    g_gxState.textures[id].maxLOD = maxLOD;
                    g_gxState.textures[id].gpuTexture = nullptr;
                    setDirty(&g_gxState, rainfall::gx::dirty::Texture);
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxLoadTlut: {
                u32 id = rainfall::gl::cmdReadU32(&reader);
                u32 fmt = rainfall::gl::cmdReadU32(&reader);
                u16 entries = rainfall::gl::cmdReadU16(&reader);
                if (id < GX_MAX_PALETTES) {
                    g_palettes[id].valid = true;
                    g_palettes[id].format = fmt;
                    g_palettes[id].numEntries = entries;
                    s_sharedPalettes[id].valid = true;
                    s_sharedPalettes[id].format = fmt;
                    s_sharedPalettes[id].numEntries = entries;
                    for (u32 i = 0; i < entries; i++) {
                        GXColor rgba = {};
                        const u8* src = reader.data + reader.offset;
                        switch ((GXTlutFmt)fmt) {
                            case GX_TL_IA8:
                                rgba.a = src[0];
                                rgba.r = src[1];
                                rgba.g = src[1];
                                rgba.b = src[1];
                                break;
                            case GX_TL_RGB565: {
                                u16 pixel = (src[0] << 8) | src[1];
                                rgba.r = ((pixel >> 11) & 0x1F) << 3 | (((pixel >> 11) & 0x1F) >> 2);
                                rgba.g = ((pixel >> 5) & 0x3F) << 2 | (((pixel >> 5) & 0x3F) >> 4);
                                rgba.b = (pixel & 0x1F) << 3 | ((pixel & 0x1F) >> 2);
                                rgba.a = 255;
                                break;
                            }
                            case GX_TL_RGB5A3: {
                                u16 pixel = (src[0] << 8) | src[1];
                                if (pixel & 0x8000) {
                                    rgba.r = ((pixel >> 10) & 0x1F) << 3 | (((pixel >> 10) & 0x1F) >> 2);
                                    rgba.g = ((pixel >> 5) & 0x1F) << 3 | (((pixel >> 5) & 0x1F) >> 2);
                                    rgba.b = (pixel & 0x1F) << 3 | ((pixel & 0x1F) >> 2);
                                    rgba.a = 255;
                                } else {
                                    rgba.a = ((pixel >> 12) & 0x7) << 5 | (((pixel >> 12) & 0x7) << 2) | (((pixel >> 12) & 0x7) >> 1);
                                    rgba.r = ((pixel >> 8) & 0xF) << 4 | ((pixel >> 8) & 0xF);
                                    rgba.g = ((pixel >> 4) & 0xF) << 4 | ((pixel >> 4) & 0xF);
                                    rgba.b = (pixel & 0xF) << 4 | (pixel & 0xF);
                                }
                                break;
                            }
                            default:
                                rgba.r = rgba.g = rgba.b = 128;
                                rgba.a = 255;
                                break;
                        }
                        g_palettes[id].rgba[i][0] = rgba.r;
                        g_palettes[id].rgba[i][1] = rgba.g;
                        g_palettes[id].rgba[i][2] = rgba.b;
                        g_palettes[id].rgba[i][3] = rgba.a;
                        s_sharedPalettes[id].rgba[i][0] = rgba.r;
                        s_sharedPalettes[id].rgba[i][1] = rgba.g;
                        s_sharedPalettes[id].rgba[i][2] = rgba.b;
                        s_sharedPalettes[id].rgba[i][3] = rgba.a;
                        reader.offset += 2;
                    }
                } else {
                    reader.offset += (u32)entries * 2u;
                }
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::GxCallDisplayList: {
                u32 nbytes = rainfall::gl::cmdReadU32(&reader);
                const void* list = reader.data + reader.offset;
                rainfall::gl::replayDisplayListToReplayState(list, nbytes);
                reader.offset += nbytes;
                break;
            }

            case rainfall::gpu::RenderCommandOpcode::Invalid:
            default:
                rainfall::logging::error("gl", "unknown render command opcode %u", (unsigned)reader.data[reader.offset - 1]);
                return;
        }
    }
}
} // namespace rainfall::gl


#undef s_nativeEndianArrays
#undef g_palettes
#undef g_gxState

namespace rainfall::gl {
static void executeColorCopyBlit(const rainfall::gpu::EFBCopyCmd& efb, GLuint destTexture) {
    if (!destTexture) return;

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_efbCopyFbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, destTexture, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_resolveFbo);

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    rainfall::gl::invalidateCachedDrawState();

    int gameW = s_initParams.gameWidth  > 0 ? s_initParams.gameWidth  : 640;
    int gameH = s_initParams.gameHeight > 0 ? s_initParams.gameHeight : 480;
    rainfall::efb::ScaledSrcRect src = {};
    rainfall::efb::copyScaleSrcRect(efb.srcX, efb.srcY, efb.srcW, efb.srcH, s_renderWidth, s_renderHeight,
                          gameW, gameH, &src);
    if (src.w <= 0 || src.h <= 0) {
        glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
        return;
    }

    int srcX1 = src.x + src.w;
    int srcY1 = src.yBottom + src.h;
    const GLenum filter =
        rainfall::efb::copyUseNearestFilter(efb.nearestFilter) ? GL_NEAREST : GL_LINEAR;

    u16 dstW = 0, dstH = 0;
    rainfall::gl::efbComputeCap(0, efb.dstW, efb.dstH, &dstW, &dstH);

    glBlitFramebuffer(src.x, src.yBottom, srcX1, srcY1,
                      0, (int)dstH, (int)dstW, 0,
                      GL_COLOR_BUFFER_BIT, filter);

    const int bloomRadius = rainfall::efb::copyBloomBlurRadius(rainfall::renderer::isBloomBlurEnabled(), efb.isCtf, efb.dstW, efb.dstH, dstW);
    if (bloomRadius > 0) {
        rainfall::efb::bloomBlurGL((unsigned int)destTexture, dstW, dstH, bloomRadius);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
    rainfall::gl::invalidateCachedDrawState();
}

static void executeDepthCopyIA8(const rainfall::gpu::EFBCopyCmd& efb, GLuint destTex) {
    if (!destTex || !s_depthToIA8Program) return;

    int gameW = s_initParams.gameWidth  > 0 ? s_initParams.gameWidth  : 640;
    int gameH = s_initParams.gameHeight > 0 ? s_initParams.gameHeight : 480;
    rainfall::efb::ScaledSrcRect src = {};
    rainfall::efb::copyScaleSrcRect(efb.srcX, efb.srcY, efb.srcW, efb.srcH, s_renderWidth, s_renderHeight,
                          gameW, gameH, &src);
    if (src.w <= 0 || src.h <= 0) return;

    float nl = (float)src.x / (float)s_renderWidth;
    float nb = (float)src.yBottom / (float)s_renderHeight;
    float nw = (float)src.w  / (float)s_renderWidth;
    float nh = (float)src.h  / (float)s_renderHeight;

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_efbCopyFbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, destTex, 0);
    glViewport(0, 0, efb.dstW, efb.dstH);

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_STENCIL_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_FALSE);

    glUseProgram(s_depthToIA8Program);
    glActiveTexture(GL_TEXTURE0);
    glBindSampler(0, 0);
    glBindTexture(GL_TEXTURE_2D, s_resolveDepthTex);
    if (s_depthToIA8_uDepthTex >= 0) glUniform1i(s_depthToIA8_uDepthTex, 0);
    if (s_depthToIA8_uSrcRect  >= 0) glUniform4f(s_depthToIA8_uSrcRect, nl, nb + nh, nw, -nh);
    if (s_depthToIA8_uDstSize  >= 0) glUniform2f(s_depthToIA8_uDstSize, (float)efb.dstW, (float)efb.dstH);

    glBindVertexArray(s_depthToIA8Vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindVertexArray(0);

    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);

    rainfall::gl::invalidateCachedDrawState();
}

static void peekZResolvePending() {
    if (!s_cpuDepthBuffer || s_peekZRing.inFlight == 0) return;
    const bool reversedDepth = rainfall::gl::reversedDepthActive();

    while (s_peekZRing.inFlight > 0) {
        const int slot = s_peekZRing.read;
        if (!s_peekZPbo[slot]) {
            rainfall::gpu::peekzRingPop(s_peekZRing);
            continue;
        }

        u32 sparseCount = s_peekZRing.count[slot];
        if (sparseCount > rainfall::gpu::kPeekzMax) sparseCount = rainfall::gpu::kPeekzMax;

        glBindBuffer(GL_PIXEL_PACK_BUFFER, s_peekZPbo[slot]);
        void* mapped = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0,
                                        (GLsizeiptr)(sparseCount * sizeof(float)),
                                        GL_MAP_READ_BIT);
        if (mapped) {
            float depthSamples[rainfall::gpu::kPeekzMax];
            const float* src = static_cast<const float*>(mapped);
            for (u32 i = 0; i < sparseCount; i++) {
                float depthVal = src[i];
                if (reversedDepth) depthVal = 1.0f - depthVal;
                depthSamples[i] = depthVal;
                s_cpuDepthBuffer[i] = depthVal;
            }
            glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
            rainfall::renderer::publishDepthSamples(sparseCount, s_peekZRing.px[slot], s_peekZRing.py[slot],
                                          depthSamples);
        }
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        rainfall::gpu::peekzRingPop(s_peekZRing);
    }
}

static void readBackDepthToCPU(const rainfall::gpu::FrameData* frameData) {
    if (!s_cpuDepthBuffer || !frameData) return;

    peekZResolvePending();

    u32 sparseCount = frameData->peekZRequestCount;
    if (sparseCount == 0) return;
    if (sparseCount > rainfall::gpu::kPeekzMax) sparseCount = rainfall::gpu::kPeekzMax;

    const int dlSlot = peekZAcquireDlSlot();
    if (dlSlot < 0) return;

    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_resolveFbo);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, s_peekZPbo[dlSlot]);

    float gameW = s_initParams.gameWidth  > 0 ? (float)s_initParams.gameWidth  : 640.0f;
    float gameH = s_initParams.gameHeight > 0 ? (float)s_initParams.gameHeight : 480.0f;
    float scX = (float)s_renderWidth / gameW;
    float scY = (float)s_renderHeight / gameH;

    for (u32 i = 0; i < sparseCount; i++) {
        u32 px = (u32)(frameData->peekZRequestX[i] * scX);
        u32 py = (u32)(frameData->peekZRequestY[i] * scY);
        if (px >= (u32)s_renderWidth) px = s_renderWidth - 1;
        if (py >= (u32)s_renderHeight) py = s_renderHeight - 1;

        const u32 glY = s_renderHeight - 1 - py;
        glReadPixels(px, glY, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT,
                     (void*)(uintptr_t)(i * sizeof(float)));
    }

    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    rainfall::gpu::peekzRingStore(s_peekZRing, dlSlot, frameData, sparseCount);
    rainfall::gpu::peekzRingCommit(s_peekZRing);
}

static GLuint s_pokeZProgram = 0;
static GLint  s_pokeZ_uRect    = -1;
static GLint  s_pokeZ_uRender  = -1;
static GLint  s_pokeZ_uDepth   = -1;
static GLuint s_pokeZVao       = 0;
static GLuint s_pokeZTex       = 0;
static u32    s_pokeZTexW      = 0;
static u32    s_pokeZTexH      = 0;
static std::vector<u32>   s_pokeZDirtyZ24;
static std::vector<float> s_pokeZDepth;
} // namespace rainfall::gl


namespace rainfall::gl {
static void destroyPokeZ() {
    if (s_pokeZProgram) { glDeleteProgram(s_pokeZProgram);      s_pokeZProgram = 0; }
    if (s_pokeZVao)     { glDeleteVertexArrays(1, &s_pokeZVao); s_pokeZVao     = 0; }
    if (s_pokeZTex)     { glDeleteTextures(1, &s_pokeZTex);     s_pokeZTex     = 0; }
    s_pokeZTexW = 0;
    s_pokeZTexH = 0;
}

static bool createPokeZProgram() {
    static const std::string vsSrc = std::string(rainfall::gl::kGlslVersion) +
        "void main() {\n"
        "    vec2 uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);\n"
        "    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);\n"
        "}\n";
    static const std::string fsSrc = std::string(rainfall::gl::kGlslVersion) +
        "uniform sampler2D uDepthTex;\n"
        "uniform vec4 uRect;\n"
        "uniform vec2 uRenderSize;\n"
        "out vec4 fragColor;\n"
        "void main() {\n"
        "    vec2 pos = vec2(gl_FragCoord.x, uRenderSize.y - gl_FragCoord.y);\n"
        "    gl_FragDepth = texelFetch(uDepthTex, ivec2(pos - uRect.xy), 0).r;\n"
        "    fragColor = vec4(0.0);\n"
        "}\n";

    GLuint vs = compileStage(GL_VERTEX_SHADER,   vsSrc.c_str());
    GLuint fs = compileStage(GL_FRAGMENT_SHADER, fsSrc.c_str());
    if (!vs || !fs) { glDeleteShader(vs); glDeleteShader(fs); return false; }

    s_pokeZProgram = linkSimple(vs, fs);
    glDeleteShader(vs);
    glDeleteShader(fs);
    if (!s_pokeZProgram) return false;

    s_pokeZ_uRect   = glGetUniformLocation(s_pokeZProgram, "uRect");
    s_pokeZ_uRender = glGetUniformLocation(s_pokeZProgram, "uRenderSize");
    s_pokeZ_uDepth  = glGetUniformLocation(s_pokeZProgram, "uDepthTex");
    glGenVertexArrays(1, &s_pokeZVao);
    return true;
}

static void applyPokeZ(bool willClearDepth) {
    rainfall::render::efb::pokeZInit();
    if (s_pokeZDirtyZ24.empty())
        s_pokeZDirtyZ24.resize((size_t)rainfall::render::efb::kPokeZWidth *
                               (size_t)rainfall::render::efb::kPokeZHeight);

    rainfall::render::efb::PokeZDirtyRect dirty = {};
    if (!rainfall::render::efb::pokeZTakeDirty(&dirty, s_pokeZDirtyZ24.data(),
                                               (u32)s_pokeZDirtyZ24.size())) {
        if (willClearDepth) rainfall::render::efb::pokeZOnDepthClear();
        return;
    }
    if (!s_pokeZProgram && !rainfall::gl::createPokeZProgram()) return;

    const float gameW = s_initParams.gameWidth  > 0 ? (float)s_initParams.gameWidth  : 640.0f;
    const float gameH = s_initParams.gameHeight > 0 ? (float)s_initParams.gameHeight : 480.0f;
    const float scaleX = (float)s_renderWidth / gameW;
    const float scaleY = (float)s_renderHeight / gameH;
    float rect[4] = {(float)dirty.x * scaleX, (float)dirty.y * scaleY,
                     (float)dirty.w * scaleX, (float)dirty.h * scaleY};
    if (rect[2] < 1.0f) rect[2] = 1.0f;
    if (rect[3] < 1.0f) rect[3] = 1.0f;

    const u32 count = (u32)dirty.w * dirty.h;
    s_pokeZDepth.resize(count);
    const bool reversed = rainfall::gl::reversedDepthActive();
    for (u32 i = 0; i < count; i++) {
        const float rev = rainfall::render::efb::gxZ24ToReversedDepth(s_pokeZDirtyZ24[i]);
        s_pokeZDepth[i] = reversed ? rev : 1.0f - rev;
    }

    if (!s_pokeZTex) glGenTextures(1, &s_pokeZTex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, s_pokeZTex);
    if (s_pokeZTexW != dirty.w || s_pokeZTexH != dirty.h) {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, dirty.w, dirty.h, 0, GL_RED, GL_FLOAT, nullptr);
        s_pokeZTexW = dirty.w;
        s_pokeZTexH = dirty.h;
    }
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dirty.w, dirty.h, GL_RED, GL_FLOAT, s_pokeZDepth.data());

    GLint sx = (GLint)rect[0];
    GLint sy = (GLint)rect[1];
    GLint sw = (GLint)(rect[2] + 0.5f);
    GLint sh = (GLint)(rect[3] + 0.5f);
    if (sx < 0) { sw += sx; sx = 0; }
    if (sy < 0) { sh += sy; sy = 0; }
    if (sx + sw > s_renderWidth)  sw = s_renderWidth - sx;
    if (sy + sh > s_renderHeight) sh = s_renderHeight - sy;

    if (sw > 0 && sh > 0) {
        glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
        glViewport(0, 0, s_renderWidth, s_renderHeight);
        glDepthRange(0.0, 1.0);
        glEnable(GL_SCISSOR_TEST);
        glScissor(sx, s_renderHeight - (sy + sh), sw, sh);
        glDisable(GL_BLEND);
        glDisable(GL_CULL_FACE);
        glDisable(GL_STENCIL_TEST);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_ALWAYS);
        glDepthMask(GL_TRUE);
        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);

        glUseProgram(s_pokeZProgram);
        if (s_pokeZ_uDepth  >= 0) glUniform1i(s_pokeZ_uDepth, 0);
        if (s_pokeZ_uRect   >= 0) glUniform4f(s_pokeZ_uRect, rect[0], rect[1], rect[2], rect[3]);
        if (s_pokeZ_uRender >= 0) glUniform2f(s_pokeZ_uRender, (float)s_renderWidth, (float)s_renderHeight);
        glBindVertexArray(s_pokeZVao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glBindVertexArray(0);
        glUseProgram(0);

        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDisable(GL_SCISSOR_TEST);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    rainfall::gl::invalidateCachedDrawState();
}
} // namespace rainfall::gl


namespace rainfall::gl {
static void clearOffscreenWithColor(float r, float g, float b, float a) {
    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
    glViewport(0, 0, s_renderWidth, s_renderHeight);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glClearColor(r, g, b, a);
    glClearDepth(rainfall::gl::reversedDepthActive() ? 0.0 : 1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    rainfall::gl::invalidateCachedDrawState();
    rainfall::gl::applyPokeZ(true);
}

static void clearOffscreenEFBRegion(u16 srcX, u16 srcY, u16 srcW, u16 srcH,
                                    float r, float g, float b, float a) {
    const float gameW = s_initParams.gameWidth  > 0 ? (float)s_initParams.gameWidth  : 640.0f;
    const float gameH = s_initParams.gameHeight > 0 ? (float)s_initParams.gameHeight : 480.0f;
    const float scaleX = (float)s_renderWidth / gameW;
    const float scaleY = (float)s_renderHeight / gameH;

    GLint scX = (GLint)(srcX * scaleX);
    GLint scYTop = (GLint)(srcY * scaleY);
    GLsizei scW = (GLsizei)(srcW * scaleX);
    GLsizei scH = (GLsizei)(srcH * scaleY);
    if (scX < 0) { scW += scX; scX = 0; }
    if (scYTop < 0) { scH += scYTop; scYTop = 0; }
    if (scX + scW > s_renderWidth) scW = s_renderWidth - scX;
    if (scYTop + scH > s_renderHeight) scH = s_renderHeight - scYTop;
    if (scW <= 0 || scH <= 0) return;

    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
    glViewport(0, 0, s_renderWidth, s_renderHeight);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glClearDepth(rainfall::gl::reversedDepthActive() ? 0.0 : 1.0);
    glDisable(GL_SCISSOR_TEST);
    glClear(GL_DEPTH_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(scX, s_renderHeight - (scYTop + scH), scW, scH);
    glClearColor(r, g, b, a);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    rainfall::gl::invalidateCachedDrawState();
}
} // namespace rainfall::gl


bool rainfall::backend::GL::supportsDepthAwareRefraction() {
    return rainfall::gl::s_sceneDepthSnapshotTex != 0 && rainfall::gl::s_sceneDepthSnapshotFbo != 0;
}

namespace rainfall::gl {
static void snapshotSceneDepth(const gpu::FrameData* frameData, u32 startCmd, u32 endCmd) {
    if (!gpu::commandRangeSamplesSceneDepth(frameData, startCmd, endCmd))
        return;

    s_sceneDepthSnapshotValid = false;
    if (!s_sceneDepthSnapshotFbo || !s_offscreenFbo)
        return;

    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_offscreenFbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_sceneDepthSnapshotFbo);
    glDisable(GL_SCISSOR_TEST);
    glDepthMask(GL_TRUE);
    invalidateCachedDrawState();
    glBlitFramebuffer(0, 0, s_renderWidth, s_renderHeight,
                      0, 0, s_renderWidth, s_renderHeight,
                      GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);

    s_sceneDepthSnapshotValid = true;
}

unsigned int getSceneDepthSnapshot() {
    return s_sceneDepthSnapshotValid ? s_sceneDepthSnapshotTex : 0;
}

static void ensureEfbSavedColorTarget() {
    if (s_efbSavedColorFbo) return;
    glGenRenderbuffers(1, &s_efbSavedColorRbo);
    glBindRenderbuffer(GL_RENDERBUFFER, s_efbSavedColorRbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, s_renderWidth, s_renderHeight);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    glGenFramebuffers(1, &s_efbSavedColorFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s_efbSavedColorFbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                              GL_RENDERBUFFER, s_efbSavedColorRbo);
    {
        const GLenum drawBufs[] = { GL_COLOR_ATTACHMENT0 };
        glDrawBuffers(1, drawBufs);
        glReadBuffer(GL_COLOR_ATTACHMENT0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
}

static void efbColorSnapshot(bool save) {
    if (!s_offscreenFbo) return;
    if (save) ensureEfbSavedColorTarget();
    if (!s_efbSavedColorFbo) return;

    glBindFramebuffer(GL_READ_FRAMEBUFFER, save ? s_offscreenFbo : s_efbSavedColorFbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, save ? s_efbSavedColorFbo : s_offscreenFbo);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    invalidateCachedDrawState();
    glBlitFramebuffer(0, 0, s_renderWidth, s_renderHeight,
                      0, 0, s_renderWidth, s_renderHeight,
                      GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
}

static void flushDrawRangeToOffscreen(gpu::FrameData* frameData,
                                          u32 startCmd,
                                          u32 endCmd,
                                          bool clear,
                                          float clearR,
                                          float clearG,
                                          float clearB,
                                          float clearA) {
    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
    glViewport(0, 0, s_renderWidth, s_renderHeight);
    if (clear) {
        glDisable(GL_SCISSOR_TEST);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthMask(GL_TRUE);
        glClearColor(clearR, clearG, clearB, clearA);
        glClearDepth(rainfall::gl::reversedDepthActive() ? 0.0 : 1.0);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        rainfall::gl::invalidateCachedDrawState();
    }
    rainfall::gl::applyPokeZ(clear);
    rainfall::gl::snapshotSceneDepth(frameData, startCmd, endCmd);
    rainfall::gl::flushDrawCommandRangeInternal(s_vertexBuffer, s_vao, frameData, startCmd, endCmd,
                                      0, 0, s_renderWidth, s_renderHeight);
}

static void resolveOffscreen(bool resolveDepth = false) {
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_offscreenFbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_resolveFbo);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    rainfall::gl::invalidateCachedDrawState();

    glBlitFramebuffer(0, 0, s_renderWidth, s_renderHeight,
                      0, 0, s_renderWidth, s_renderHeight,
                      GL_COLOR_BUFFER_BIT, GL_NEAREST);

    if (resolveDepth) {
        glBlitFramebuffer(0, 0, s_renderWidth, s_renderHeight,
                          0, 0, s_renderWidth, s_renderHeight,
                          GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, s_offscreenFbo);
}

static void blitGameToWindow(GLuint colorTex, bool mirror, bool viBlack) {
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glViewport(0, 0, s_windowWidth, s_windowHeight);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    if (!viBlack) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, s_resolveFbo);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorTex, 0);
        glReadBuffer(GL_COLOR_ATTACHMENT0);

        const GLint dstLeft = s_viewport.x;
        const GLint dstRight = s_viewport.x + s_viewport.width;
        const GLint dstX0 = mirror ? dstRight : dstLeft;
        const GLint dstY0 = s_windowHeight - (s_viewport.y + s_viewport.height);
        const GLint dstX1 = mirror ? dstLeft : dstRight;
        const GLint dstY1 = dstY0 + s_viewport.height;
        glBlitFramebuffer(0, 0, s_renderWidth, s_renderHeight,
                          dstX0, dstY0, dstX1, dstY1,
                          GL_COLOR_BUFFER_BIT, GL_LINEAR);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_resolveColorTex, 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    rainfall::gl::invalidateCachedDrawState();
}

static void presentOverlayAndSwap(void* imguiDrawData) {
    if (!rainfall::gl::isContextHeld()) {
        if (!rainfall::gl::acquireContext()) return;
        if (s_onGLPresentOverlay) {
            glViewport(0, 0, s_windowWidth, s_windowHeight);
            s_onGLPresentOverlay(s_windowWidth, s_windowHeight);
        }
#if RAINFALL_DEV_MODE
        glViewport(0, 0, s_windowWidth, s_windowHeight);
        rainfall::dev::overlayRenderGL(imguiDrawData);
#endif
        s_window->swapGLBuffers();
        rainfall::gl::releaseContext();
        return;
    }
    if (s_onGLPresentOverlay) {
        glViewport(0, 0, s_windowWidth, s_windowHeight);
        s_onGLPresentOverlay(s_windowWidth, s_windowHeight);
    }
#if RAINFALL_DEV_MODE
    glViewport(0, 0, s_windowWidth, s_windowHeight);
    rainfall::dev::overlayRenderGL(imguiDrawData);
#endif
    s_window->swapGLBuffers();
}

static bool setVSync(bool enabled) {
    return s_window && s_window->setGLSwapInterval(s_glctx, enabled ? 1 : 0);
}

static void applyRenderScale(float scale) {
    if (scale < 1.0f) scale = 1.0f;
    int newW = (int)(s_gameW * scale);
    int newH = (int)(s_gameH * scale);
    if (newW == s_renderWidth && newH == s_renderHeight) return;

    glFinish();

    s_renderWidth  = newW;
    s_renderHeight = newH;

    deleteOffscreenTargets();
    createOffscreenTargets();
    createDepthToIA8Pipeline();
#if RF_POST_PROCESSING
    rainfall::postprocess::glOnResize((u32)s_renderWidth, (u32)s_renderHeight);
#endif

    free(s_cpuDepthBuffer);
    s_peekZWidth   = (u32)s_renderWidth;
    s_peekZHeight  = (u32)s_renderHeight;
    s_cpuDepthBuffer = (float*)calloc(rainfall::gpu::kPeekzMax, sizeof(float));
    for (u32 i = 0; i < rainfall::gpu::kPeekzMax; i++) {
        s_cpuDepthBuffer[i] = 1.0f;
    }
    peekZCreatePbos();
    rainfall::renderer::resetDepthCache();

    g_rfRenderState.renderWidth    = s_renderWidth;
    g_rfRenderState.renderHeight   = s_renderHeight;
    g_rfRenderState.cpuDepthBuffer = s_cpuDepthBuffer;
    g_rfRenderState.peekZWidth     = s_peekZWidth;
    g_rfRenderState.peekZHeight    = s_peekZHeight;

    g_rfBackend->setWindowViewport(0, 0, s_renderWidth, s_renderHeight);
}

static void primeFrameEFBTextures(const gpu::FrameData* frameData) {
    rainfall::renderer::helpers::forEachEfbDest(frameData, [](const gpu::EFBCopyCmd& efb) {
        rainfall::gl::efbGetOrCreate(efb.destPtr, efb.dstW, efb.dstH, efb.isDepth);
        rainfall::gl::efbNoteIsCtf(efb.destPtr, efb.isCtf);
    });
}

static void processFrame(gpu::FrameData* frameData) {
    if (!frameData) return;

#if RAINFALL_DEV_MODE
    rainfall::dev::statsBeginFrame();
#endif

    rainfall::gl::setInstancingAllowed(true);
    rainfall::gl::flushDeferredTextureCreates();

    int vsync = s_pendingVSync.exchange(-1, std::memory_order_acquire);
    if (vsync >= 0) {
        rainfall::gl::setVSync(vsync == 1);
    }

    float pendingScale = s_pendingRenderScale.exchange(-1.0f, std::memory_order_acquire);
    if (pendingScale >= 0.0f) {
        rainfall::gl::applyRenderScale(pendingScale);
    }

    refreshWindowViewportFromWindow();

    g_rfRenderState.lastDrawCount     = s_lastDrawCount.load(std::memory_order_relaxed);
    g_rfRenderState.lastPreMergeCount = s_lastPreMergeCount.load(std::memory_order_relaxed);
    g_rfRenderState.lastVertexBytes   = s_lastVertexBytes.load(std::memory_order_relaxed);

    if (frameData->commandCount > 0 && (frameData->cpuWriteOffset > 0 || frameData->indexWriteOffset > 0)) {
        uploadFrameVertices(frameData);
    }
    rainfall::gl::flushPersistentVertexUploads();

    rainfall::gl::textureFlushUploads();
    rainfall::gl::primeFrameEFBTextures(frameData);
    if (frameData->commandCount > 0 && s_pipelinesReady) {
        rainfall::gl::invalidateCachedDrawState();
        rainfall::gl::prepareUniformStreamsForFrame(frameData);
        rainfall::gl::prepareDrawCommandRange(frameData, 0, frameData->commandCount);
    }

    const float clearR = frameData->clearColor[0];
    const float clearG = frameData->clearColor[1];
    const float clearB = frameData->clearColor[2];
    const float clearA = frameData->clearColor[3];

    bool hasEFBCopies = frameData->efbCopyCount > 0;
    if (hasEFBCopies && s_pipelinesReady) {
        auto clearPendingRegion = [](const gpu::EFBCopyCmd* pending) {
            clearOffscreenEFBRegion(pending->srcX, pending->srcY, pending->srcW, pending->srcH,
                                    pending->clearR / 255.0f, pending->clearG / 255.0f,
                                    pending->clearB / 255.0f, pending->clearA / 255.0f);
        };

        rainfall::efb::runSplitPasses(
            frameData,
            [&](u32 cmdStart, u32 cmdEnd, bool firstPass, const gpu::EFBCopyCmd* pending) {
                if (cmdStart < cmdEnd) {
                    rainfall::gl::prepareDrawCommandRange(frameData, cmdStart, cmdEnd);
                    if (pending) clearPendingRegion(pending);
                    rainfall::gl::flushDrawRangeToOffscreen(frameData, cmdStart, cmdEnd, firstPass,
                                                            clearR, clearG, clearB, clearA);
                } else if (pending) {
                    clearPendingRegion(pending);
                } else {
                    clearOffscreenWithColor(clearR, clearG, clearB, clearA);
                }
            },
            [&](const gpu::EFBCopyCmd& efb) {
                if (efb.kind != efb::kCopyKindTexture) {
                    efbColorSnapshot(efb.kind == efb::kCopyKindSaveColor);
                    rainfall::gl::invalidateRasterStateAfterPass();
                    return rainfall::efb::CopyOutcome::Skipped;
                }
                GLuint destTex = (GLuint)(uintptr_t)rainfall::gl::efbGetOrCreate(
                    efb.destPtr, efb.dstW, efb.dstH, efb.isDepth);
                rainfall::gl::efbNoteIsCtf(efb.destPtr, efb.isCtf);
                if (efb.isDepth) {
                    rainfall::gl::resolveOffscreen(true);
                    executeDepthCopyIA8(efb, destTex);
                } else {
                    rainfall::gl::resolveOffscreen(false);
                    executeColorCopyBlit(efb, destTex);
                }
                rainfall::gl::invalidateRasterStateAfterPass();
                return rainfall::efb::CopyOutcome::Handled;
            },
            []() { return true; },
            [&](u32 cmdStart, const gpu::EFBCopyCmd* pending) {
                rainfall::gl::prepareDrawCommandRange(frameData, cmdStart, frameData->commandCount);
                if (pending) clearPendingRegion(pending);
                rainfall::gl::flushDrawRangeToOffscreen(frameData, cmdStart, frameData->commandCount,
                                                        false, 0, 0, 0, 0);
            });
    } else {
        if (frameData->commandCount > 0 && s_pipelinesReady) {
            rainfall::gl::flushDrawRangeToOffscreen(frameData, 0, frameData->commandCount,
                                          true, clearR, clearG, clearB, clearA);
        } else {
            clearOffscreenWithColor(clearR, clearG, clearB, clearA);
        }
    }

    if (s_vertexBufferFences[s_vertexBufferIdx]) glDeleteSync(s_vertexBufferFences[s_vertexBufferIdx]);
    s_vertexBufferFences[s_vertexBufferIdx] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);

    bool needDepthResolve = (frameData->peekZRequestCount > 0);
#if RF_POST_PROCESSING
    needDepthResolve = needDepthResolve || (rainfall::postprocess::isActive());
#endif
    rainfall::gl::resolveOffscreen(needDepthResolve);
    rainfall::gl::serviceScreenshot();
    rainfall::gl::serviceEfbReadback(frameData);
    rainfall::gl::peekZResolvePending();
    if (frameData->peekZRequestCount > 0) {
        readBackDepthToCPU(frameData);
    }
    rainfall::gl::flushDeferredTextureCreates();

    GLuint finalColorTex = s_resolveColorTex;
#if RF_POST_PROCESSING
    if (!frameData->viBlack) {
        rainfall::postprocess::glExecute(s_resolveColorTex, s_resolveDepthTex,
                               (u32)s_renderWidth, (u32)s_renderHeight, &finalColorTex);
    }
#endif
    rainfall::gl::blitGameToWindow(finalColorTex, frameData->mirrorMode != 0, frameData->viBlack != 0);

    rainfall::texturecache::flushDeferred();
    g_rfBackend->efbFlushDeferredDestroy();
    rainfall::deferred::flushDeferredReleases();
}

static void renderThreadMain() {
    if (s_initParams.onRenderThreadStart) {
        s_initParams.onRenderThreadStart(s_initParams.renderThreadUserData);
    }
    for (;;) {
        u32 frameIndex = 0xFFFFFFFFu;
        {
            std::unique_lock<std::mutex> lock(s_threadedState.frameMutex);
            u64 waitStartNs = 0;
            if (!s_threadedState.renderThreadStop && s_threadedState.frameSubmitQueueCount == 0) {
                waitStartNs = rainfall::platform::getTicksNS();
            }
            s_threadedState.frameCv.wait(lock, []() {
                return s_threadedState.renderThreadStop ||
                       s_threadedState.frameSubmitQueueCount > 0;
            });
            if (waitStartNs != 0) {
                u64 nowNs = rainfall::platform::getTicksNS();
                s_threadedState.renderThreadWaitAccumMs +=
                    rainfall::gpu::threadedNsToMs(nowNs - waitStartNs);
                rainfall::gpu::threadedPublishRenderThreadStats(&s_threadedState, nowNs);
            }

            if (s_threadedState.renderThreadStop) break;
            if (!rainfall::gpu::threadedTryDequeueFrameIndexLocked(&s_threadedState, &frameIndex)) continue;
        }

        if (!rainfall::gl::acquireContext()) {
            rainfall::logging::error("gl", "SDL_GL_MakeCurrent failed on render thread");
#if RAINFALL_DEV_MODE
            rainfall::dev::overlayFreeDrawData(s_frameQueue.frames[frameIndex].imguiDrawData);
            s_frameQueue.frames[frameIndex].imguiDrawData = nullptr;
#endif
            rainfall::gpu::threadedReleaseFrameSlot(&s_threadedState, frameIndex);
            rainfall::renderthread::noteFrameDone();
            continue;
        }

        u64 frameStartNs = rainfall::platform::getTicksNS();
        gpu::FrameData* processedFrame = &s_frameQueue.frames[frameIndex];

        rainfall::gl::processFrame(processedFrame);

#if RAINFALL_DEV_MODE
        rainfall::dev::statsEndFrame(processedFrame->preMergeCommandCount, processedFrame->postMergeCommandCount,
                           processedFrame->cpuWriteOffset, processedFrame->uniformWriteOffset,
                           gpu::kRingBufferSize, gpu::kUniformBufferSize);
#endif

        rainfall::gl::presentOverlayAndSwap(processedFrame->imguiDrawData);
#if RAINFALL_DEV_MODE
        rainfall::dev::overlayFreeDrawData(processedFrame->imguiDrawData);
        processedFrame->imguiDrawData = nullptr;
#endif

        rainfall::gl::releaseContext();

        rainfall::gpu::threadedReleaseFrameSlot(&s_threadedState, frameIndex);

        rainfall::gpu::threadedRecordRenderFrame(&s_threadedState, frameStartNs,
                                                 rainfall::platform::getTicksNS());

#if RAINFALL_DEV_MODE
        rainfall::dev::overlaySetRenderStats(g_rfRenderState.lastRenderFrameMs, g_rfRenderState.lastRenderThreadWaitMs,
                                   processedFrame->postMergeCommandCount, processedFrame->preMergeCommandCount);
#endif

        rainfall::renderthread::noteFrameDone();
    }
}

static void releaseWindow() {
    rainfall::renderer::helpers::releaseOwnedWindow(s_window, s_ownsWindow);
}
} // namespace rainfall::gl


bool rainfall::backend::GL::init(const rainfall::backend::InitParams* params) {
    if (rainfall::gl::s_initialized) return true;
    if (!params) return false;
    rainfall::gl::s_initParams    = *params;
    rainfall::gl::pipelineSetShaderCacheDir(params->shaderCacheDir);
    rainfall::gl::pipelineSetGameBase((float)params->gameWidth, (float)params->gameHeight);
    rainfall::gl::s_onEvent       = params->onEvent;
    rainfall::gl::s_getClearColor = params->getClearColor;
    rainfall::gl::s_onGLPresentOverlay = params->onGLPresentOverlay;

    rainfall::gl::s_window = params->window ? params->window : &rainfall::gl::s_ownedWindow;
    rainfall::gl::s_ownsWindow = params->window == nullptr;
    if (!rainfall::gl::s_ownsWindow && !rainfall::gl::s_window->isValid()) {
        rainfall::logging::error("gl", "host window is not valid");
        rainfall::gl::releaseWindow();
        return false;
    }

    int gameW = params->gameWidth  > 0 ? params->gameWidth  : 640;
    int gameH = params->gameHeight > 0 ? params->gameHeight : 480;
    int winW  = params->windowWidth  > 0 ? params->windowWidth  : 640;
    int winH  = params->windowHeight > 0 ? params->windowHeight : 480;
    if (!rainfall::gl::s_ownsWindow) {
        rainfall::gl::s_window->getSizeInPixels(&winW, &winH);
        if (winW <= 0 || winH <= 0) {
            rainfall::gl::s_window->getSize(&winW, &winH);
        }
    }
    float winAspect = (winH > 0) ? (float)winW / (float)winH : 4.0f / 3.0f;

    int renderW = gameW;
    int renderH = gameH;
    if (winAspect > 4.0f / 3.0f + 0.01f) {
        renderW = (int)(gameH * winAspect);
    }
    rainfall::gl::s_gameW = renderW;
    rainfall::gl::s_gameH = gameH;
    rainfall::gl::s_gameAspectRatio.store((float)renderW / (float)renderH, std::memory_order_relaxed);

    float scale = params->renderScale;
    if (scale < 1.0f) scale = 1.0f;
    rainfall::gl::s_renderWidth  = (int)(renderW * scale);
    rainfall::gl::s_renderHeight = (int)(renderH * scale);

    rainfall::gl::s_windowWidth = rainfall::gl::s_ownsWindow
        ? (params->windowWidth > 0 ? params->windowWidth : rainfall::gl::s_renderWidth)
        : (winW > 0 ? winW : rainfall::gl::s_renderWidth);
    rainfall::gl::s_windowHeight = rainfall::gl::s_ownsWindow
        ? (params->windowHeight > 0 ? params->windowHeight : rainfall::gl::s_renderHeight)
        : (winH > 0 ? winH : rainfall::gl::s_renderHeight);

    g_rfRenderState.gameWidth       = rainfall::gl::s_gameW;
    g_rfRenderState.gameHeight      = rainfall::gl::s_gameH;
    g_rfRenderState.renderWidth     = rainfall::gl::s_renderWidth;
    g_rfRenderState.renderHeight    = rainfall::gl::s_renderHeight;
    g_rfRenderState.windowWidth     = rainfall::gl::s_windowWidth;
    g_rfRenderState.windowHeight    = rainfall::gl::s_windowHeight;
    g_rfRenderState.gameAspectRatio = rainfall::gl::s_gameAspectRatio.load(std::memory_order_relaxed);

    rainfall::logging::info("gl", "gl init: gameW=%d gameH=%d winW=%d winH=%d renderW=%d renderH=%d",
            gameW, gameH, winW, winH, rainfall::gl::s_renderWidth, rainfall::gl::s_renderHeight);

    if (rainfall::gl::s_ownsWindow) {
        if (!rainfall::window::initSubsystem()) {
            rainfall::logging::error("gl", "window::initSubsystem failed");
            rainfall::gl::releaseWindow();
            return false;
        }

        rainfall::window::configureGLAttributes();

        u32 windowFlags = rainfall::window_flags::Opengl | rainfall::window_flags::Resizable;
        if (params->windowMode == rainfall::WindowMode::Borderless) {
            windowFlags = rainfall::window_flags::Opengl | rainfall::window_flags::Borderless;
        } else if (params->windowMode == rainfall::WindowMode::Fullscreen) {
            windowFlags = rainfall::window_flags::Opengl | rainfall::window_flags::Fullscreen;
        }

        const char* title = params->windowTitle ? params->windowTitle : "Rainfall";
        if (!rainfall::gl::s_window->create(title, rainfall::gl::s_windowWidth, rainfall::gl::s_windowHeight, windowFlags)) {
            rainfall::logging::error("gl", "Window::create failed");
            rainfall::gl::releaseWindow();
            return false;
        }

#if !defined(__SWITCH__) && !defined(__ANDROID__) && !PLATFORM_IOS
        rainfall::gl::s_window->applyWindowMode(static_cast<rainfall::WindowMode>(params->windowMode),
                                  rainfall::gl::s_windowWidth, rainfall::gl::s_windowHeight);

        int actualW = 0;
        int actualH = 0;
        rainfall::gl::s_window->getSizeInPixels(&actualW, &actualH);
        if (actualW <= 0 || actualH <= 0) {
            rainfall::gl::s_window->getSize(&actualW, &actualH);
        }
        if (actualW > 0 && actualH > 0) {
            rainfall::gl::s_windowWidth  = actualW;
            rainfall::gl::s_windowHeight = actualH;
            g_rfRenderState.windowWidth  = rainfall::gl::s_windowWidth;
            g_rfRenderState.windowHeight = rainfall::gl::s_windowHeight;
        }
#endif
    }

    rainfall::gl::s_glctx = rainfall::gl::s_window->createGLContext();
    if (!rainfall::gl::s_glctx) {
        rainfall::logging::error("gl", "createGLContext failed");
        rainfall::gl::releaseWindow();
        return false;
    }
    if (!rainfall::gl::acquireContext()) {
        rainfall::gl::s_window->destroyGLContext(rainfall::gl::s_glctx);
        rainfall::gl::s_glctx = nullptr;
        rainfall::gl::releaseWindow();
        return false;
    }
    rainfall::gl::s_window->setGLSwapInterval(rainfall::gl::s_glctx, 0);

    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(rainfall::gl::procAddressLoader))) {
        rainfall::logging::error("gl", "gladLoadGLLoader failed");
        rainfall::gl::releaseContext();
        rainfall::gl::s_window->destroyGLContext(rainfall::gl::s_glctx);
        rainfall::gl::s_glctx = nullptr;
        rainfall::gl::releaseWindow();
        return false;
    }

    rainfall::window::setActive(rainfall::gl::s_window);

#if RAINFALL_DEV_MODE
    if (rainfall::dev::commonInit()) {
        rainfall::dev::overlayInitGL(static_cast<SDL_Window*>(rainfall::gl::s_window->getNativeHandle()));
    }
    rainfall::gl::s_devInitialized = true;
#endif

    const char* glVersionStr = (const char*)glGetString(GL_VERSION);
    int glMajor = 0;
    int glMinor = 0;
    bool glIsGles = false;
    rainfall::gl::parseVersionString(glVersionStr, &glMajor, &glMinor, &glIsGles);

    rainfall::gl::s_viewportIndexedf = nullptr;
    if (!glIsGles && (glMajor > 4 || (glMajor == 4 && glMinor >= 1) || rainfall::gl::hasExtension("GL_ARB_viewport_array"))) {
        rainfall::gl::s_viewportIndexedf = (rainfall::gl::ViewportIndexedfProc)rainfall::gl::procAddressLoader("glViewportIndexedf");
    }
    rainfall::logging::info("gl", "GL version: %s", glVersionStr ? glVersionStr : "(unknown)");
    rainfall::logging::info("gl", "GL renderer: %s", glGetString(GL_RENDERER));
    #if RAINFALL_USE_GLES3
    if (glMajor < 3 || (glMajor == 3 && glMinor < 1)) {
        rainfall::logging::error("gl", "OpenGL ES 3.1 required (got %s)",
    #else
    if (glMajor < 3 || (glMajor == 3 && glMinor < 3)) {
        rainfall::logging::error("gl", "OpenGL 3.3 core required (got %s)",
    #endif
                 glVersionStr ? glVersionStr : "unknown");
        rainfall::gl::releaseContext();
        rainfall::gl::s_window->destroyGLContext(rainfall::gl::s_glctx);
        rainfall::gl::s_glctx = nullptr;
        rainfall::gl::releaseWindow();
        return false;
    }

    reversedDepth = rainfall::gl::enableClipControl(glMajor, glMinor, glIsGles);
    rainfall::logging::info("gl", "reversed depth: %s", reversedDepth ? "on" : "off");
#if RAINFALL_USE_GLES3
    lodBiasInShader = true;
#endif

    rainfall::gl::s_peekZWidth  = (u32)rainfall::gl::s_renderWidth;
    rainfall::gl::s_peekZHeight = (u32)rainfall::gl::s_renderHeight;
    rainfall::gl::s_cpuDepthBuffer = (float*)calloc(rainfall::gpu::kPeekzMax, sizeof(float));
    if (!rainfall::gl::s_cpuDepthBuffer) {
        rainfall::logging::error("gl", "Failed to allocate CPU depth buffer");
        rainfall::gl::releaseContext();
        rainfall::gl::s_window->destroyGLContext(rainfall::gl::s_glctx);
        rainfall::gl::s_glctx = nullptr;
        rainfall::gl::releaseWindow();
        return false;
    }
    for (u32 i = 0; i < rainfall::gpu::kPeekzMax; i++) {
        rainfall::gl::s_cpuDepthBuffer[i] = 1.0f;
    }
    rainfall::gl::peekZCreatePbos();
    rainfall::renderer::resetDepthCache();

    rainfall::gl::createOffscreenTargets();
    rainfall::gl::createDepthToIA8Pipeline();

    glGenVertexArrays(4, rainfall::gl::s_vaos);
    glGenBuffers(4, rainfall::gl::s_vertexBuffers);
    glGenBuffers(1, &rainfall::gl::s_indexBufferGL);
    for (int i = 0; i < 4; i++) {
        glBindVertexArray(rainfall::gl::s_vaos[i]);
        glBindBuffer(GL_ARRAY_BUFFER, rainfall::gl::s_vertexBuffers[i]);
        glBufferData(GL_ARRAY_BUFFER, rainfall::gpu::kRingBufferSize, nullptr, GL_STREAM_DRAW);
        rainfall::gl::backendSetupVertexAttribs();
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, rainfall::gl::s_indexBufferGL);
    }
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, rainfall::gpu::kRingBufferSize / 4, nullptr, GL_STREAM_DRAW);
    rainfall::gl::s_vertexBufferIdx = 0;
    rainfall::gl::s_vertexBuffer = rainfall::gl::s_vertexBuffers[0];
    rainfall::gl::s_vao = rainfall::gl::s_vaos[0];
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    rainfall::frame::tripleBufferInit(&rainfall::gl::s_frameQueue,
                               rainfall::gpu::kRingBufferSize,
                               rainfall::gpu::kUniformBufferSize,
                               rainfall::gpu::kMaxDrawCommands);
    g_rfRenderState.frameData = nullptr;

    rainfall::gpu::threadedSubmissionStateReset(&rainfall::gl::s_threadedState);
#if defined(__APPLE__)
    if (rainfall::gl::s_ownsWindow) {
        rainfall::gl::s_threadedState.macosWaitPumpEvent = [](void* event) {
            if (rainfall::gl::s_onEvent) {
                rainfall::gl::s_onEvent(event);
            }
        };
    }
#endif
    memset(&rainfall::gl::s_renderReplayState, 0, sizeof(rainfall::gl::s_renderReplayState));
    rainfall::gx::state::init(&rainfall::gl::s_renderReplayState.gxState);

    rainfall::gl::backendBootstrapInit();

    rainfall::gl::s_initialized = true;

    setWindowViewport(0, 0, rainfall::gl::s_renderWidth, rainfall::gl::s_renderHeight);
    rainfall::gl::recalculateViewport(rainfall::gl::s_windowWidth, rainfall::gl::s_windowHeight);

    g_rfRenderState.depthIsSampleable = true;
    g_rfRenderState.hasStencil        = false;
    g_rfRenderState.cpuDepthBuffer    = rainfall::gl::s_cpuDepthBuffer;
    g_rfRenderState.peekZWidth        = rainfall::gl::s_peekZWidth;
    g_rfRenderState.peekZHeight       = rainfall::gl::s_peekZHeight;

    float cr = 0, cg = 0, cb = 0, ca = 1;
    if (rainfall::gl::s_getClearColor) rainfall::gl::s_getClearColor(&cr, &cg, &cb, &ca);
    rainfall::gl::clearOffscreenWithColor(cr, cg, cb, ca);

    rainfall::gl::s_threadedState.currentWriteFrame =
        rainfall::gpu::threadedAcquireWriteFrameIndexBlocking(&rainfall::gl::s_threadedState);
    if (rainfall::gl::s_threadedState.currentWriteFrame == 0xFFFFFFFFu) {
        shutdown();
        return false;
    }
    rainfall::gpu::FrameData* initialFrame = &rainfall::gl::s_frameQueue.frames[rainfall::gl::s_threadedState.currentWriteFrame];
    rainfall::frame::reset(initialFrame);
    rainfall::gl::snapshotFrameClearColor(initialFrame);
    g_rfRenderState.frameData = initialFrame;
    rainfall::gpu::setGPUFrameData(initialFrame);

    rainfall::gl::releaseContext();
    rainfall::gl::s_renderThread = std::thread(rainfall::gl::renderThreadMain);
    rainfall::gl::s_threadedState.renderThreadRunning = true;
    rainfall::renderthread::noteRenderThreadActive(true);

    rainfall::gl::s_pipelinesReady = true;
    return true;
}

void rainfall::backend::GL::shutdown() {
    if (!rainfall::gl::s_initialized) return;

    {
        std::lock_guard<std::mutex> lock(rainfall::gl::s_threadedState.frameMutex);
        rainfall::gl::s_threadedState.renderThreadStop = true;
    }
    rainfall::gl::s_threadedState.frameCv.notify_all();
    if (rainfall::gl::s_threadedState.renderThreadRunning && rainfall::gl::s_renderThread.joinable()) {
        rainfall::gl::s_renderThread.join();
    }
    rainfall::gl::s_threadedState.renderThreadRunning = false;
    rainfall::renderthread::noteRenderThreadActive(false);

    rainfall::frame::tripleBufferShutdown(&rainfall::gl::s_frameQueue);

    const bool hasContext = rainfall::gl::s_glContextLockDepth > 0 || rainfall::gl::acquireContext();
    if (hasContext) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glFinish();

#if RAINFALL_DEV_MODE
        if (rainfall::gl::s_devInitialized) {
            rainfall::dev::commonShutdown();
            rainfall::gl::s_devInitialized = false;
        }
#endif

        for (int i = 0; i < 4; i++)
            rainfall::gl::waitAndClearVertexBufferFence(&rainfall::gl::s_vertexBufferFences[i]);
        rainfall::gl::destroyPersistentVertexPages();

        rainfall::texturecache::flushDeferred();
        rainfall::deferred::flushDeferredReleases();
        rainfall::gl::backendBootstrapShutdown();
        rainfall::gl::deleteOffscreenTargets();

        if (rainfall::gl::s_vertexBuffers[0]) glDeleteBuffers(4, rainfall::gl::s_vertexBuffers);
        if (rainfall::gl::s_vaos[0]) glDeleteVertexArrays(4, rainfall::gl::s_vaos);
        if (rainfall::gl::s_indexBufferGL) {
            glDeleteBuffers(1, &rainfall::gl::s_indexBufferGL);
            rainfall::gl::s_indexBufferGL = 0;
        }
        rainfall::gl::peekZDestroyPbos();
        memset(rainfall::gl::s_vertexBuffers, 0, sizeof(rainfall::gl::s_vertexBuffers));
        memset(rainfall::gl::s_vaos, 0, sizeof(rainfall::gl::s_vaos));
        rainfall::gl::s_vertexBuffer = 0;
        rainfall::gl::s_vao = 0;

        rainfall::gl::releaseContext();
    } else {
        memset(rainfall::gl::s_vertexBufferFences, 0, sizeof(rainfall::gl::s_vertexBufferFences));
        memset(rainfall::gl::s_vertexBuffers, 0, sizeof(rainfall::gl::s_vertexBuffers));
        memset(rainfall::gl::s_vaos, 0, sizeof(rainfall::gl::s_vaos));
        rainfall::gl::s_vertexBuffer = 0;
        rainfall::gl::s_vao = 0;
        memset(rainfall::gl::s_peekZPbo, 0, sizeof(rainfall::gl::s_peekZPbo));
        rainfall::gpu::peekzRingReset(rainfall::gl::s_peekZRing);
        rainfall::gl::discardPersistentVertexPages();
    }
    if (rainfall::gl::s_cpuDepthBuffer) { free(rainfall::gl::s_cpuDepthBuffer); rainfall::gl::s_cpuDepthBuffer = nullptr; }

    if (rainfall::gl::s_glctx && rainfall::gl::s_window) {
        rainfall::gl::s_window->destroyGLContext(rainfall::gl::s_glctx);
    }
    rainfall::gl::s_glctx = nullptr;
    rainfall::gl::releaseWindow();

    g_rfRenderState.frameData      = nullptr;
    g_rfRenderState.cpuDepthBuffer = nullptr;
    rainfall::gpu::setGPUFrameData(nullptr);
    rainfall::gpu::threadedSubmissionStateReset(&rainfall::gl::s_threadedState);
    memset(&rainfall::gl::s_renderReplayState, 0, sizeof(rainfall::gl::s_renderReplayState));
    g_rfRenderState.lastRenderFrameMs = 0.0f;
    g_rfRenderState.lastGameThreadWaitMs = 0.0f;
    g_rfRenderState.lastRenderThreadWaitMs = 0.0f;
    g_rfRenderState.lastGameThreadWaitCount = 0;

    rainfall::gl::s_pipelinesReady = false;
    rainfall::gl::s_initialized    = false;
    reversedDepth    = false;
}

bool rainfall::backend::GL::beginFrame() {
    if (!rainfall::gl::s_initialized) return false;
#if RAINFALL_DEV_MODE
    rainfall::dev::statsBeginFrame();
#endif
    if (rainfall::gl::s_threadedState.currentWriteFrame == 0xFFFFFFFFu) return false;
#if RAINFALL_DEV_MODE
    rainfall::dev::overlayBeginFrame();
#endif
    return true;
}

void rainfall::backend::GL::endFrame() {
    if (!rainfall::gl::s_initialized) return;

    if (rainfall::gl::s_threadedState.currentWriteFrame == 0xFFFFFFFFu) return;
    const u32 submittedFrame = rainfall::gl::s_threadedState.currentWriteFrame;
    rainfall::gpu::FrameData* submitFrame = &rainfall::gl::s_frameQueue.frames[submittedFrame];
    rainfall::dev::frameSnapshotApply(submitFrame);
    rainfall::gl::snapshotFrameClearColor(submitFrame);
    rainfall::gl::s_lastPreMergeCount = submitFrame->commandCount;
    rainfall::gl::s_lastVertexBytes = submitFrame->cpuWriteOffset;
    submitFrame->preMergeCommandCount = submitFrame->commandCount;
    rainfall::frame::finalizeCommands(submitFrame);
    u32 merged = rainfall::dev::frameSnapshotActive() ? 0 : rainfall::frame::mergeCommands(submitFrame);
    rainfall::gl::s_lastDrawCount = submitFrame->commandCount - merged;
    submitFrame->postMergeCommandCount = rainfall::gl::s_lastDrawCount;

#if RAINFALL_DEV_MODE
    submitFrame->imguiDrawData = rainfall::dev::overlayEndFrameUI();
#endif
    {
        std::lock_guard<std::mutex> lock(rainfall::gl::s_threadedState.frameMutex);
        rainfall::gpu::threadedEnqueueFrameLocked(&rainfall::gl::s_threadedState, submittedFrame);
    }
    rainfall::gl::s_threadedState.frameCv.notify_all();

    u32 nextFrame = rainfall::gpu::threadedAcquireWriteFrameIndexBlocking(&rainfall::gl::s_threadedState);

    if (nextFrame == 0xFFFFFFFFu) {
        rainfall::gl::s_threadedState.currentWriteFrame = 0xFFFFFFFFu;
        g_rfRenderState.frameData = nullptr;
        rainfall::gpu::setGPUFrameData(nullptr);
        return;
    }
    rainfall::gl::s_threadedState.currentWriteFrame = nextFrame;
    rainfall::gpu::FrameData* frameData = &rainfall::gl::s_frameQueue.frames[nextFrame];
    rainfall::frame::reset(frameData);
    g_rfRenderState.frameData = frameData;
    rainfall::gpu::setGPUFrameData(frameData);

    rainfall::gl::setInstancingAllowed(true);
}

namespace rainfall::gl {
static void onWindowEvent(void* event, void* userdata) {
    (void)userdata;
#if RAINFALL_DEV_MODE
    rainfall::dev::overlayProcessEvent(static_cast<SDL_Event*>(event));
#endif
    if (s_onEvent) s_onEvent(event);
}
} // namespace rainfall::gl


bool rainfall::backend::GL::processEvents() {
    if (!rainfall::gl::s_initialized) return false;
    if (!rainfall::gl::s_ownsWindow) return true;
    return rainfall::window::pollEvent(rainfall::gl::onWindowEvent, nullptr);
}

void rainfall::backend::GL::setGameAspectRatio(float aspect) {
    rainfall::renderer::helpers::setGameAspect(rainfall::gl::s_gameAspectRatio, aspect);
}

bool rainfall::backend::GL::depthIsSampleable() {
    return g_rfRenderState.depthIsSampleable;
}
bool rainfall::backend::GL::hasStencil() {
    return g_rfRenderState.hasStencil;
}
float* rainfall::backend::GL::getCPUDepthBuffer() {
    return g_rfRenderState.cpuDepthBuffer;
}
u32 rainfall::backend::GL::getDepthBufferWidth() {
    return g_rfRenderState.peekZWidth;
}
u32 rainfall::backend::GL::getDepthBufferHeight() {
    return g_rfRenderState.peekZHeight;
}
void rainfall::backend::GL::getStats(u32* drawCount, u32* preMergeCount, u32* vertexBytes) {
    if (drawCount)     *drawCount     = g_rfRenderState.lastDrawCount;
    if (preMergeCount) *preMergeCount = g_rfRenderState.lastPreMergeCount;
    if (vertexBytes)   *vertexBytes   = g_rfRenderState.lastVertexBytes;
}

rainfall::gpu::Handle rainfall::backend::GL::getNativeDevice() {
    return rainfall::gpu::kHandleNull;
}

#if !HAS_SDL3_GPU && (!defined(HAS_DEKO3D_BACKEND) || !HAS_DEKO3D_BACKEND)
void* rainfall::renderer::getDevice() {
    return nullptr;
}

void* rainfall::renderer::getQueue() {
    return nullptr;
}
#endif

void rainfall::backend::GL::setWindowViewport(int x, int y, int w, int h) {
    rainfall::gl::s_flushVpX = x; rainfall::gl::s_flushVpY = y; rainfall::gl::s_flushVpW = w; rainfall::gl::s_flushVpH = h;
}
