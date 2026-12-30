
#include "rainfall/render/backend.h"
#include "rainfall/render/texture/texture_pack.h"
#include "rainfall/render/gpu/sampler_params.h"
#include "rainfall/render/common/renderer_helpers.h"
#include "rainfall/render/common/draw_batching.h"
#include "rainfall/render/rf/renderer.h"
#include "rainfall/render/rf_host_alloc.h"
#include "dolphin/gx.h"
#include "rainfall/render/gx_internal/internal.h"
#include "rainfall/render/gx_internal/device.hpp"
#include "rainfall/render/common/efb_copy_policy.h"
#include "rainfall/render/common/efb_dest_table.h"
#include "rainfall/render/common/gx_render_maps.h"
#include "rainfall/render/common/sampler_cache_key.h"
#include "rainfall/render/common/uniform_matrix_pack.h"
#include "rainfall/render/texture/texture_cache.h"
#include "rainfall/render/gpu/pipeline_cache.h"
#include "rainfall/render/gpu/cache_io.h"
#include "backend_gl_internal.h"
#include "backend_gl.h"
#include "rainfall/render/common/shader_gen_common.h"
#include "rainfall/heap_diag.h"
#include "rainfall/log.h"
#include "rainfall/dev/tweaker.h"
#include "rainfall/dev/stats.h"

#include <glad/glad.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <cstddef>
#include <vector>

#include "rainfall/platform.h"
#ifdef _WIN32
#include <direct.h>
#define RF_GL_MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define RF_GL_MKDIR(p) mkdir((p), 0777)
#endif

namespace rainfall::gl {
struct Pipeline {
    GLuint program;
    GLint  samplerUniformLoc[8];
    GLenum cullFace;
    bool   cullEnabled;
    bool   depthTestEnabled;
    bool   depthWriteEnabled;
    GLenum depthFunc;
    bool   blendEnabled;
    GLenum blendSrcColor;
    GLenum blendDstColor;
    GLenum blendOpColor;
    GLenum blendSrcAlpha;
    GLenum blendDstAlpha;
    GLenum blendOpAlpha;
    bool   writeR, writeG, writeB, writeA;
    GLenum primitiveType;
};
} // namespace rainfall::gl

namespace rainfall::gl {
static constexpr GLuint kBindDrawUniforms  = 0;
static constexpr GLuint kBindStateUniforms = 1;
static constexpr GLuint kBindBoneUniforms  = 2;
static constexpr GLuint kBindFSUniforms    = 3;
static constexpr GLuint kBindFSPaletteUniforms = 4;
static constexpr GLuint kBindSceneDepthTexture = 8;
static constexpr GLuint kBindBgCopyTexture = 9;

static GLuint s_bootstrapProgram             = 0;
static rainfall::gl::Pipeline* s_bootstrapPipelineTriList   = nullptr;
static rainfall::gl::Pipeline* s_bootstrapPipelineTriStrip  = nullptr;
static rainfall::gl::Pipeline* s_bootstrapPipelineLineList  = nullptr;
static rainfall::gl::Pipeline* s_bootstrapPipelineLineStrip = nullptr;
static rainfall::gl::Pipeline* s_bootstrapPipelinePoints    = nullptr;
} // namespace rainfall::gl


namespace rainfall::gpu {
void switchPipelineCacheGL(u64 newSourceHash) {
    g_rfPipelineCache.switchCache(newSourceHash);
}
} // namespace rainfall::gpu


namespace rainfall::gl {
static std::unordered_map<u64, GLuint, std::hash<u64>, std::equal_to<u64>,
                          rainfall::HostAllocator<std::pair<const u64, GLuint> > >
    s_samplerCache;
static std::mutex                           s_samplerCacheMutex;

static bool s_instancingEnabled = true;
} // namespace rainfall::gl


namespace rainfall::gl {
struct StateCache {
    bool initialized;
    GLuint program;
    bool cullEnabled;
    GLenum cullFace;
    bool depthTestEnabled;
    GLenum depthFunc;
    bool depthWriteEnabled;
    bool blendEnabled;
    GLenum blendSrcColor;
    GLenum blendDstColor;
    GLenum blendSrcAlpha;
    GLenum blendDstAlpha;
    GLenum blendOpColor;
    GLenum blendOpAlpha;
    bool writeR, writeG, writeB, writeA;
    GLenum polygonMode;
};
} // namespace rainfall::gl

namespace rainfall::gl {
static rainfall::gl::StateCache s_stateCache = {};
} // namespace rainfall::gl


namespace rainfall::gl {
struct UniformStream {
    GLuint buffer = 0;
    GLuint buffers[4] = {};
    GLsync fences[4] = {};
    u32 bufferIdx = 0;
    u8* mapped = nullptr;
    u8* cpuShadow = nullptr;
    u32 capacity = 0;
    u32 cursor = 0;
    bool persistent = false;
    bool coherent = false;
};
} // namespace rainfall::gl

namespace rainfall::gl {
static rainfall::gl::UniformStream s_drawUniformStream = {};
static rainfall::gl::UniformStream s_drawInstStream = {};
static rainfall::gl::UniformStream s_stateUniformStream = {};
static rainfall::gl::UniformStream s_boneUniformStream = {};
static rainfall::gl::UniformStream s_fragUniformStream = {};
static rainfall::gl::UniformStream s_fragPaletteUniformStream = {};
static std::vector<u32, rainfall::HostAllocator<u32> > s_prepDrawRangeOff;
static std::vector<u32, rainfall::HostAllocator<u32> > s_prepStateRangeOff;
static std::vector<u32, rainfall::HostAllocator<u32> > s_prepBoneRangeOff;
static std::vector<u32, rainfall::HostAllocator<u32> > s_prepFragRangeOff;
static std::vector<u32, rainfall::HostAllocator<u32> > s_prepFragPaletteRangeOff;
static bool s_uniformStreamsPrepared = false;
static GLuint s_lastBoundDrawVao = 0;
static u32 s_uniformBufferOffsetAlign = 256u;

static rainfall::gpu::TexBinding s_flushTexBindings[8] = {};
static u8 s_flushNumTexBindings = 0;
static u32 s_flushTexBindingsOffset = rainfall::gpu::kTexbindingsOffsetNone;
static bool s_flushTexCacheValid = false;
static GLuint s_flushBoundTextures[8] = {};
static u64 s_flushBoundSamplers[8] = {};
static int s_flushCurrentTextureUnit = -1;

static GLuint s_whiteTexture   = 0;
static GLuint s_defaultSampler = 0;
static GLuint s_blackTexture   = 0;
static GLuint s_bgCopySampler  = 0;
} // namespace rainfall::gl


namespace rainfall::gl {
void setInstancingAllowed(bool isAllowed) {
    s_instancingEnabled = isAllowed;
}

using rainfall::renderer::helpers::alignUpU32;

static void invalidateCachedDrawStateInternal() {
    s_stateCache = {};
    s_lastBoundDrawVao = 0;
}

void invalidateCachedDrawState() {
    rainfall::gl::invalidateCachedDrawStateInternal();
    s_flushTexCacheValid = false;
}

void invalidateFlushTextureCache() {
    s_flushTexCacheValid = false;
}

void invalidateRasterStateAfterPass() {
    if (s_stateCache.initialized)
        s_stateCache.program = 0;
}

static void waitAndDeleteFence(GLsync* fence) {
    if (!fence || !*fence) return;
    // Try non-blocking first, if already signaled we avoid any sleep at all
    GLenum waitResult = glClientWaitSync(*fence, GL_SYNC_FLUSH_COMMANDS_BIT, 0);
    while (waitResult == GL_TIMEOUT_EXPIRED) {
        std::this_thread::yield();
        waitResult = glClientWaitSync(*fence, GL_SYNC_FLUSH_COMMANDS_BIT, 500000ULL);
    }
    glDeleteSync(*fence);
    *fence = nullptr;
}

static bool initUniformStream(UniformStream* stream, u32 minCapacityBytes, bool useShadow = true) {
    if (!stream) return false;
    if (stream->buffer) return true;

    glGenBuffers(1, &stream->buffer);
    if (!stream->buffer) return false;

    stream->capacity = rainfall::gl::alignUpU32(minCapacityBytes, s_uniformBufferOffsetAlign);
    glBindBuffer(GL_UNIFORM_BUFFER, stream->buffer);

    #if RAINFALL_USE_GLES3
    if (GLAD_GL_EXT_buffer_storage) {
    #else
    if (GLAD_GL_ARB_buffer_storage) {
    #endif
        const GLbitfield storageFlags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
        glBufferStorage(GL_UNIFORM_BUFFER, stream->capacity, nullptr, storageFlags);
        const GLbitfield mapFlags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
        stream->mapped = static_cast<u8*>(glMapBufferRange(GL_UNIFORM_BUFFER, 0, stream->capacity, mapFlags));
        if (stream->mapped) {
            stream->persistent = true;
            stream->coherent = true;
        }
    }
    if (!stream->persistent) {
        glDeleteBuffers(1, &stream->buffer);
        glGenBuffers(4, stream->buffers);
        for (int i = 0; i < 4; i++) {
            glBindBuffer(GL_UNIFORM_BUFFER, stream->buffers[i]);
            glBufferData(GL_UNIFORM_BUFFER, stream->capacity, nullptr, GL_STREAM_DRAW);
            stream->fences[i] = nullptr;
        }
        if (useShadow) stream->cpuShadow = static_cast<u8*>(malloc(stream->capacity));
        stream->bufferIdx = 0;
        stream->buffer = stream->buffers[0];
    }

    stream->cursor = 0;
    return true;
}

static void streamNextBuffer(UniformStream* stream) {
    if (!stream->persistent && stream->cpuShadow && stream->cursor > 0) {
        glBindBuffer(GL_UNIFORM_BUFFER, stream->buffer);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, (GLsizeiptr)stream->cursor, stream->cpuShadow);
    }

    stream->bufferIdx = (stream->bufferIdx + 1) % 4;
    stream->buffer = stream->buffers[stream->bufferIdx];

    rainfall::gl::waitAndDeleteFence(&stream->fences[stream->bufferIdx]);
}

static void shutdownUniformStream(UniformStream* stream) {
    if (!stream || !stream->buffer) return;
    for (int i = 0; i < 4; i++) {
        rainfall::gl::waitAndDeleteFence(&stream->fences[i]);
    }
    glBindBuffer(GL_UNIFORM_BUFFER, stream->buffer);
    if (stream->persistent && stream->mapped) {
        glUnmapBuffer(GL_UNIFORM_BUFFER);
        glDeleteBuffers(1, &stream->buffer);
    } else {
        glDeleteBuffers(4, stream->buffers);
    }
    if (stream->cpuShadow) {
        free(stream->cpuShadow);
        stream->cpuShadow = nullptr;
    }
    *stream = {};
}

static void beginUniformStreamUpload(UniformStream* stream) {
    if (!stream || !stream->buffer)
        return;

    if (stream->persistent) {
        rainfall::gl::waitAndDeleteFence(&stream->fences[0]);
    } else {
        rainfall::gl::streamNextBuffer(stream);
    }
    stream->cursor = 0;
}

static void endUniformStreamUpload(UniformStream* stream) {
    if (!stream || !stream->buffer)
        return;

    if (!stream->persistent && stream->cpuShadow && stream->cursor > 0) {
        glBindBuffer(GL_UNIFORM_BUFFER, stream->buffer);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, (GLsizeiptr)stream->cursor, stream->cpuShadow);
    }
}

static void replaceStreamFence(UniformStream* stream) {
    if (!stream)
        return;
    const u32 slot = stream->persistent ? 0 : stream->bufferIdx;
    if (stream->fences[slot])
        glDeleteSync(stream->fences[slot]);
    stream->fences[slot] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
}

static u32 streamUpload(UniformStream* stream, const void* data, u32 size, u32 alignment) {
    if (!stream || !stream->buffer || !data || size == 0)
        return 0;

    u32 offset = rainfall::gl::alignUpU32(stream->cursor, alignment);
    if (offset + size > stream->capacity) {
        if (stream->persistent) {
            rainfall::gl::waitAndDeleteFence(&stream->fences[0]);
        } else {
            rainfall::gl::streamNextBuffer(stream);
        }
        offset = 0;
        stream->cursor = 0;
    }

    if (stream->persistent && stream->mapped) {
        memcpy(stream->mapped + offset, data, size);
    } else if (stream->cpuShadow) {
        memcpy(stream->cpuShadow + offset, data, size);
    } else {
        glBindBuffer(GL_UNIFORM_BUFFER, stream->buffer);
        glBufferSubData(GL_UNIFORM_BUFFER, (GLintptr)offset, (GLsizeiptr)size, data);
    }

    stream->cursor = offset + size;
    return offset;
}

static GLuint textureCreateInternal(u16 width, u16 height,
                                        const u8* rgbaData, int numLevels, u8 gpuFormat = 0);
static void textureFlushUploadsInternal();

bool shaderGetOrCreate(u64 hash, const shader::Config* config,
                                       GLuint* outVS, GLuint* outFS,
                                       u32* outNumSamplers);


static void setupVertexAttribPointers(u32 baseOffset) {
    struct FloatA { GLuint loc; GLint size; GLenum type; GLboolean norm; GLuint offset; };
    static const FloatA floatAttribs[] = {
        { gpu::kAttrPosition, 3, GL_FLOAT,         GL_FALSE,  0  },
        { gpu::kAttrNormal,   3, GL_FLOAT,         GL_FALSE,  12 },
        { gpu::kAttrColor0,   4, GL_UNSIGNED_BYTE, GL_TRUE,   24 },
        { gpu::kAttrColor1,   4, GL_UNSIGNED_BYTE, GL_TRUE,   28 },
        { gpu::kAttrTex0,     2, GL_FLOAT,         GL_FALSE,  32 },
        { gpu::kAttrTex1,     2, GL_FLOAT,         GL_FALSE,  40 },
        { gpu::kAttrTex3,     2, GL_FLOAT,         GL_FALSE,  52 },
    };
    for (const auto& a : floatAttribs) {
        glEnableVertexAttribArray(a.loc);
        glVertexAttribPointer(a.loc, a.size, a.type, a.norm,
                              gpu::kFixedVertexStride,
                              (const void*)(uintptr_t)(baseOffset + a.offset));
    }
    glEnableVertexAttribArray(gpu::kAttrTex2);
    glVertexAttribIPointer(gpu::kAttrTex2, 1, GL_UNSIGNED_INT,
                           gpu::kFixedVertexStride,
                           (const void*)(uintptr_t)(baseOffset + 48));
}

void backendSetupVertexAttribs() {
    rainfall::gl::setupVertexAttribPointers(0);
}

static const char* shaderStageName(GLenum type) {
    switch (type) {
        case GL_VERTEX_SHADER:   return "vertex";
        case GL_FRAGMENT_SHADER: return "fragment";
        case GL_GEOMETRY_SHADER: return "geometry";
        default:                 return "unknown";
    }
}
} // namespace rainfall::gl


namespace rainfall::gl {
static GLuint compileShader(GLenum type, const char* source) {
    if (!source || !source[0]) {
        rainfall::logging::error("gl", "shader compile error: empty %s shader source",
                 rainfall::gl::shaderStageName(type));
        return 0;
    }

    GLuint shader = glCreateShader(type);
    if (!shader) {
        rainfall::logging::error("gl", "shader compile error: glCreateShader failed for %s shader (GL error 0x%x)",
                 rainfall::gl::shaderStageName(type), (unsigned)glGetError());
        return 0;
    }

    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint logLen = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &logLen);
        std::vector<char> log((size_t)(logLen > 0 ? logLen + 1 : 4096), '\0');
        GLsizei written = 0;
        glGetShaderInfoLog(shader, (GLsizei)log.size(), &written, log.data());
        rainfall::logging::error("gl", "%s shader compile error (logLen=%d):\n%s",
                 rainfall::gl::shaderStageName(type), (int)logLen, log.data());
        if (written <= 0) {
            rainfall::logging::error("gl", "first lines of %s shader source:\n%.512s",
                     rainfall::gl::shaderStageName(type), source);
        }
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

static void bindProgramUniformBlocks(GLuint prog) {
    GLuint idx;
    idx = glGetUniformBlockIndex(prog, "DrawUniforms");
    if (idx != GL_INVALID_INDEX) glUniformBlockBinding(prog, idx, kBindDrawUniforms);
    idx = glGetUniformBlockIndex(prog, "StateUniforms");
    if (idx != GL_INVALID_INDEX) glUniformBlockBinding(prog, idx, kBindStateUniforms);
    idx = glGetUniformBlockIndex(prog, "BoneUniforms");
    if (idx != GL_INVALID_INDEX) glUniformBlockBinding(prog, idx, kBindBoneUniforms);
    idx = glGetUniformBlockIndex(prog, "FSUniforms");
    if (idx != GL_INVALID_INDEX) glUniformBlockBinding(prog, idx, kBindFSUniforms);
    idx = glGetUniformBlockIndex(prog, "FSPaletteUniforms");
    if (idx != GL_INVALID_INDEX) glUniformBlockBinding(prog, idx, kBindFSPaletteUniforms);
}

static GLuint linkProgram(GLuint vs, GLuint fs) {
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        rainfall::logging::error("gl", "program link error:\n%s", log);
        glDeleteProgram(prog);
        return 0;
    }
    bindProgramUniformBlocks(prog);
    return prog;
}
} // namespace rainfall::gl


namespace rainfall::gl {
static void initializeSamplerUniforms(Pipeline* pipeline) {
    if (!pipeline || !pipeline->program) return;

    glUseProgram(pipeline->program);
    for (int t = 0; t < 8; t++) {
        char uname[16];
        snprintf(uname, sizeof(uname), "tex%d", t);
        pipeline->samplerUniformLoc[t] = glGetUniformLocation(pipeline->program, uname);
        if (pipeline->samplerUniformLoc[t] >= 0) {
            glUniform1i(pipeline->samplerUniformLoc[t], t);
        }
    }
    GLint sceneDepthLoc = glGetUniformLocation(pipeline->program, "rfSceneDepth");
    if (sceneDepthLoc >= 0) glUniform1i(sceneDepthLoc, (GLint)kBindSceneDepthTexture);
    GLint bgCopyLoc = glGetUniformLocation(pipeline->program, "rfBgCopy");
    if (bgCopyLoc >= 0) glUniform1i(bgCopyLoc, (GLint)kBindBgCopyTexture);
    glUseProgram(0);
}

GLuint compileProgramFromSources(const char* vsSrc, const char* fsSrc) {
    GLuint vs = compileShader(GL_VERTEX_SHADER, vsSrc);
    if (!vs) return 0;
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsSrc);
    if (!fs) { glDeleteShader(vs); return 0; }
    GLuint prog = linkProgram(vs, fs);
    glDeleteShader(vs);
    glDeleteShader(fs);
    return prog;
}

GLuint compileShaderStage(GLenum type, const char* src) {
    return compileShader(type, src);
}
} // namespace rainfall::gl


namespace rainfall::gl {
static GLenum gxToGLBlendFactor(u8 gxFactor, bool isSrcFactor) {
    switch (rainfall::gx::resolveBlendFactor(gxFactor, isSrcFactor ? 1 : 0)) {
        case rainfall::gpu::BlendFactor::Zero: return GL_ZERO;
        case rainfall::gpu::BlendFactor::One: return GL_ONE;
        case rainfall::gpu::BlendFactor::SrcColor: return GL_SRC_COLOR;
        case rainfall::gpu::BlendFactor::InvSrcColor: return GL_ONE_MINUS_SRC_COLOR;
        case rainfall::gpu::BlendFactor::DstColor: return GL_DST_COLOR;
        case rainfall::gpu::BlendFactor::InvDstColor: return GL_ONE_MINUS_DST_COLOR;
        case rainfall::gpu::BlendFactor::SrcAlpha: return GL_SRC_ALPHA;
        case rainfall::gpu::BlendFactor::InvSrcAlpha: return GL_ONE_MINUS_SRC_ALPHA;
        case rainfall::gpu::BlendFactor::DstAlpha: return GL_DST_ALPHA;
        case rainfall::gpu::BlendFactor::InvDstAlpha: return GL_ONE_MINUS_DST_ALPHA;
        default: return GL_ONE;
    }
}

static GLenum gxToGLCompareOp(u8 gxFunc) {
    if (rainfall::gl::reversedDepthActive()) {
        switch (rainfall::gx::resolveCompareOp(gxFunc)) {
            case rainfall::gpu::CompareOp::Never: return GL_NEVER;
            case rainfall::gpu::CompareOp::Less: return GL_GREATER;
            case rainfall::gpu::CompareOp::Equal: return GL_EQUAL;
            case rainfall::gpu::CompareOp::Lequal: return GL_GEQUAL;
            case rainfall::gpu::CompareOp::Greater: return GL_LESS;
            case rainfall::gpu::CompareOp::Nequal: return GL_NOTEQUAL;
            case rainfall::gpu::CompareOp::Gequal: return GL_LEQUAL;
            case rainfall::gpu::CompareOp::Always: return GL_ALWAYS;
            default: return GL_GEQUAL;
        }
    }
    switch (rainfall::gx::resolveCompareOp(gxFunc)) {
        case rainfall::gpu::CompareOp::Never: return GL_NEVER;
        case rainfall::gpu::CompareOp::Less: return GL_LESS;
        case rainfall::gpu::CompareOp::Equal: return GL_EQUAL;
        case rainfall::gpu::CompareOp::Lequal: return GL_LEQUAL;
        case rainfall::gpu::CompareOp::Greater: return GL_GREATER;
        case rainfall::gpu::CompareOp::Nequal: return GL_NOTEQUAL;
        case rainfall::gpu::CompareOp::Gequal: return GL_GEQUAL;
        case rainfall::gpu::CompareOp::Always: return GL_ALWAYS;
        default: return GL_LEQUAL;
    }
}

static GLenum gxToGLCullFace(u8 gxCull, bool& outEnabled) {
    rainfall::gx::CullState c = rainfall::gx::resolveCull(gxCull);
    outEnabled = c.enabled != 0;
    return c.cullFront ? GL_CCW : GL_CW;
}

static GLenum gxToGLWrap(u8 gxWrap) {
    switch (rainfall::gx::resolveWrap(gxWrap)) {
        case rainfall::gpu::WrapMode::Clamp: return GL_CLAMP_TO_EDGE;
        case rainfall::gpu::WrapMode::Repeat: return GL_REPEAT;
        case rainfall::gpu::WrapMode::Mirror: return GL_MIRRORED_REPEAT;
        default: return GL_REPEAT;
    }
}

static GLenum gxToGLFilter(u8 gxFilter) {
    return rainfall::gx::filterIsNearest(gxFilter) ? GL_NEAREST : GL_LINEAR;
}

static GLenum gxPrimToGL(u8 primType) {
    switch (rainfall::gx::resolvePrim(primType)) {
        case rainfall::gpu::PrimType::Triangles: return GL_TRIANGLES;
        case rainfall::gpu::PrimType::Tristrip: return GL_TRIANGLE_STRIP;
        case rainfall::gpu::PrimType::Lines: return GL_LINES;
        case rainfall::gpu::PrimType::Linestrip: return GL_LINE_STRIP;
        case rainfall::gpu::PrimType::Points: return GL_POINTS;
        default: return GL_TRIANGLES;
    }
}

static rainfall::gl::Pipeline* createPipelineWithState(GLuint program, GLenum primType,
                                              const rainfall::gpu::RenderState* state) {
    rainfall::gl::Pipeline* p = new rainfall::gl::Pipeline();
    memset(p, 0, sizeof(*p));
    p->program       = program;
    p->primitiveType = primType;
    for (int i = 0; i < 8; i++) p->samplerUniformLoc[i] = -2;

    if (state) {
        p->cullFace = gxToGLCullFace(state->cullMode, p->cullEnabled);
    } else {
        p->cullEnabled = false;
        p->cullFace    = GL_CW;
    }
    if (primType != GL_TRIANGLES && primType != GL_TRIANGLE_STRIP) {
        p->cullEnabled = false;
        p->cullFace = GL_CW;
    }

    if (state && state->depthTest) {
        p->depthTestEnabled  = true;
        p->depthWriteEnabled = (state->depthWrite != 0);
        p->depthFunc         = gxToGLCompareOp(state->depthFunc);
    } else {
        p->depthTestEnabled  = false;
        p->depthWriteEnabled = false;
        p->depthFunc         = GL_ALWAYS;
    }

    p->blendOpColor = GL_FUNC_ADD;
    p->blendOpAlpha = GL_FUNC_ADD;

    if (state) {
        switch (state->blendMode) {
            case 1:
                p->blendEnabled  = true;
                p->blendSrcColor = gxToGLBlendFactor(state->srcFactor, true);
                p->blendDstColor = gxToGLBlendFactor(state->dstFactor, false);
                p->blendSrcAlpha = p->blendSrcColor;
                p->blendDstAlpha = p->blendDstColor;
                break;
            case 2: {
                p->blendEnabled = true;
                switch (state->logicOp) {
                    case 0:  p->blendSrcColor = GL_ZERO;                 p->blendDstColor = GL_ZERO; break;
                    case 1:  p->blendSrcColor = GL_DST_COLOR;            p->blendDstColor = GL_ZERO; break;
                    case 3:  p->blendSrcColor = GL_ONE;                  p->blendDstColor = GL_ZERO; break;
                    case 4:  p->blendSrcColor = GL_ZERO;                 p->blendDstColor = GL_ONE;  break;
                    case 5:  p->blendSrcColor = GL_ONE_MINUS_DST_COLOR;  p->blendDstColor = GL_ZERO; break;
                    case 7:  p->blendSrcColor = GL_ONE;                  p->blendDstColor = GL_ONE;  break;
                    case 15:
                    default: p->blendSrcColor = GL_ONE;                  p->blendDstColor = GL_ZERO; break;
                }
                p->blendSrcAlpha = p->blendSrcColor;
                p->blendDstAlpha = p->blendDstColor;
                break;
            }
            case 3:
                p->blendEnabled  = true;
                p->blendSrcColor = GL_ONE;  p->blendDstColor = GL_ONE;
                p->blendOpColor  = GL_FUNC_REVERSE_SUBTRACT;
                p->blendSrcAlpha = GL_ONE;  p->blendDstAlpha = GL_ONE;
                p->blendOpAlpha  = GL_FUNC_REVERSE_SUBTRACT;
                break;
            default:
                p->blendEnabled  = false;
                p->blendSrcColor = GL_ONE;  p->blendDstColor = GL_ZERO;
                p->blendSrcAlpha = GL_ONE;  p->blendDstAlpha = GL_ZERO;
                break;
        }
        if (state->dstAlphaEnabled && p->blendEnabled) {
            p->blendSrcAlpha = GL_ONE;
            p->blendDstAlpha = GL_ZERO;
            p->blendOpAlpha  = GL_FUNC_ADD;
        }
        p->writeR = p->writeG = p->writeB = (state->colorWrite != 0);
        p->writeA = (state->alphaWrite != 0);
    } else {
        p->blendEnabled  = true;
        p->blendSrcColor = GL_SRC_ALPHA;
        p->blendDstColor = GL_ONE_MINUS_SRC_ALPHA;
        p->blendSrcAlpha = GL_ONE;
        p->blendDstAlpha = GL_ONE_MINUS_SRC_ALPHA;
        p->writeR = p->writeG = p->writeB = p->writeA = true;
    }

    return p;
}

static void applyRenderState(const rainfall::gl::Pipeline* p) {
    if (!s_stateCache.initialized) {
        glCullFace(GL_BACK);
        glFrontFace(GL_CW);
        s_stateCache.initialized = true;
        s_stateCache.program = 0;
        s_stateCache.cullEnabled = !p->cullEnabled;
        s_stateCache.depthTestEnabled = !p->depthTestEnabled;
        s_stateCache.depthWriteEnabled = !p->depthWriteEnabled;
        s_stateCache.blendEnabled = !p->blendEnabled;
        s_stateCache.writeR = !p->writeR;
        s_stateCache.writeG = !p->writeG;
        s_stateCache.writeB = !p->writeB;
        s_stateCache.writeA = !p->writeA;
        s_stateCache.cullFace = 0;
        s_stateCache.depthFunc = 0;
        s_stateCache.blendSrcColor = 0;
        s_stateCache.blendDstColor = 0;
        s_stateCache.blendSrcAlpha = 0;
        s_stateCache.blendDstAlpha = 0;
        s_stateCache.blendOpColor = 0;
        s_stateCache.blendOpAlpha = 0;
        s_stateCache.polygonMode = 0;
    }

    if (s_stateCache.program != p->program) {
        glUseProgram(p->program);
        s_stateCache.program = p->program;
    }

    if (s_stateCache.cullEnabled != p->cullEnabled) {
        (p->cullEnabled ? glEnable : glDisable)(GL_CULL_FACE);
        s_stateCache.cullEnabled = p->cullEnabled;
    }
    if (p->cullEnabled && s_stateCache.cullFace != p->cullFace) {
        glFrontFace(p->cullFace);
        s_stateCache.cullFace = p->cullFace;
    }

    if (s_stateCache.depthTestEnabled != p->depthTestEnabled) {
        (p->depthTestEnabled ? glEnable : glDisable)(GL_DEPTH_TEST);
        s_stateCache.depthTestEnabled = p->depthTestEnabled;
    }
    if (p->depthTestEnabled && s_stateCache.depthFunc != p->depthFunc) {
        glDepthFunc(p->depthFunc);
        s_stateCache.depthFunc = p->depthFunc;
    }
    if (s_stateCache.depthWriteEnabled != p->depthWriteEnabled) {
        glDepthMask(p->depthWriteEnabled ? GL_TRUE : GL_FALSE);
        s_stateCache.depthWriteEnabled = p->depthWriteEnabled;
    }

    if (s_stateCache.blendEnabled != p->blendEnabled) {
        (p->blendEnabled ? glEnable : glDisable)(GL_BLEND);
        s_stateCache.blendEnabled = p->blendEnabled;
    }
    if (s_stateCache.blendSrcColor != p->blendSrcColor ||
        s_stateCache.blendDstColor != p->blendDstColor ||
        s_stateCache.blendSrcAlpha != p->blendSrcAlpha ||
        s_stateCache.blendDstAlpha != p->blendDstAlpha) {
        glBlendFuncSeparate(p->blendSrcColor, p->blendDstColor,
                            p->blendSrcAlpha, p->blendDstAlpha);
        s_stateCache.blendSrcColor = p->blendSrcColor;
        s_stateCache.blendDstColor = p->blendDstColor;
        s_stateCache.blendSrcAlpha = p->blendSrcAlpha;
        s_stateCache.blendDstAlpha = p->blendDstAlpha;
    }
    if (s_stateCache.blendOpColor != p->blendOpColor ||
        s_stateCache.blendOpAlpha != p->blendOpAlpha) {
        glBlendEquationSeparate(p->blendOpColor, p->blendOpAlpha);
        s_stateCache.blendOpColor = p->blendOpColor;
        s_stateCache.blendOpAlpha = p->blendOpAlpha;
    }

    if (s_stateCache.writeR != p->writeR || s_stateCache.writeG != p->writeG ||
        s_stateCache.writeB != p->writeB || s_stateCache.writeA != p->writeA) {
        glColorMask(p->writeR ? GL_TRUE : GL_FALSE,
                    p->writeG ? GL_TRUE : GL_FALSE,
                    p->writeB ? GL_TRUE : GL_FALSE,
                    p->writeA ? GL_TRUE : GL_FALSE);
        s_stateCache.writeR = p->writeR;
        s_stateCache.writeG = p->writeG;
        s_stateCache.writeB = p->writeB;
        s_stateCache.writeA = p->writeA;
    }

    GLenum polygonMode = GL_FILL;
#if RAINFALL_DEV_MODE
    {
        rainfall::dev::GXOverrides* ov = rainfall::dev::tweakerGetOverrides();
        if (ov && ov->forceWireframe)
            polygonMode = GL_LINE;
    }
#endif
    if (s_stateCache.polygonMode != polygonMode
    #if RAINFALL_USE_GLES3
    && GLAD_GL_NV_polygon_mode
    #endif
    ) {
        glPolygonMode(GL_FRONT_AND_BACK, polygonMode);
        s_stateCache.polygonMode = polygonMode;
    }
}
} // namespace rainfall::gl


namespace rainfall::gl {
inline constexpr u32 kPipelineCacheMagic = 0x52464350u;
} // namespace rainfall::gl

#pragma pack(push, 1)
namespace rainfall::gl {
struct PipelineCacheEntry {
    u64 pipelineKey;
    u64 shaderHash;
    u8  primType;
    u8  _pad[3];
    rainfall::gpu::RenderState renderState;
    rainfall::shader::Config   config;
};
} // namespace rainfall::gl
#pragma pack(pop)

namespace rainfall::gl {
static char s_shaderCacheDir[512] = {};
static std::unordered_set<u64, std::hash<u64>, std::equal_to<u64>, rainfall::HostAllocator<u64> >
    s_savedPipelineKeys;

static float s_gameBaseW = 640.0f;
static float s_gameBaseH = 480.0f;
} // namespace rainfall::gl


namespace rainfall::gl {
void pipelineSetGameBase(float w, float h) {
    s_gameBaseW = w > 0 ? w : 640.0f;
    s_gameBaseH = h > 0 ? h : 480.0f;
}

void pipelineSetShaderCacheDir(const char* dir) {
    if (!dir || !dir[0]) {
        s_shaderCacheDir[0] = '\0';
        return;
    }
    snprintf(s_shaderCacheDir, sizeof(s_shaderCacheDir), "%s", dir);
    RF_GL_MKDIR(s_shaderCacheDir);
}

static void buildPipelineCachePath(char* out, size_t outSize) {
    if (!s_shaderCacheDir[0]) {
        if (outSize) out[0] = '\0';
        return;
    }
    snprintf(out, outSize, "%s/pipeline_cache_v%u.bin",
             s_shaderCacheDir, (u32)gpu::kCacheVersion);
}

static void shaderCacheRecordPipeline(u64 pipelineKey, u64 shaderHash,
                                          const shader::Config* config,
                                          u8 primType,
                                          const gpu::RenderState* renderState) {
    if (!config || !renderState)
        return;
    if (s_savedPipelineKeys.count(pipelineKey))
        return;
    s_savedPipelineKeys.insert(pipelineKey);

    char path[600];
    rainfall::gl::buildPipelineCachePath(path, sizeof(path));
    if (!path[0])
        return;

    PipelineCacheEntry entry = {};
    entry.pipelineKey = pipelineKey;
    entry.shaderHash = shaderHash;
    entry.primType = primType;
    entry.renderState = *renderState;
    entry.config = *config;

    rainfall::cache::logAppend(path, kPipelineCacheMagic, (u32)sizeof(PipelineCacheEntry),
                     &entry);
}

static void pipelinePrecompileFromDisk();
} // namespace rainfall::gl


u64 rainfall::backend::GL::hashPipelineKey(u64 shaderHash, u8 primType,
                                    const rainfall::gpu::RenderState* state) {
    return rainfall::PipelineCache::hashKey(shaderHash, primType, state);
}

namespace rainfall::gl {
static void* pipelineCacheCreate(u64 shaderHash, u8 primType, const rainfall::gpu::RenderState* state,
                                 const rainfall::shader::Config* shaderConfig) {
    GLuint vsID = 0, fsID = 0;
    if (!rainfall::gl::shaderGetOrCreate(shaderHash, shaderConfig, &vsID, &fsID, nullptr))
        return nullptr;

    GLuint prog = linkProgram(vsID, fsID);
    if (!prog) return nullptr;

    GLenum glPrim = gxPrimToGL(primType);
    rainfall::gl::Pipeline* pipeline = createPipelineWithState(prog, glPrim, state);
    if (pipeline) {
        rainfall::gl::initializeSamplerUniforms(pipeline);
        if (shaderConfig && state) {
            u64 key = rainfall::PipelineCache::hashKey(shaderHash, primType, state);
            rainfall::gl::shaderCacheRecordPipeline(key, shaderHash, shaderConfig, primType, state);
        }
    }
    return pipeline;
}

static void pipelineCacheDestroy(void* pipeline) {
    rainfall::gl::Pipeline* p = (rainfall::gl::Pipeline*)pipeline;
    if (p) {
        if (p->program) glDeleteProgram(p->program);
        delete p;
    }
}

static rainfall::gl::Pipeline* getOrCreatePipeline(u64 shaderHash, u8 primType,
                                          const rainfall::gpu::RenderState* state,
                                          const rainfall::shader::Config* shaderConfig) {
    return (rainfall::gl::Pipeline*)g_rfPipelineCache.getOrCreate(shaderHash, primType, state, shaderConfig);
}
} // namespace rainfall::gl


namespace rainfall::gl {
struct PipelineCacheLoadCtx {
    std::unordered_set<u64> seen;
    u32 unique;
};
} // namespace rainfall::gl

namespace rainfall::gl {
static void pipelineCacheLoadRecord(const void* record, void* user) {
    PipelineCacheEntry entry;
    memcpy(&entry, record, sizeof(entry));

    if (entry.config.numTevStages == 0 || entry.config.numTevStages > shader::kMaxTevStages ||
        entry.config.numTexGens > shader::kMaxTexCoords ||
        entry.config.numIndStages > 4 || entry.config.numColorChans > 4 || entry.primType > 4)
        return;
    for (int i = 0; i < entry.config.numTevStages; i++) {
        if (entry.config.tevStages[i].rasSwapSel > 3 || entry.config.tevStages[i].texSwapSel > 3)
            return;
    }

    PipelineCacheLoadCtx* ctx = (PipelineCacheLoadCtx*)user;
    if (!ctx->seen.insert(entry.pipelineKey).second)
        return;
    s_savedPipelineKeys.insert(entry.pipelineKey);
    getOrCreatePipeline(entry.shaderHash, entry.primType, &entry.renderState, &entry.config);
    ctx->unique++;
}

static void pipelinePrecompileFromDisk() {
    char path[600];
    rainfall::gl::buildPipelineCachePath(path, sizeof(path));
    if (!path[0])
        return;

    PipelineCacheLoadCtx ctx;
    ctx.seen.reserve(256);
    ctx.unique = 0;

    rainfall::cache::logLoad(path, kPipelineCacheMagic, (u32)sizeof(PipelineCacheEntry),
                   rainfall::gl::pipelineCacheLoadRecord, &ctx);

    if (ctx.unique > 0) {
        rainfall::logging::info("gl", "precompiled %u pipeline%s from disk cache",
                 ctx.unique, ctx.unique == 1 ? "" : "s");
    }
}
} // namespace rainfall::gl


namespace rainfall::gl {
static rainfall::gl::Pipeline* getBootstrapPipeline(u8 primType) {
    switch (primType) {
        case 0: return s_bootstrapPipelineTriList;
        case 1: return s_bootstrapPipelineTriStrip;
        case 2: return s_bootstrapPipelineLineList;
        case 3: return s_bootstrapPipelineLineStrip;
        case 4: return s_bootstrapPipelinePoints;
        default: return s_bootstrapPipelineTriList;
    }
}
} // namespace rainfall::gl


namespace rainfall::gl {
static u64 samplerGetOrCreateInternal(u8 wrapS, u8 wrapT,
                                          u8 minFilter, u8 magFilter,
                                          f32 minLOD, f32 maxLOD,
                                          f32 lodBias, u8 maxAniso) {
    u64 key = rainfall::gpu::samplerCachePackKey(wrapS, wrapT, minFilter, magFilter, minLOD, maxLOD, &lodBias,
                                    maxAniso, gpu::SamplerBiasKeyMode::FloatBits);
    {
        std::lock_guard<std::mutex> cacheLock(s_samplerCacheMutex);
        auto it = s_samplerCache.find(key);
        if (it != s_samplerCache.end()) return it->second;
    }

    bool wantsMips = (minFilter >= 2);

    GLuint sampler = 0;
    glGenSamplers(1, &sampler);
    if (!sampler) return 0;

    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_S, gxToGLWrap(wrapS));
    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_T, gxToGLWrap(wrapT));
    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_R, GL_REPEAT);
    glSamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, gxToGLFilter(magFilter));

    if (wantsMips) {
        GLenum minF = GL_LINEAR_MIPMAP_LINEAR;
        switch (minFilter) {
            case 2: minF = GL_NEAREST_MIPMAP_NEAREST; break;
            case 3: minF = GL_LINEAR_MIPMAP_NEAREST;  break;
            case 4: minF = GL_NEAREST_MIPMAP_LINEAR;  break;
            case 5:
            default: minF = GL_LINEAR_MIPMAP_LINEAR;  break;
        }
        glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, minF);
        glSamplerParameterf(sampler, GL_TEXTURE_MIN_LOD, minLOD);
        glSamplerParameterf(sampler, GL_TEXTURE_MAX_LOD, (maxLOD > minLOD) ? maxLOD : minLOD);
        #if !RAINFALL_USE_GLES3
        glSamplerParameterf(sampler, GL_TEXTURE_LOD_BIAS, lodBias);
        #endif

        int anisoLevel = 1;
        if      (maxAniso == 1) anisoLevel = 2;
        else if (maxAniso >= 2) anisoLevel = 4;

        bool useAniso = (gxToGLFilter(minFilter & 1) == GL_LINEAR) &&
                        (gxToGLFilter(magFilter)      == GL_LINEAR);
        if (useAniso) {
            glSamplerParameterf(sampler, GL_TEXTURE_MAX_ANISOTROPY_EXT,
                                (float)anisoLevel);
        }
    } else {
        glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, gxToGLFilter(minFilter));
        glSamplerParameterf(sampler, GL_TEXTURE_MIN_LOD, minLOD);
        glSamplerParameterf(sampler, GL_TEXTURE_MAX_LOD, (maxLOD > 0.0f) ? maxLOD : 0.0f);
    }

    {
        std::lock_guard<std::mutex> cacheLock(s_samplerCacheMutex);
        auto [it, inserted] = s_samplerCache.emplace(key, sampler);
        if (!inserted) {
            glDeleteSamplers(1, &sampler);
            sampler = it->second;
        }
    }
    return (u64)sampler;
}
} // namespace rainfall::gl


rainfall::gpu::Handle rainfall::backend::GL::samplerGetOrCreate(
                                              u8 wrapS, u8 wrapT,
                                              u8 minFilter, u8 magFilter,
                                              f32 lodBias, u8 maxAniso,
                                              f32 minLOD, f32 maxLOD) {
    if (!rainfall::gl::acquireContext()) return 0;
    u64 sampler = rainfall::gl::samplerGetOrCreateInternal(wrapS, wrapT, minFilter, magFilter,
                                                 minLOD, maxLOD, lodBias, maxAniso);
    rainfall::gl::releaseContext();
    return (rainfall::gpu::Handle)sampler;
}

namespace rainfall::gl {
namespace {
 struct PendingTexUpload {
    GLuint texture;
    u8* transfer;
    u16 width;
    u16 height;
    bool generateMips;
    bool allocateStorage;
    int numLevels;
    u8 gpuFormat;
}; 

 struct PendingTexCreate {
    u16 width;
    u16 height;
    int numLevels;
    u8* rgbaData;
}; 

 struct PendingPackLevel {
    u8* data;
    u32 size;
    u16 width;
    u16 height;
}; 

 struct PendingPackUpload {
    GLuint texture;
    GLenum internalFormat;
    bool compressed;
    bool generateMips;
    u32 totalLevels;
    std::vector<PendingPackLevel> levels;
}; 

std::mutex s_pendingTexCreateMutex;
std::vector<PendingTexCreate> s_pendingTexCreates;
std::mutex s_pendingTexUploadsMutex;
std::vector<PendingPackUpload> s_pendingPackUploads;
}
static std::vector<PendingTexUpload, rainfall::HostAllocator<PendingTexUpload> > s_pendingTexUploads;
} // namespace rainfall::gl


namespace rainfall::gl {
static inline bool gpuFormatIsIntensity(u8 fmt) {
    return fmt == texturecache::kFmtR8 || fmt == texturecache::kFmtRg8;
}

static inline GLint gpuFormatInternal(u8 fmt) {
    switch (fmt) {
        case texturecache::kFmtR8:  return GL_R8;
        case texturecache::kFmtRg8: return GL_RG8;
        default:                    return GL_RGBA8;
    }
}

static inline GLenum gpuFormatBase(u8 fmt) {
    switch (fmt) {
        case texturecache::kFmtR8:  return GL_RED;
        case texturecache::kFmtRg8: return GL_RG;
        default:                    return GL_RGBA;
    }
}

static inline u32 gpuFormatBytesPerPixel(u8 fmt) {
    switch (fmt) {
        case texturecache::kFmtR8:  return 1u;
        case texturecache::kFmtRg8: return 2u;
        default:                    return 4u;
    }
}

static void applyGpuFormatSwizzle(u8 fmt) {
    if (!gpuFormatIsIntensity(fmt)) return;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_RED);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_RED);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_RED);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, fmt == texturecache::kFmtRg8 ? GL_GREEN : GL_RED);
}

static bool textureHasPendingUpload(GLuint texId) {
    if (!texId) return false;
    std::lock_guard<std::mutex> lock(s_pendingTexUploadsMutex);
    for (const auto& pending : s_pendingTexUploads) {
        if (pending.texture == texId)
            return true;
    }
    for (const auto& pending : s_pendingPackUploads) {
        if (pending.texture == texId)
            return true;
    }
    return false;
}

struct TextureBindingGuard {
    GLint previous = 0;
    TextureBindingGuard() { glGetIntegerv(GL_TEXTURE_BINDING_2D, &previous); }
    ~TextureBindingGuard() { glBindTexture(GL_TEXTURE_2D, (GLuint)previous); }
    TextureBindingGuard(const TextureBindingGuard&) = delete;
    TextureBindingGuard& operator=(const TextureBindingGuard&) = delete;
};

static void textureFlushUploadsInternal() {
    std::vector<PendingTexUpload, HostAllocator<PendingTexUpload> > pending;
    std::vector<PendingPackUpload> pendingPacks;
    {
        std::lock_guard<std::mutex> lock(s_pendingTexUploadsMutex);
        if (s_pendingTexUploads.empty() && s_pendingPackUploads.empty()) {
            return;
        }
        pending.swap(s_pendingTexUploads);
        pendingPacks.swap(s_pendingPackUploads);
    }
    TextureBindingGuard bindingGuard;
    for (auto& p : pendingPacks) {
        glBindTexture(GL_TEXTURE_2D, p.texture);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, (GLint)p.totalLevels - 1);
        for (size_t i = 0; i < p.levels.size(); i++) {
            const PendingPackLevel& level = p.levels[i];
            if (p.compressed) {
                glCompressedTexImage2D(GL_TEXTURE_2D, (GLint)i, p.internalFormat, level.width, level.height, 0,
                                       (GLsizei)level.size, level.data);
            } else {
                glTexImage2D(GL_TEXTURE_2D, (GLint)i, GL_RGBA8, level.width, level.height, 0,
                             GL_RGBA, GL_UNSIGNED_BYTE, level.data);
            }
            free(level.data);
        }
        if (p.generateMips) glGenerateMipmap(GL_TEXTURE_2D);
    }
    for (auto& p : pending) {
        glBindTexture(GL_TEXTURE_2D, p.texture);
        if (p.allocateStorage) {
            glTexImage2D(GL_TEXTURE_2D, 0, gpuFormatInternal(p.gpuFormat), p.width, p.height, 0,
                         gpuFormatBase(p.gpuFormat), GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, p.numLevels > 1 ? p.numLevels - 1 : 0);
            applyGpuFormatSwizzle(p.gpuFormat);
        }
        if (gpuFormatIsIntensity(p.gpuFormat)) glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, p.width, p.height,
                        gpuFormatBase(p.gpuFormat), GL_UNSIGNED_BYTE, p.transfer);
        if (gpuFormatIsIntensity(p.gpuFormat)) glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        if (p.generateMips) glGenerateMipmap(GL_TEXTURE_2D);
        free(p.transfer);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
}

static bool textureHasPendingUploads() {
    std::lock_guard<std::mutex> lock(s_pendingTexUploadsMutex);
    return !s_pendingTexUploads.empty() || !s_pendingPackUploads.empty();
}

static bool textureLevel0HasStorage(GLuint texId) {
    if (!texId || !glIsTexture(texId)) return false;
    GLint levelW = 0;
    TextureBindingGuard bindingGuard;
    glBindTexture(GL_TEXTURE_2D, texId);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &levelW);
    glBindTexture(GL_TEXTURE_2D, 0);
    return levelW > 0;
}

void textureFlushUploads() {
    if (rainfall::gl::isContextHeld()) {
        rainfall::gl::textureFlushUploadsInternal();
        return;
    }
    if (!rainfall::gl::acquireContext()) return;
    rainfall::gl::textureFlushUploadsInternal();
    rainfall::gl::releaseContext();
}

static GLuint textureCreateInternal(u16 width, u16 height,
                                        const u8* rgbaData, int numLevels, u8 gpuFormat) {
    if (!rgbaData || width == 0 || height == 0) return 0;
    if (numLevels < 1) numLevels = 1;

    GLuint tex = 0;
    glGenTextures(1, &tex);
    if (!tex) {
        return 0;
    }

    TextureBindingGuard bindingGuard;
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, gpuFormatInternal(gpuFormat), width, height, 0,
                 gpuFormatBase(gpuFormat), GL_UNSIGNED_BYTE, nullptr);
    if (numLevels > 1) {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, numLevels - 1);
    } else {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    }
    applyGpuFormatSwizzle(gpuFormat);

    u32 dataSize = (u32)width * (u32)height * gpuFormatBytesPerPixel(gpuFormat);
    u8* copy = (u8*)malloc(dataSize);
    if (!copy) {
        glDeleteTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, 0);
        return 0;
    }
    memcpy(copy, rgbaData, dataSize);

    PendingTexUpload pending = {};
    pending.texture      = tex;
    pending.width        = width;
    pending.height       = height;
    pending.generateMips = (numLevels > 1);
    pending.transfer     = copy;
    pending.gpuFormat    = gpuFormat;
    {
        std::lock_guard<std::mutex> lock(s_pendingTexUploadsMutex);
        s_pendingTexUploads.push_back(pending);
    }

    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}
} // namespace rainfall::gl


void rainfall::backend::GL::textureFlushUploads() { rainfall::gl::textureFlushUploads(); }

namespace rainfall::gl {
namespace {
constexpr size_t kTexNamePoolTarget = 512;
std::mutex s_texNamePoolMutex;
std::vector<GLuint> s_texNamePool;
}
} // namespace rainfall::gl


namespace rainfall::gl {
static void refillTextureNamePool() {
    std::lock_guard<std::mutex> lock(s_texNamePoolMutex);
    if (s_texNamePool.size() >= kTexNamePoolTarget) return;
    const size_t needed = kTexNamePoolTarget - s_texNamePool.size();
    const size_t old = s_texNamePool.size();
    s_texNamePool.resize(kTexNamePoolTarget);
    glGenTextures((GLsizei)needed, s_texNamePool.data() + old);
}

static GLuint textureCreatePooled(u16 width, u16 height, const u8* rgbaData, int numLevels, u8 gpuFormat = 0) {
    if (!rgbaData || width == 0 || height == 0) return 0;
    if (numLevels < 1) numLevels = 1;

    GLuint tex = 0;
    {
        std::lock_guard<std::mutex> lock(s_texNamePoolMutex);
        if (s_texNamePool.empty()) return 0;
        tex = s_texNamePool.back();
        s_texNamePool.pop_back();
    }

    const u32 dataSize = (u32)width * (u32)height * gpuFormatBytesPerPixel(gpuFormat);
    u8* copy = (u8*)malloc(dataSize);
    if (!copy) {
        std::lock_guard<std::mutex> lock(s_texNamePoolMutex);
        s_texNamePool.push_back(tex);
        return 0;
    }
    memcpy(copy, rgbaData, dataSize);

    PendingTexUpload pending = {};
    pending.texture         = tex;
    pending.width           = width;
    pending.height          = height;
    pending.generateMips    = (numLevels > 1);
    pending.allocateStorage = true;
    pending.numLevels       = numLevels;
    pending.transfer        = copy;
    pending.gpuFormat       = gpuFormat;
    {
        std::lock_guard<std::mutex> lock(s_pendingTexUploadsMutex);
        s_pendingTexUploads.push_back(pending);
    }
    return tex;
}

unsigned int packTextureCreatePooled(unsigned int internalFormat, const PackTexUpload& upload) {
    if (upload.levelCount == 0) return 0;

    PendingPackUpload pending = {};
    pending.internalFormat = internalFormat;
    pending.compressed     = upload.format != rainfall::texpack::TexFormat::Rgba8;
    pending.generateMips   = upload.generateMips;
    pending.totalLevels    = upload.totalLevels;
    pending.levels.reserve(upload.levelCount);
    for (u32 i = 0; i < upload.levelCount; i++) {
        const u32 size = upload.levelSize[i];
        u8* copy = (u8*)malloc(size);
        if (!copy) {
            for (const PendingPackLevel& level : pending.levels) free(level.data);
            return 0;
        }
        memcpy(copy, upload.levelData[i], size);
        PendingPackLevel level = {};
        level.data   = copy;
        level.size   = size;
        level.width  = upload.levelWidth[i] > 0 ? upload.levelWidth[i] : 1;
        level.height = upload.levelHeight[i] > 0 ? upload.levelHeight[i] : 1;
        pending.levels.push_back(level);
    }

    GLuint tex = 0;
    {
        std::lock_guard<std::mutex> lock(s_texNamePoolMutex);
        if (s_texNamePool.empty()) {
            for (const PendingPackLevel& level : pending.levels) free(level.data);
            return 0;
        }
        tex = s_texNamePool.back();
        s_texNamePool.pop_back();
    }
    pending.texture = tex;
    {
        std::lock_guard<std::mutex> lock(s_pendingTexUploadsMutex);
        s_pendingPackUploads.push_back(std::move(pending));
    }
    return tex;
}

void flushDeferredTextureCreates() {
    rainfall::gl::refillTextureNamePool();
    std::vector<PendingTexCreate> pending;
    {
        std::lock_guard<std::mutex> lock(s_pendingTexCreateMutex);
        pending.swap(s_pendingTexCreates);
    }
    for (PendingTexCreate& req : pending) {
        if (req.rgbaData) {
            rainfall::gl::textureCreateInternal(req.width, req.height, req.rgbaData, req.numLevels);
            free(req.rgbaData);
        }
    }
}
} // namespace rainfall::gl


rainfall::gpu::Handle rainfall::backend::GL::textureCreate(u16 width, u16 height,
                                          const u8* rgbaData, int numLevels) {
    if (!rgbaData || width == 0 || height == 0) return 0;
    if (numLevels < 1) numLevels = 1;

    if (!rainfall::gl::acquireContext()) return 0;
    GLuint tex = rainfall::gl::textureCreateInternal(width, height, rgbaData, numLevels);
    rainfall::gl::releaseContext();
    return (rainfall::gpu::Handle)tex;
}

void rainfall::backend::GL::textureDestroy(rainfall::gpu::Handle tex) {
    if (!rainfall::gl::acquireContext()) return;
    GLuint id = (GLuint)tex;
    if (id) glDeleteTextures(1, &id);
    rainfall::gl::releaseContext();
}
namespace rainfall::gl {
static void createWhiteTexture() {
    u8 white[4] = {255, 255, 255, 255};
    s_whiteTexture = rainfall::gl::textureCreateInternal(1, 1, white, 1);
    rainfall::gl::textureFlushUploadsInternal();

    glGenSamplers(1, &s_defaultSampler);
    glSamplerParameteri(s_defaultSampler, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(s_defaultSampler, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glSamplerParameteri(s_defaultSampler, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glSamplerParameteri(s_defaultSampler, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glSamplerParameteri(s_defaultSampler, GL_TEXTURE_WRAP_R, GL_REPEAT);

    u8 black[4] = {0, 0, 0, 0};
    s_blackTexture = rainfall::gl::textureCreateInternal(1, 1, black, 1);
    rainfall::gl::textureFlushUploadsInternal();

    glGenSamplers(1, &s_bgCopySampler);
    glSamplerParameteri(s_bgCopySampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glSamplerParameteri(s_bgCopySampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glSamplerParameteri(s_bgCopySampler, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glSamplerParameteri(s_bgCopySampler, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glSamplerParameteri(s_bgCopySampler, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
}

namespace {
static rainfall::efb::DestTable s_efbTable;
static std::recursive_mutex s_efbTableMutex;
static GLuint s_efbDeferredDestroy[rainfall::gpu::kMaxEfbCopies];
static int s_efbDeferredDestroyCount = 0;

static void efbDeferDestroy(GLuint tex) {
    if (!tex) return;
    for (int i = 0; i < s_efbDeferredDestroyCount; i++) {
        if (s_efbDeferredDestroy[i] == tex) return;
    }
    if (s_efbDeferredDestroyCount < rainfall::gpu::kMaxEfbCopies) {
        s_efbDeferredDestroy[s_efbDeferredDestroyCount++] = tex;
    } else {
        glDeleteTextures(1, &tex);
    }
}

static rainfall::efb::TexHandle efbTableCreate(u16 w, u16 h, u8 isDepth, void* ctx) {
    (void)ctx;
    (void)isDepth;
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    return (rainfall::efb::TexHandle)tex;
}

static void efbTableDestroy(rainfall::efb::TexHandle handle, rainfall::efb::DestroyMode mode, void* ctx) {
    (void)ctx;
    GLuint tex = (GLuint)handle;
    if (!tex) return;
    if (mode == rainfall::efb::DestroyMode::Now)
        glDeleteTextures(1, &tex);
    else
        efbDeferDestroy(tex);
}

static void efbTableEnsureInit() {
    static bool s_inited = false;
    if (s_inited) return;
    rainfall::efb::DestTableOps ops = {};
    ops.create = efbTableCreate;
    ops.destroy = efbTableDestroy;
    rainfall::efb::destTableInit(&s_efbTable, &ops, 0, 0);
    s_inited = true;
}
}
} // namespace rainfall::gl


void rainfall::backend::GL::efbFlushDeferredDestroy() {
    std::lock_guard<std::recursive_mutex> deferLock(rainfall::gl::s_efbTableMutex);
    for (int i = 0; i < rainfall::gl::s_efbDeferredDestroyCount; i++) {
        if (rainfall::gl::s_efbDeferredDestroy[i])
            glDeleteTextures(1, &rainfall::gl::s_efbDeferredDestroy[i]);
    }
    rainfall::gl::s_efbDeferredDestroyCount = 0;
    std::lock_guard<std::recursive_mutex> tableLock(rainfall::gl::s_efbTableMutex);
    rainfall::gl::efbTableEnsureInit();
    rainfall::efb::destTableAdvanceFrame(&rainfall::gl::s_efbTable);
}


namespace rainfall::gl {
void efbComputeCap(u8 isDepth, u16 w, u16 h, u16* uw, u16* uh) {
    int gw = rainfall::renderer::getGameWidth();
    int gh = rainfall::renderer::getGameHeight();
    rainfall::efb::copyComputeExtent(isDepth, w, h, g_rfRenderState.renderWidth, g_rfRenderState.renderHeight,
                           gw, gh, 0, uw, uh);
}

gpu::Handle efbGetOrCreate(const void* destPtr, u16 w, u16 h, u8 isDepth) {
    const bool haveContext = rainfall::gl::acquireContext();
    std::lock_guard<std::recursive_mutex> tableLock(s_efbTableMutex);
    efbTableEnsureInit();
    u16 uw, uh;
    rainfall::gl::efbComputeCap(isDepth, w, h, &uw, &uh);
    gpu::Handle handle = (gpu::Handle)rainfall::efb::destTableGetOrCreate(&s_efbTable, destPtr, w, h, uw, uh, isDepth);
    if (haveContext) rainfall::gl::releaseContext();
    return handle;
}
} // namespace rainfall::gl


rainfall::gpu::Handle rainfall::backend::GL::efbGetOrCreate(const void* destPtr, u16 w, u16 h, u8 isDepth) {
    return rainfall::gl::efbGetOrCreate(destPtr, w, h, isDepth);
}

namespace rainfall::gl {
void efbNoteIsCtf(const void* destPtr, u8 isCtf) {
    std::lock_guard<std::recursive_mutex> tableLock(s_efbTableMutex);
    efbTableEnsureInit();
    rainfall::efb::destTableNoteIsCtf(&s_efbTable, destPtr, isCtf);
}

int efbIsCtfDest(const void* destPtr) {
    std::lock_guard<std::recursive_mutex> tableLock(s_efbTableMutex);
    efbTableEnsureInit();
    return rainfall::efb::destTableIsCtfDest(&s_efbTable, destPtr);
}

static int efbIsKnownDest(const void* destPtr) {
    std::lock_guard<std::recursive_mutex> tableLock(s_efbTableMutex);
    efbTableEnsureInit();
    return rainfall::efb::destTableIsKnownDest(&s_efbTable, destPtr);
}
} // namespace rainfall::gl


int rainfall::backend::GL::efbIsKnownDest(const void* destPtr) {
    return rainfall::gl::efbIsKnownDest(destPtr);
}

namespace rainfall::gl {
static gpu::Handle efbLookupEx(const void* destPtr, u16 w, u16 h, int* outIsColorCopy) {
    std::lock_guard<std::recursive_mutex> tableLock(s_efbTableMutex);
    efbTableEnsureInit();
    return (gpu::Handle)rainfall::efb::destTableLookupEx(&s_efbTable, destPtr, w, h, outIsColorCopy);
}

static gpu::Handle efbLookup(const void* destPtr, u16 w, u16 h) {
    return rainfall::gl::efbLookupEx(destPtr, w, h, nullptr);
}

unsigned int efbTextureForReadback(const void* destPtr, u16 w, u16 h, u16* texW, u16* texH) {
    std::lock_guard<std::recursive_mutex> tableLock(s_efbTableMutex);
    efbTableEnsureInit();
    *texW = 0;
    *texH = 0;
    rainfall::efb::destTableGetTextureSize(&s_efbTable, destPtr, texW, texH);
    return (unsigned int)rainfall::efb::destTableLookupEx(&s_efbTable, destPtr, w, h, nullptr);
}
} // namespace rainfall::gl


rainfall::gpu::Handle rainfall::backend::GL::efbLookup(const void* destPtr, u16 w, u16 h) {
    return rainfall::gl::efbLookup(destPtr, w, h);
}

rainfall::gpu::Handle rainfall::backend::GL::efbLookupEx(const void* destPtr, u16 w, u16 h, int* outIsColorCopy) {
    return rainfall::gl::efbLookupEx(destPtr, w, h, outIsColorCopy);
}

int rainfall::backend::GL::efbIsColorCopy(const void* destPtr) {
    std::lock_guard<std::recursive_mutex> tableLock(rainfall::gl::s_efbTableMutex);
    rainfall::gl::efbTableEnsureInit();
    return rainfall::efb::destTableIsColorCopy(&rainfall::gl::s_efbTable, destPtr);
}

void rainfall::backend::GL::efbCopyCleanup() {
    std::lock_guard<std::recursive_mutex> tableLock(rainfall::gl::s_efbTableMutex);
    rainfall::gl::efbTableEnsureInit();
    rainfall::efb::destTableCleanup(&rainfall::gl::s_efbTable);
}

namespace rainfall::gl {
static void efbInvalidateRange(uintptr_t start, uintptr_t end) {
    std::lock_guard<std::recursive_mutex> tableLock(s_efbTableMutex);
    efbTableEnsureInit();
    rainfall::efb::destTableInvalidateRange(&s_efbTable, start, end);
}
} // namespace rainfall::gl


namespace rainfall::gl {
static int glTexCacheCreateDeferralExpected() {
    return !rainfall::gl::isContextHeld();
}

static SDL_GPUTexture* glTexCacheCreate(u16 w, u16 h, const u8* d, int lvl) {
    if (!rainfall::gl::isContextHeld()) {
        return (SDL_GPUTexture*)(uintptr_t)rainfall::gl::textureCreatePooled(w, h, d, lvl);
    }
    GLuint id = rainfall::gl::textureCreateInternal(w, h, d, lvl);
    return (SDL_GPUTexture*)(uintptr_t)id;
}
static SDL_GPUTexture* glTexCacheCreateFmt(u16 w, u16 h, u8 fmt, const u8* d, int lvl) {
    if (!rainfall::gl::isContextHeld()) {
        return (SDL_GPUTexture*)(uintptr_t)rainfall::gl::textureCreatePooled(w, h, d, lvl, fmt);
    }
    GLuint id = rainfall::gl::textureCreateInternal(w, h, d, lvl, fmt);
    return (SDL_GPUTexture*)(uintptr_t)id;
}
static SDL_GPUTexture* glTexCacheCreateExplicitFmt(u16 width, u16 height, u8 fmt, int numLevels,
                                                   const u8* const* mipData) {
    if (!mipData || width == 0 || height == 0 || numLevels < 1) return nullptr;
    if (!rainfall::gl::acquireContext()) return nullptr;

    GLuint tex = 0;
    glGenTextures(1, &tex);
    if (!tex) {
        rainfall::gl::releaseContext();
        return nullptr;
    }

    TextureBindingGuard bindingGuard;
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, numLevels > 1 ? numLevels - 1 : 0);
    applyGpuFormatSwizzle(fmt);

    if (gpuFormatIsIntensity(fmt)) glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    for (int m = 0; m < numLevels; m++) {
        if (!mipData[m]) continue;
        u16 mw = (u16)((width >> m) > 0 ? (width >> m) : 1);
        u16 mh = (u16)((height >> m) > 0 ? (height >> m) : 1);
        glTexImage2D(GL_TEXTURE_2D, m, gpuFormatInternal(fmt), mw, mh, 0,
                     gpuFormatBase(fmt), GL_UNSIGNED_BYTE, mipData[m]);
    }
    if (gpuFormatIsIntensity(fmt)) glPixelStorei(GL_UNPACK_ALIGNMENT, 4);

    glBindTexture(GL_TEXTURE_2D, 0);
    rainfall::gl::releaseContext();
    return (SDL_GPUTexture*)(uintptr_t)tex;
}
static SDL_GPUTexture* glTexCacheCreateExplicit(u16 width, u16 height, int numLevels,
                                                const u8* const* mipData) {
    if (!mipData || width == 0 || height == 0 || numLevels < 1) return nullptr;
    if (!rainfall::gl::acquireContext()) return nullptr;

    GLuint tex = 0;
    glGenTextures(1, &tex);
    if (!tex) {
        rainfall::gl::releaseContext();
        return nullptr;
    }

    TextureBindingGuard bindingGuard;
    glBindTexture(GL_TEXTURE_2D, tex);
    if (numLevels > 1) {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, numLevels - 1);
    } else {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    }

    for (int m = 0; m < numLevels; m++) {
        if (!mipData[m]) continue;
        u16 mw = (u16)((width >> m) > 0 ? (width >> m) : 1);
        u16 mh = (u16)((height >> m) > 0 ? (height >> m) : 1);
        glTexImage2D(GL_TEXTURE_2D, m, GL_RGBA8, mw, mh, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, mipData[m]);
    }

    glBindTexture(GL_TEXTURE_2D, 0);
    rainfall::gl::releaseContext();
    return (SDL_GPUTexture*)(uintptr_t)tex;
}
static void glTexCacheDestroy(SDL_GPUTexture* tex) {
    if (!rainfall::gl::acquireContext()) return;
    GLuint id = (GLuint)(uintptr_t)tex;
    if (id) glDeleteTextures(1, &id);
    rainfall::gl::releaseContext();
}
static SDL_GPUTexture* glTexCacheEFBLookup(const void* destPtr, u16 w, u16 h) {
    return (SDL_GPUTexture*)(uintptr_t)rainfall::gl::efbLookup(destPtr, w, h);
}
} // namespace rainfall::gl


namespace rainfall::gl {
void shaderInit();
void shaderPrecompile();

void backendBootstrapInit() {
    rainfall::gl::shaderInit();

    PipelineCacheCallbacks pipelineCb = {};
    pipelineCb.createPipelineWithState = pipelineCacheCreate;
    pipelineCb.destroyPipeline = pipelineCacheDestroy;
    g_rfPipelineCache.init(pipelineCb);
    g_rfPipelineCache.clear();

    GLint uboAlign = 256;
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &uboAlign);
    if (uboAlign > 0)
        s_uniformBufferOffsetAlign = (u32)uboAlign;

    rainfall::shader::BootstrapTarget target;
    target.language = shader::Lang::Glsl;
    target.maxDrawInstances = kMaxDrawInstances;
    target.explicitBindings = false;
    target.boneWithPrev = true;
    target.drawArray = true;
    std::string bootstrapVSSource = std::string(kGlslVersion) +
                                    rainfall::shader::bootstrapVertex(target);
    std::string bootstrapFSSource = std::string(kGlslVersion) +
                                    rainfall::shader::bootstrapFragment(target);
    s_bootstrapProgram = rainfall::gl::compileProgramFromSources(bootstrapVSSource.c_str(), bootstrapFSSource.c_str());

    if (!s_bootstrapProgram) {
        rainfall::logging::error("gl", "failed to compile bootstrap shaders");
        return;
    }

    rainfall::gl::initUniformStream(&s_drawUniformStream, kDrawUniformStreamSize);
    rainfall::gl::initUniformStream(&s_stateUniformStream, kFrameUniformStreamSize);
    rainfall::gl::initUniformStream(&s_boneUniformStream, kFrameUniformStreamSize);
    rainfall::gl::initUniformStream(&s_fragUniformStream, kFrameUniformStreamSize);
    rainfall::gl::initUniformStream(&s_fragPaletteUniformStream, kFrameUniformStreamSize);
    if (!s_drawUniformStream.persistent)
        rainfall::gl::initUniformStream(&s_drawInstStream, kInstUniformStreamSize, false);
    rainfall::gl::invalidateCachedDrawStateInternal();

    s_bootstrapPipelineTriList   = createPipelineWithState(s_bootstrapProgram,
                                                            GL_TRIANGLES, nullptr);
    s_bootstrapPipelineTriStrip  = createPipelineWithState(s_bootstrapProgram,
                                                            GL_TRIANGLE_STRIP, nullptr);
    s_bootstrapPipelineLineList  = createPipelineWithState(s_bootstrapProgram,
                                                            GL_LINES, nullptr);
    s_bootstrapPipelineLineStrip = createPipelineWithState(s_bootstrapProgram,
                                                            GL_LINE_STRIP, nullptr);
    s_bootstrapPipelinePoints    = createPipelineWithState(s_bootstrapProgram,
                                                            GL_POINTS, nullptr);

    createWhiteTexture();

    {
        texturecache::Callbacks texCb = {};
        texCb.textureCreate  = glTexCacheCreate;
        texCb.textureCreateExplicit = glTexCacheCreateExplicit;
        texCb.textureCreateFmt = glTexCacheCreateFmt;
        texCb.textureCreateExplicitFmt = glTexCacheCreateExplicitFmt;
        texCb.paletteIndexSupported = 1;
        texCb.textureDestroy = glTexCacheDestroy;
        texCb.efbLookup      = glTexCacheEFBLookup;
        texCb.efbIsKnownDest = rainfall::gl::efbIsKnownDest;
        texCb.efbInvalidateRange = rainfall::gl::efbInvalidateRange;
        texCb.textureCreateDeferralExpected = glTexCacheCreateDeferralExpected;
        g_rfTextureCache.init(texCb, (PaletteEntry*)g_palettes);
    }

    rainfall::gl::pipelinePrecompileFromDisk();
}

void backendBootstrapShutdown() {
    rainfall::gl::invalidateCachedDrawStateInternal();
    rainfall::gl::shutdownUniformStream(&s_drawUniformStream);
    rainfall::gl::shutdownUniformStream(&s_stateUniformStream);
    rainfall::gl::shutdownUniformStream(&s_boneUniformStream);
    rainfall::gl::shutdownUniformStream(&s_fragUniformStream);
    rainfall::gl::shutdownUniformStream(&s_fragPaletteUniformStream);
    rainfall::gl::shutdownUniformStream(&s_drawInstStream);

    g_rfPipelineCache.clear();
    g_rfPipelineCache.shutdown();

    if (s_bootstrapPipelineTriList)   { delete s_bootstrapPipelineTriList;   s_bootstrapPipelineTriList   = nullptr; }
    if (s_bootstrapPipelineTriStrip)  { delete s_bootstrapPipelineTriStrip;  s_bootstrapPipelineTriStrip  = nullptr; }
    if (s_bootstrapPipelineLineList)  { delete s_bootstrapPipelineLineList;  s_bootstrapPipelineLineList  = nullptr; }
    if (s_bootstrapPipelineLineStrip) { delete s_bootstrapPipelineLineStrip; s_bootstrapPipelineLineStrip = nullptr; }
    if (s_bootstrapPipelinePoints)    { delete s_bootstrapPipelinePoints;    s_bootstrapPipelinePoints    = nullptr; }
    if (s_bootstrapProgram) { glDeleteProgram(s_bootstrapProgram); s_bootstrapProgram = 0; }

    for (auto& pair : s_samplerCache) glDeleteSamplers(1, &pair.second);
    s_samplerCache.clear();

    if (s_defaultSampler) { glDeleteSamplers(1, &s_defaultSampler); s_defaultSampler = 0; }
    if (s_whiteTexture)   { glDeleteTextures(1, &s_whiteTexture);   s_whiteTexture   = 0; }
    if (s_bgCopySampler)  { glDeleteSamplers(1, &s_bgCopySampler);  s_bgCopySampler  = 0; }
    if (s_blackTexture)   { glDeleteTextures(1, &s_blackTexture);   s_blackTexture   = 0; }

    {
        std::lock_guard<std::mutex> lock(s_pendingTexUploadsMutex);
        for (auto& p : s_pendingTexUploads) free(p.transfer);
        s_pendingTexUploads.clear();
    }

    if (g_rfBackend) {
        g_rfBackend->efbCopyCleanup();
        g_rfBackend->efbFlushDeferredDestroy();
        g_rfBackend->shaderShutdown();
    }
}
} // namespace rainfall::gl


namespace rainfall::gl {
static constexpr u32 kDrawVtxUniformStride =
    (u32)((sizeof(rainfall::gpu::DrawVtxUniforms) + 15u) & ~15u);
} // namespace rainfall::gl


namespace rainfall::gl {
static inline bool viewportEqual(const gpu::Viewport& a, const gpu::Viewport& b) {
    return a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h && a.minDepth == b.minDepth &&
           a.maxDepth == b.maxDepth;
}

static inline bool scissorEqual(const gpu::Scissor& a, const gpu::Scissor& b) {
    return a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h;
}
} // namespace rainfall::gl


namespace rainfall::gl {
struct ResolvedTextureBinding {
    GLuint texture;
    bool clampToEdge;
};
} // namespace rainfall::gl

namespace rainfall::gl {
static ResolvedTextureBinding resolveTextureBinding(const gpu::FrameData* frame,
                                                            const gpu::TexBinding& binding) {
    ResolvedTextureBinding resolved = {};

    if (binding.texture && binding.texture != binding.sourceData) {
        GLuint texId = (GLuint)(uintptr_t)binding.texture;
        if (rainfall::gl::textureHasPendingUpload(texId))
            rainfall::gl::textureFlushUploadsInternal();
        if (rainfall::gl::textureLevel0HasStorage(texId)) {
            void* cachedGpu =
                binding.sourceData ? g_rfTextureCache.lookupCached(binding.sourceData) : nullptr;
            if (!cachedGpu || cachedGpu == binding.texture) {
                resolved.texture = texId;
                return resolved;
            }
        }
    }

    if (!binding.sourceData || binding.width == 0 || binding.height == 0 ||
        binding.width > 4096 || binding.height > 4096) {
        return resolved;
    }

    GLuint efbTex = (GLuint)rainfall::gl::efbLookup(binding.sourceData, binding.width, binding.height);
    if (efbTex) {
        resolved.texture = efbTex;
        resolved.clampToEdge = true;
        return resolved;
    }

    bool isEFB = false;
    void* gpuTex = rainfall::frame::decodeTexBinding(frame, binding, &isEFB);
    if (rainfall::gl::textureHasPendingUploads()) {
        rainfall::gl::textureFlushUploadsInternal();
    }
    if (gpuTex) {
        resolved.texture = (GLuint)(uintptr_t)gpuTex;
        resolved.clampToEdge = isEFB;
    }
    return resolved;
}

} // namespace rainfall::gl


namespace rainfall::gpu {
static bool texBindingArrayEqual(const TexBinding* a, const TexBinding* b, u8 count) {
    for (u8 i = 0; i < count; i++) {
        if (!rainfall::gpu::texBindingEqual(a[i], b[i])) return false;
    }
    return true;
}
} // namespace rainfall::gpu


namespace rainfall::gl {
static void prepareTexBinding(const gpu::FrameData* frame, gpu::TexBinding* binding, f32 drawLodBias) {
    if (!binding) return;

    const int isCtf = binding->sourceData && rainfall::gl::efbIsCtfDest(binding->sourceData);
    const int applySmallEfbLod =
        !isCtf && !binding->texture && binding->sourceData && binding->width > 0 && g_rfBackend &&
        g_rfBackend->efbIsKnownDest(binding->sourceData);
    int gw = g_rfRenderState.gameWidth > 0 ? g_rfRenderState.gameWidth : 640;
    ResolvedTextureBinding resolved = {};
    if (!binding->texture && binding->sourceData) {
        resolved = rainfall::gl::resolveTextureBinding(frame, *binding);
        if (resolved.texture)
            binding->texture = (void*)(uintptr_t)resolved.texture;
    } else if (binding->texture) {
        GLuint texId = (GLuint)(uintptr_t)binding->texture;
        if (rainfall::gl::textureHasPendingUpload(texId))
            rainfall::gl::textureFlushUploadsInternal();
        resolved.texture = texId;
        if (binding->sourceData) {
            GLuint efbTex =
                (GLuint)rainfall::gl::efbLookup(binding->sourceData, binding->width, binding->height);
            if (efbTex) {
                resolved.texture = efbTex;
                resolved.clampToEdge = true;
                binding->texture = (void*)(uintptr_t)efbTex;
            }
        }
    }

    if (!binding->sampler && (binding->texture || binding->sourceData)) {
        const gpu::SamplerParams sp = gpu::computeSamplerParams(*binding, drawLodBias, applySmallEfbLod, gw,
                                                                resolved.clampToEdge, binding->texture);
        GLuint samplerId = rainfall::gl::samplerGetOrCreateInternal(
            sp.wrapS, sp.wrapT, sp.minFilter, sp.magFilter, sp.minLOD, sp.maxLOD, sp.lodBias, sp.maxAniso);
        if (samplerId)
            binding->sampler = (void*)(uintptr_t)samplerId;
    }
}

static void ensurePreparedUniformCapacity(u32 commandCount) {
    if (s_prepDrawRangeOff.size() < commandCount) {
        s_prepDrawRangeOff.resize(commandCount);
        s_prepStateRangeOff.resize(commandCount);
        s_prepBoneRangeOff.resize(commandCount);
        s_prepFragRangeOff.resize(commandCount);
        s_prepFragPaletteRangeOff.resize(commandCount);
    }
}

static constexpr u32 kInitSrc = 0xFFFFFFFEu;
static constexpr u32 kNoSrc = 0xFFFFFFFFu;

static bool reserveUniformStreams(const gpu::DrawCommand* commands, u32 count) {
    struct Upload {
        UniformStream& stream;
        u32 stride;
        u32 gpu::DrawCommand::*offset;
        u32 last = kInitSrc;
        u32 bytes = 0;
    };
    Upload uploads[] = {
        {s_drawUniformStream, sizeof(gpu::DrawVtxUniforms), &gpu::DrawCommand::drawVtxUniformOffset},
        {s_stateUniformStream, sizeof(gpu::StateVtxUniforms), &gpu::DrawCommand::stateVtxUniformOffset},
        {s_boneUniformStream, sizeof(gpu::BoneVtxUniforms), &gpu::DrawCommand::boneVtxUniformOffset},
        {s_fragUniformStream, sizeof(gpu::FragUniforms), &gpu::DrawCommand::fragUniformOffset},
        {s_fragPaletteUniformStream, sizeof(gpu::FragPaletteUniforms), &gpu::DrawCommand::fragPaletteUniformOffset},
    };
    Upload* pending[std::size(uploads)];
    u32 pendingCount = 0;
    for (auto& upload : uploads) {
        upload.stride = alignUpU32(upload.stride, s_uniformBufferOffsetAlign);
        if (count * upload.stride > upload.stream.capacity) pending[pendingCount++] = &upload;
    }
    if (!pendingCount) return true;

    for (u32 i = 0; i < count; ++i) {
        const auto& cmd = commands[i];
        if (!cmd.vertexCount) continue;
        for (u32 j = 0; j < pendingCount; ++j) {
            auto& upload = *pending[j];
            const u32 offset = cmd.*upload.offset;
            if (offset == upload.last) continue;
            if (&upload.stream == &s_fragPaletteUniformStream && offset == kNoSrc) continue;
            upload.last = offset;
            upload.bytes += upload.stride;
        }
    }
    for (auto& upload : uploads) {
        auto& stream = upload.stream;
        if (upload.bytes <= stream.capacity) continue;
        UniformStream replacement;
        if (!initUniformStream(&replacement, std::max(stream.capacity * 2, upload.bytes))) {
            logging::error("gl", "Failed to grow uniform stream to %u bytes", upload.bytes);
            return false;
        }
        shutdownUniformStream(&stream);
        stream = replacement;
    }
    return true;
}

static bool prepareUniformStreams(gpu::FrameData* frame, u32 startCmd, u32 endCmd) {
    if (!frame || startCmd >= endCmd) return false;
    if (!reserveUniformStreams(frame->commands + startCmd, endCmd - startCmd)) return false;

    beginUniformStreamUpload(&s_drawUniformStream);
    beginUniformStreamUpload(&s_drawInstStream);
    beginUniformStreamUpload(&s_stateUniformStream);
    beginUniformStreamUpload(&s_boneUniformStream);
    beginUniformStreamUpload(&s_fragUniformStream);
    beginUniformStreamUpload(&s_fragPaletteUniformStream);

    rainfall::gl::ensurePreparedUniformCapacity(endCmd);

    static const gpu::BoneVtxUniforms s_noBoneVtxUniforms = {};
    static gpu::BoneVtxUniforms s_packedBoneVtx;
    static gpu::DrawVtxUniforms s_packedDrawVtx;
    static gpu::StateVtxUniforms s_packedStateVtx;

    u32 lastDrawSrc = kInitSrc,         lastDrawRange = 0;
    u32 lastStateSrc = kInitSrc,        lastStateRange = 0;
    u32 lastBoneSrc = kInitSrc,         lastBoneRange = 0;
    u32 lastFragSrc = kInitSrc,         lastFragRange = 0;
    u32 lastFragPaletteSrc = kInitSrc,  lastFragPaletteRange = 0;

    for (u32 i = startCmd; i < endCmd; i++) {
        const gpu::DrawCommand& cmd = frame->commands[i];
        if (cmd.vertexCount == 0) continue;

        {
            if (cmd.drawVtxUniformOffset != lastDrawSrc) {
                const gpu::DrawVtxUniforms* src =
                    (const gpu::DrawVtxUniforms*)(frame->uniformBuffer + cmd.drawVtxUniformOffset);
                rainfall::uniforms::packDrawVtxUniformsColumnMajor(&s_packedDrawVtx, src);
                lastDrawRange =
                    rainfall::gl::streamUpload(&s_drawUniformStream, &s_packedDrawVtx,
                                     sizeof(gpu::DrawVtxUniforms), s_uniformBufferOffsetAlign);
                lastDrawSrc = cmd.drawVtxUniformOffset;
            }
            s_prepDrawRangeOff[i] = lastDrawRange;
        }

        {
            if (cmd.stateVtxUniformOffset != lastStateSrc) {
                const gpu::StateVtxUniforms* su =
                    (const gpu::StateVtxUniforms*)(frame->uniformBuffer + cmd.stateVtxUniformOffset);
                rainfall::uniforms::packStateVtxUniformsColumnMajor(&s_packedStateVtx, su);
                lastStateRange =
                    rainfall::gl::streamUpload(&s_stateUniformStream, &s_packedStateVtx,
                                     sizeof(gpu::StateVtxUniforms), s_uniformBufferOffsetAlign);
                lastStateSrc = cmd.stateVtxUniformOffset;
            }
            s_prepStateRangeOff[i] = lastStateRange;
        }

        {
            if (cmd.boneVtxUniformOffset != lastBoneSrc) {
                const gpu::BoneVtxUniforms* bu = &s_noBoneVtxUniforms;
                if (cmd.boneVtxUniformOffset != kNoSrc) {
                    bu = (const gpu::BoneVtxUniforms*)(frame->uniformBuffer + cmd.boneVtxUniformOffset);
                }
                rainfall::uniforms::packBoneVtxUniformsColumnMajor(&s_packedBoneVtx, bu);
                lastBoneRange =
                    rainfall::gl::streamUpload(&s_boneUniformStream, &s_packedBoneVtx,
                                     sizeof(gpu::BoneVtxUniforms), s_uniformBufferOffsetAlign);
                lastBoneSrc = cmd.boneVtxUniformOffset;
            }
            s_prepBoneRangeOff[i] = lastBoneRange;
        }

        {
            if (cmd.fragUniformOffset != lastFragSrc) {
                const void* fu = frame->uniformBuffer + cmd.fragUniformOffset;
                lastFragRange =
                    rainfall::gl::streamUpload(&s_fragUniformStream, fu, sizeof(gpu::FragUniforms),
                                     s_uniformBufferOffsetAlign);
                lastFragSrc = cmd.fragUniformOffset;
            }
            s_prepFragRangeOff[i] = lastFragRange;
        }

        if (cmd.fragPaletteUniformOffset != kNoSrc) {
            if (cmd.fragPaletteUniformOffset != lastFragPaletteSrc) {
                const void* pu = frame->uniformBuffer + cmd.fragPaletteUniformOffset;
                lastFragPaletteRange =
                    rainfall::gl::streamUpload(&s_fragPaletteUniformStream, pu,
                                     sizeof(gpu::FragPaletteUniforms), s_uniformBufferOffsetAlign);
                lastFragPaletteSrc = cmd.fragPaletteUniformOffset;
            }
            s_prepFragPaletteRangeOff[i] = lastFragPaletteRange;
        } else {
            s_prepFragPaletteRangeOff[i] = kNoSrc;
        }
    }

    rainfall::gl::endUniformStreamUpload(&s_drawUniformStream);
    rainfall::gl::endUniformStreamUpload(&s_stateUniformStream);
    rainfall::gl::endUniformStreamUpload(&s_boneUniformStream);
    rainfall::gl::endUniformStreamUpload(&s_fragUniformStream);
    rainfall::gl::endUniformStreamUpload(&s_fragPaletteUniformStream);

    s_uniformStreamsPrepared = true;
    return true;
}

void prepareUniformStreamsForFrame(gpu::FrameData* frame) {
    if (!frame || frame->commandCount == 0) return;
    s_uniformStreamsPrepared = false;
    rainfall::gl::prepareUniformStreams(frame, 0, frame->commandCount);
}

static void prepareDrawResources(gpu::FrameData* frame, u32 startCmd, u32 endCmd) {
    if (!frame || startCmd >= endCmd) return;

    const f32 resolutionLodBias =
        gpu::resolutionLodBias(g_rfRenderState.renderWidth, g_rfRenderState.gameWidth);

    for (u32 i = startCmd; i < endCmd; i++) {
        gpu::DrawCommand& cmd = frame->commands[i];
        if (cmd.vertexCount == 0) continue;

        if (!cmd.resolvedPipeline && cmd.shaderHash != 0) {
            const shader::Config* shaderConfig = nullptr;
            if (cmd.shaderConfigOffset != 0xFFFFFFFFu) {
                shaderConfig =
                    (const shader::Config*)(frame->uniformBuffer + cmd.shaderConfigOffset);
            }
            cmd.resolvedPipeline = getOrCreatePipeline(cmd.shaderHash, cmd.primitiveType,
                                                       &cmd.renderState, shaderConfig);
        }

        if (cmd.numTexBindings == 0 ||
            cmd.texBindingsOffset == gpu::kTexbindingsOffsetNone) {
            continue;
        }

        const f32 drawLodBias = gpu::drawLodBiasFor(cmd, resolutionLodBias);

        gpu::TexBinding* texBindings =
            (gpu::TexBinding*)(frame->texBindingsPool + cmd.texBindingsOffset);
        for (u8 t = 0; t < cmd.numTexBindings; t++)
            rainfall::gl::prepareTexBinding(frame, &texBindings[t], drawLodBias);
    }

    if (rainfall::gl::textureHasPendingUploads())
        rainfall::gl::textureFlushUploadsInternal();
}

void prepareDrawCommandRange(gpu::FrameData* frame, u32 startCmd, u32 endCmd) {
    if (!frame || startCmd >= endCmd) return;
    rainfall::gl::prepareDrawResources(frame, startCmd, endCmd);
}
} // namespace rainfall::gl

// TODO remove hack
namespace rainfall::gl {
static const float kGxRasterOffset = 1.0f / 12.0f;
} // namespace rainfall::gl


namespace rainfall::gl {
bool setViewportF(float x, float y, float w, float h);

void flushDrawCommandRangeInternal(unsigned int vertexBuffer,
                                                    unsigned int vertexArray,
                                                    gpu::FrameData* frame,
                                                    u32 startCmd, u32 endCmd,
                                                    int winVpX, int winVpY,
                                                    int winVpW, int winVpH) {
    if (!frame || startCmd >= endCmd) return;

    rainfall::gl::setInstancingAllowed(true);
    const bool reversedDepth = rainfall::gl::reversedDepthActive();

    const Pipeline* lastPipeline       = nullptr;
    u64                 lastVertexBufferHandle = 0xFFFFFFFFFFFFFFFFULL;
    unsigned int        lastVertexBuffer   = 0;
    gpu::Viewport       lastVp = {};
    gpu::Scissor        lastSc = {};
    bool                vpSet = false, scSet = false;
    u8                  lastNumTexBindings = s_flushNumTexBindings;
    u32                 lastTexBindingsOffset = s_flushTexBindingsOffset;
    bool                texBindingsSet = s_flushTexCacheValid;
    u32                 lastDrawRangeOff = 0xFFFFFFFFu;
    u32                 lastBoneRangeOff = 0xFFFFFFFFu;
    u32                 lastStateRangeOff = 0xFFFFFFFFu;
    u32                 lastFragRangeOff = 0xFFFFFFFFu;
    u32                 lastFragPaletteRangeOff = 0xFFFFFFFFu;
    u32                 lastBoundDrawRangeOff = 0xFFFFFFFFu;
    GLuint              lastBoundDrawBuf = 0;
    u32                 lastBoundBoneRangeOff = 0xFFFFFFFFu;
    u32                 lastBoundStateRangeOff = 0xFFFFFFFFu;
    u32                 lastBoundFragRangeOff = 0xFFFFFFFFu;
    u32                 lastBoundFragPaletteRangeOff = 0xFFFFFFFFu;

    float scaleX = (float)winVpW / s_gameBaseW;
    float scaleY = (float)winVpH / s_gameBaseH;

    if (!s_uniformStreamsPrepared && !prepareUniformStreams(frame, 0, frame->commandCount)) return;

    if (s_lastBoundDrawVao != vertexArray) {
        glBindVertexArray(vertexArray);
        s_lastBoundDrawVao = vertexArray;
    }

    auto& instStream = s_drawUniformStream.persistent ? s_drawUniformStream : s_drawInstStream;
    static gpu::DrawVtxUniforms s_drawInstRepack[kMaxDrawInstances];

    for (u32 i = startCmd; i < endCmd; ) {
        gpu::DrawCommand& cmd0 = frame->commands[i];
        if (cmd0.vertexCount == 0) {
            i++;
            continue;
        }
        if ((cmd0.renderState.cullMode & 3u) == 3u &&
        (cmd0.primitiveType == 0 || cmd0.primitiveType == 1)) {
            i++;
            continue;
        }

        const Pipeline* pipeline = (const Pipeline*)cmd0.resolvedPipeline;
        if (!pipeline && cmd0.shaderHash != 0) {
            const shader::Config* shaderConfig = nullptr;
            if (cmd0.shaderConfigOffset != 0xFFFFFFFFu) {
                shaderConfig =
                    (const shader::Config*)(frame->uniformBuffer + cmd0.shaderConfigOffset);
            }
            pipeline = getOrCreatePipeline(cmd0.shaderHash, cmd0.primitiveType,
                                           &cmd0.renderState, shaderConfig);
            cmd0.resolvedPipeline = (void*)pipeline;
        }

        const u32 instOffset = alignUpU32(instStream.cursor, s_uniformBufferOffsetAlign);
        const u32 maxInstances =
            std::min<u32>(kMaxDrawInstances, (instStream.capacity - instOffset) / kDrawVtxUniformStride);
        const gpu::InstanceBatch batch = gpu::scanInstanceBatch(
            frame->commands, i, endCmd, maxInstances, s_instancingEnabled, kDrawVtxUniformStride);
        const u32 instanceCount = batch.instanceCount;
        const u32 cmdSpan = batch.cmdSpan;
        const gpu::DrawCommand& cmd = cmd0;

        const bool hasShaderPipeline = (pipeline != nullptr);
        if (!pipeline) pipeline = getBootstrapPipeline(cmd.primitiveType);
        if (!pipeline) {
            i++;
            continue;
        }

        if (pipeline != lastPipeline) {
            applyRenderState(pipeline);
            lastPipeline = pipeline;
#if RAINFALL_DEV_MODE
            rainfall::dev::statsRecordPipelineSwitch();
#endif
        }

        if (cmd.vertexBufferHandle != lastVertexBufferHandle) {
            lastVertexBufferHandle = cmd.vertexBufferHandle;
            lastVertexBuffer = rainfall::gl::resolveVertexBufferHandle(cmd.vertexBufferHandle);
            if (!lastVertexBuffer)
                lastVertexBuffer = vertexBuffer;
            unsigned int drawVao = rainfall::gl::resolveVertexArrayHandle(cmd.vertexBufferHandle);
            if (!drawVao)
                drawVao = vertexArray;
            if (s_lastBoundDrawVao != drawVao) {
                glBindVertexArray(drawVao);
                s_lastBoundDrawVao = drawVao;
            }
        }

        if (!vpSet || !rainfall::gl::viewportEqual(cmd.viewport, lastVp)) {
            if (cmd.viewport.w > 0 && cmd.viewport.h > 0) {
                const float scaledX = cmd.viewport.x * scaleX;
                const float scaledY = cmd.viewport.y * scaleY;
                const float scaledW = cmd.viewport.w * scaleX;
                const float scaledH = cmd.viewport.h * scaleY;
                const GLint vLeft   = (GLint)floorf(scaledX + 0.5f);
                const GLint vTop    = (GLint)floorf(scaledY + 0.5f);
                const GLint vRight  = (GLint)floorf(scaledX + scaledW + 0.5f);
                const GLint vBottom = (GLint)floorf(scaledY + scaledH + 0.5f);
                GLint vx = winVpX + vLeft;
                GLint vy = winVpY + (GLint)winVpH - vBottom;
                GLsizei vw = (GLsizei)(vRight - vLeft);
                GLsizei vh = (GLsizei)(vBottom - vTop);
                if (!rainfall::gl::setViewportF((float)winVpX + (cmd.viewport.x - kGxRasterOffset) * scaleX,
                                      (float)(winVpY + (GLint)winVpH) - (cmd.viewport.y - kGxRasterOffset + cmd.viewport.h) * scaleY,
                                      scaledW, scaledH)) {
                    glViewport(vx, vy, vw, vh);
                }
                if (reversedDepth) {
                    glDepthRange(1.0 - (GLdouble)cmd.viewport.maxDepth,
                                 1.0 - (GLdouble)cmd.viewport.minDepth);
                } else {
                    glDepthRange((GLdouble)cmd.viewport.minDepth, (GLdouble)cmd.viewport.maxDepth);
                }
            } else {
                glViewport(winVpX, winVpY, winVpW, winVpH);
                glDepthRange(0.0, 1.0);
            }
            lastVp = cmd.viewport;
            vpSet  = true;
        }

        if (!scSet || !rainfall::gl::scissorEqual(cmd.scissor, lastSc)) {
            if (cmd.scissor.w > 0 && cmd.scissor.h > 0) {
                glEnable(GL_SCISSOR_TEST);
                const GLint scLeft   = (GLint)floorf((float)cmd.scissor.x * scaleX + 0.5f);
                const GLint scTop    = (GLint)floorf((float)cmd.scissor.y * scaleY + 0.5f);
                const GLint scRight  = (GLint)floorf((float)(cmd.scissor.x + cmd.scissor.w) * scaleX + 0.5f);
                const GLint scBottom = (GLint)floorf((float)(cmd.scissor.y + cmd.scissor.h) * scaleY + 0.5f);
                GLint sx = winVpX + scLeft;
                GLint sy = winVpY + (GLint)winVpH - scBottom;
                GLsizei sw = (GLsizei)(scRight - scLeft);
                GLsizei sh = (GLsizei)(scBottom - scTop);
                glScissor(sx, sy, sw, sh);
            } else {
                glEnable(GL_SCISSOR_TEST);
                glScissor(winVpX, winVpY, winVpW, winVpH);
            }
            lastSc = cmd.scissor;
            scSet  = true;
        }

        GLuint drawBuf = s_drawUniformStream.buffer;
        if (instanceCount == 1) {
            lastDrawRangeOff = s_prepDrawRangeOff[i];
        } else {
            u32 packed = 0;
            for (u32 s = 0; s < cmdSpan; ++s) {
                const auto& c = frame->commands[i + s];
                if (!c.vertexCount) continue;
                const auto* src = reinterpret_cast<const gpu::DrawVtxUniforms*>(frame->uniformBuffer + c.drawVtxUniformOffset);
                uniforms::packDrawVtxUniformsColumnMajor(&s_drawInstRepack[packed++], src);
            }
            lastDrawRangeOff = streamUpload(&instStream, s_drawInstRepack, instanceCount * sizeof(gpu::DrawVtxUniforms),
                                            s_uniformBufferOffsetAlign);
            drawBuf = instStream.buffer;
        }

        lastStateRangeOff = s_prepStateRangeOff[i];
        lastBoneRangeOff = s_prepBoneRangeOff[i];
        lastFragRangeOff = s_prepFragRangeOff[i];
        if (cmd.fragPaletteUniformOffset != 0xFFFFFFFFu) {
            lastFragPaletteRangeOff = s_prepFragPaletteRangeOff[i];
        }

        if (lastDrawRangeOff != lastBoundDrawRangeOff || drawBuf != lastBoundDrawBuf) {
            glBindBufferRange(GL_UNIFORM_BUFFER, kBindDrawUniforms, drawBuf,
                              lastDrawRangeOff,
                              (GLsizeiptr)(instanceCount * kDrawVtxUniformStride));
            lastBoundDrawRangeOff = lastDrawRangeOff;
            lastBoundDrawBuf = drawBuf;
        }
        if (lastStateRangeOff != lastBoundStateRangeOff) {
            glBindBufferRange(GL_UNIFORM_BUFFER, kBindStateUniforms, s_stateUniformStream.buffer,
                              lastStateRangeOff, sizeof(gpu::StateVtxUniforms));
            lastBoundStateRangeOff = lastStateRangeOff;
        }
        if (lastBoneRangeOff != lastBoundBoneRangeOff) {
            glBindBufferRange(GL_UNIFORM_BUFFER, kBindBoneUniforms, s_boneUniformStream.buffer,
                              lastBoneRangeOff, sizeof(gpu::BoneVtxUniforms));
            lastBoundBoneRangeOff = lastBoneRangeOff;
        }
        if (lastFragRangeOff != lastBoundFragRangeOff) {
            glBindBufferRange(GL_UNIFORM_BUFFER, kBindFSUniforms, s_fragUniformStream.buffer,
                              lastFragRangeOff, sizeof(gpu::FragUniforms));
            lastBoundFragRangeOff = lastFragRangeOff;
        }
        if (cmd.fragPaletteUniformOffset != 0xFFFFFFFFu &&
            lastFragPaletteRangeOff != lastBoundFragPaletteRangeOff) {
            glBindBufferRange(GL_UNIFORM_BUFFER, kBindFSPaletteUniforms,
                              s_fragPaletteUniformStream.buffer, lastFragPaletteRangeOff,
                              sizeof(gpu::FragPaletteUniforms));
            lastBoundFragPaletteRangeOff = lastFragPaletteRangeOff;
        }

        if (hasShaderPipeline && cmd.numTexBindings > 0) {
            const gpu::TexBinding* cmdBindings = (const gpu::TexBinding*)(
                frame->texBindingsPool + cmd.texBindingsOffset);
            u8 numToBind = cmd.numTexBindings;
            if (numToBind > 8) numToBind = 8;

            bool texChanged =
                !texBindingsSet || numToBind != lastNumTexBindings ||
                cmd.texBindingsOffset != lastTexBindingsOffset ||
                !rainfall::gpu::texBindingArrayEqual(cmdBindings, s_flushTexBindings, numToBind);

            if (texChanged) {
                for (u8 t = 0; t < numToBind; t++) {
                    GLuint texId = s_whiteTexture;
                    u64 samplerId = (u64)s_defaultSampler;
                    const gpu::TexBinding& bind = cmdBindings[t];
                    if (bind.texture && bind.sampler) {
                        texId = (GLuint)(uintptr_t)bind.texture;
                        samplerId = (u64)bind.sampler;
                    } else if (bind.sourceData) {
                        ResolvedTextureBinding resolved = rainfall::gl::resolveTextureBinding(frame, bind);
                        if (resolved.texture)
                            texId = resolved.texture;
                        if (bind.sampler)
                            samplerId = (u64)bind.sampler;
                        else if (resolved.texture) {
                            const gpu::SamplerParams sp = gpu::computeSamplerParams(
                                bind, 0.0f, 0, 0, resolved.clampToEdge,
                                (const void*)(uintptr_t)resolved.texture);
                            samplerId = rainfall::gl::samplerGetOrCreateInternal(
                                sp.wrapS, sp.wrapT, sp.minFilter, sp.magFilter, sp.minLOD, sp.maxLOD,
                                sp.lodBias, sp.maxAniso);
                        }
                    }

                    if (s_flushCurrentTextureUnit != (int)t) {
                        glActiveTexture(GL_TEXTURE0 + t);
                        s_flushCurrentTextureUnit = (int)t;
                    }
                    const bool textureChanged = (s_flushBoundTextures[t] != texId);
                    if (textureChanged) {
                        glBindTexture(GL_TEXTURE_2D, texId);
                        s_flushBoundTextures[t] = texId;
                    }
                    if (s_flushBoundSamplers[t] != samplerId) {
                        glBindSampler(t, (GLuint)samplerId);
                        s_flushBoundSamplers[t] = samplerId;
                    }
                    s_flushTexBindings[t] = cmdBindings[t];
                }
                for (u8 t = numToBind; t < 8; t++) {
                    s_flushBoundTextures[t] = 0;
                    s_flushBoundSamplers[t] = 0;
                    memset(&s_flushTexBindings[t], 0, sizeof(s_flushTexBindings[t]));
                }
                lastNumTexBindings = numToBind;
                lastTexBindingsOffset = cmd.texBindingsOffset;
                texBindingsSet = true;
#if RAINFALL_DEV_MODE
                rainfall::dev::statsRecordTextureSwitch();
#endif
            }
        }

        if (hasShaderPipeline && (cmd.flags & gpu::kSceneDepth) && s_blackTexture) {
            GLuint sceneDepth = gpu::drawSamplesSceneDepth(cmd) ? getSceneDepthSnapshot() : 0;
            GLuint farDepth = reversedDepth ? s_blackTexture : s_whiteTexture;
            GLuint bgCopy = 0;
            if (const void* bgDest = rainfall::gx::getEfbCopyFallback())
                bgCopy = (GLuint)efbLookup(bgDest, 0, 0);
            glActiveTexture(GL_TEXTURE0 + kBindSceneDepthTexture);
            glBindTexture(GL_TEXTURE_2D, sceneDepth ? sceneDepth : farDepth);
            glBindSampler(kBindSceneDepthTexture, s_defaultSampler);
            glActiveTexture(GL_TEXTURE0 + kBindBgCopyTexture);
            glBindTexture(GL_TEXTURE_2D, bgCopy ? bgCopy : s_blackTexture);
            glBindSampler(kBindBgCopyTexture, s_bgCopySampler ? s_bgCopySampler : s_defaultSampler);
            s_flushCurrentTextureUnit = (int)kBindBgCopyTexture;
        }

        if (cmd.indexCount > 0) {
            glDrawElementsInstanced(pipeline->primitiveType, (GLsizei)cmd.indexCount,
                                    GL_UNSIGNED_INT, (const void*)(uintptr_t)cmd.indexOffset,
                                    (GLsizei)instanceCount);
        } else {
            const GLint firstVertex = (GLint)(cmd.vertexOffset / gpu::kFixedVertexStride);
            glDrawArraysInstanced(pipeline->primitiveType, firstVertex, (GLsizei)cmd.vertexCount,
                                  (GLsizei)instanceCount);
        }

        i += cmdSpan;
    }

    s_flushNumTexBindings = lastNumTexBindings;
    s_flushTexBindingsOffset = lastTexBindingsOffset;
    s_flushTexCacheValid = texBindingsSet;

    rainfall::gl::replaceStreamFence(&s_drawUniformStream);
    if (s_drawInstStream.cursor) replaceStreamFence(&s_drawInstStream);
    rainfall::gl::replaceStreamFence(&s_stateUniformStream);
    rainfall::gl::replaceStreamFence(&s_boneUniformStream);
    rainfall::gl::replaceStreamFence(&s_fragUniformStream);
    rainfall::gl::replaceStreamFence(&s_fragPaletteUniformStream);

    glDisable(GL_SCISSOR_TEST);
}
} // namespace rainfall::gl


void rainfall::backend::GL::flushDrawCommands(rainfall::gpu::FrameData*) {}
void rainfall::backend::GL::flushDrawCommandRange(rainfall::gpu::FrameData*,
                                        u32, u32) {}
