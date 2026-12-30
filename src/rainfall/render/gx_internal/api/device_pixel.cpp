#include "rainfall/render/gx_internal/device.hpp"
#include "rainfall/log.h"
#include "rainfall/render/backend.h"
#include "rainfall/render/gpu/gpu.h"
#include "rainfall/render/gpu/rf_overflow_log.h"
#include "rainfall/render/rf/render.hpp"
#include "rainfall/render/rf/renderer.h"

namespace rainfall::gx {

void Device::GXSetZMode(GXBool compare_enable, GXCompare func, GXBool update_enable) {
    rainfall::gx::cmdWriteOpcode(gpu::RenderCommandOpcode::GxSetZmode);
    rainfall::gx::cmdWriteU8((u8)compare_enable);
    rainfall::gx::cmdWriteU8((u8)func);
    rainfall::gx::cmdWriteU8((u8)update_enable);
    m_submitState.zMode.enable = compare_enable;
    m_submitState.zMode.func = func;
    m_submitState.zMode.updateEnable = update_enable;
    state::setDirty(&m_submitState, gx::dirty::Zmode);
}

void Device::GXSetZCompLoc(GXBool before_tex) {
    rainfall::gx::cmdWriteOpcode(gpu::RenderCommandOpcode::GxSetZcomploc);
    rainfall::gx::cmdWriteU8((u8)before_tex);
    m_submitState.zCompLoc = before_tex;
    state::setDirty(&m_submitState, gx::dirty::Ztex);
}

void Device::GXSetBlendMode(GXBlendMode type, GXBlendFactor src_factor, GXBlendFactor dst_factor, GXLogicOp op) {
    rainfall::gx::cmdWriteOpcode(gpu::RenderCommandOpcode::GxSetBlendMode);
    rainfall::gx::cmdWriteU8((u8)type);
    rainfall::gx::cmdWriteU8((u8)src_factor);
    rainfall::gx::cmdWriteU8((u8)dst_factor);
    rainfall::gx::cmdWriteU8((u8)op);
    m_submitState.blend.mode = type;
    m_submitState.blend.srcFactor = src_factor;
    m_submitState.blend.dstFactor = dst_factor;
    m_submitState.blend.logicOp = op;
    state::setDirty(&m_submitState, gx::dirty::Blend);
}

void Device::GXSetColorUpdate(GXBool update_enable) {
    rainfall::gx::cmdWriteOpcode(gpu::RenderCommandOpcode::GxSetColorUpdate);
    rainfall::gx::cmdWriteU8((u8)update_enable);
    m_submitState.colorUpdate = update_enable;
    state::setDirty(&m_submitState, gx::dirty::Blend);
}

void Device::GXSetAlphaUpdate(GXBool update_enable) {
    rainfall::gx::cmdWriteOpcode(gpu::RenderCommandOpcode::GxSetAlphaUpdate);
    rainfall::gx::cmdWriteU8((u8)update_enable);
    m_submitState.alphaUpdate = update_enable;
    state::setDirty(&m_submitState, gx::dirty::Blend);
}

void Device::GXSetDstAlpha(GXBool enable, u8 alpha) {
    rainfall::gx::cmdWriteOpcode(gpu::RenderCommandOpcode::GxSetDstAlpha);
    rainfall::gx::cmdWriteU8((u8)enable);
    rainfall::gx::cmdWriteU8(alpha);
    m_submitState.dstAlphaEnabled = enable;
    m_submitState.dstAlpha = alpha;
    state::setDirty(&m_submitState, gx::dirty::Tev | gx::dirty::Blend);
}

void Device::GXSetDither(GXBool enable) {
    m_submitState.pixel.dither = enable;
}

void Device::GXSetPixelFmt(GXPixelFmt pix_fmt, GXZFmt16 z_fmt) {
    m_submitState.pixel.fmt = (u8)pix_fmt;
    m_submitState.pixel.zFmt = (u8)z_fmt;
    state::setDirty(&m_submitState, gx::dirty::Pixelfmt);
}
void Device::GXSetFieldMask(GXBool odd_mask, GXBool even_mask) { (void)odd_mask; (void)even_mask; }
void Device::GXSetFieldMode(GXBool field_mode, GXBool half_aspect_ratio) { (void)field_mode; (void)half_aspect_ratio; }
void Device::GXSetCoPlanar(GXBool enable) { (void)enable; }

void Device::GXSetCullMode(GXCullMode mode) {
    rainfall::gx::cmdWriteOpcode(gpu::RenderCommandOpcode::GxSetCullMode);
    rainfall::gx::cmdWriteU8((u8)mode);
    m_submitState.cullMode = mode;
    state::setDirty(&m_submitState, gx::dirty::Cull);
}

GXCullMode Device::GXGetCullMode() {
    return m_submitState.cullMode;
}

void Device::GXSetCopyFilter(GXBool aa, const u8 sample_pattern[12][2], GXBool vf, const u8 vfilter[7]) {
    (void)sample_pattern; (void)vfilter;
    m_copyFilterDisabled = (!aa && !vf) ? 1 : 0;
}

void Device::GXSetTexCopySrc(u16 left, u16 top, u16 wd, u16 ht) {
    m_efbCopyParams.srcLeft = left;
    m_efbCopyParams.srcTop = top;
    m_efbCopyParams.srcWd = wd;
    m_efbCopyParams.srcHt = ht;
    rainfall::gx::cmdWriteOpcode(gpu::RenderCommandOpcode::GxSetTexCopySrc);
    rainfall::gx::cmdWriteU16(left);
    rainfall::gx::cmdWriteU16(top);
    rainfall::gx::cmdWriteU16(wd);
    rainfall::gx::cmdWriteU16(ht);
}

void Device::GXSetTexCopyDst(u16 wd, u16 ht, GXTexFmt fmt, GXBool mipmap) {
    (void)mipmap;
    m_efbCopyParams.dstWd = wd;
    m_efbCopyParams.dstHt = ht;
    m_efbCopyParams.dstFmt = fmt;
    rainfall::gx::cmdWriteOpcode(gpu::RenderCommandOpcode::GxSetTexCopyDst);
    rainfall::gx::cmdWriteU16(wd);
    rainfall::gx::cmdWriteU16(ht);
    rainfall::gx::cmdWriteU8((u8)fmt);
}

void Device::GXSetDispCopySrc(u16 left, u16 top, u16 wd, u16 ht) {
    rainfall::logging::stub();
    (void)left; (void)top; (void)wd; (void)ht;
}
void Device::GXSetDispCopyDst(u16 wd, u16 ht) { rainfall::logging::stub(); (void)wd; (void)ht; }
void Device::GXSetDispCopyFrame2Field(GXCopyMode mode) { rainfall::logging::stub(); (void)mode; }
void Device::GXSetCopyClamp(GXClamp clamp) { rainfall::logging::stub(); (void)clamp; }
void Device::GXSetDispCopyYScale(f32 vscale) { rainfall::logging::stub(); (void)vscale; }

void Device::GXSetCopyClear(GXColor clear_clr, u32 clear_z) {
    m_copyClearParams.color = clear_clr;
    m_copyClearParams.z = clear_z;
    rainfall::gx::cmdWriteOpcode(gpu::RenderCommandOpcode::GxSetCopyClear);
    rainfall::gx::cmdWriteData(&clear_clr, sizeof(clear_clr));
    rainfall::gx::cmdWriteU32(clear_z);
    m_submitState.clearColor = clear_clr;
    m_submitState.clearZ = clear_z;
}

void Device::GXSetDispCopyGamma(GXGamma gamma) { rainfall::logging::stub(); (void)gamma; }
void Device::GXCopyDisp(void* dest, GXBool clear) { rainfall::logging::stub(); (void)dest; (void)clear; }

#ifndef _GX_TF_ZTF
#define _GX_TF_ZTF 0x10
#endif
void Device::GXCopyTex(void* dest, GXBool clear) {
    if (!dest || !m_gpuFrameData) return;
    u16 dstWd = m_efbCopyParams.dstWd;
    u16 dstHt = m_efbCopyParams.dstHt;
    if (dstWd == 0 || dstHt == 0) return;
    u8 isDepth = (m_efbCopyParams.dstFmt & _GX_TF_ZTF) ? 1 : 0;
    u8 isCtf = (m_efbCopyParams.dstFmt & 0x20) ? 1 : 0;
    if (m_gpuFrameData->efbCopyCount >= gpu::kMaxEfbCopies) {
        g_rfOverflowStats.efbCopyArrayFull++;
        RF_OVERFLOW_WARN("EFB copy array full: cap=%d (copy dropped, dest texture stale)",
                         gpu::kMaxEfbCopies);
        return;
    }
    if (g_rfBackend) {
        g_rfBackend->efbGetOrCreate(dest, dstWd, dstHt, isDepth);
    }
    gpu::EFBCopyCmd& cmd = m_gpuFrameData->efbCopies[m_gpuFrameData->efbCopyCount++];
    cmd.afterCommandIndex = m_gpuFrameData->commandCount;
    cmd.srcX = m_efbCopyParams.srcLeft;
    cmd.srcY = m_efbCopyParams.srcTop;
    cmd.srcW = m_efbCopyParams.srcWd;
    cmd.srcH = m_efbCopyParams.srcHt;
    cmd.dstW = dstWd;
    cmd.dstH = dstHt;
    cmd.destPtr = dest;
    cmd.clear = clear ? 1 : 0;
    cmd.isDepth = isDepth;
    cmd.nearestFilter = m_copyFilterDisabled;
    cmd.isCtf = isCtf;
    cmd.clearR = m_copyClearParams.color.r;
    cmd.clearG = m_copyClearParams.color.g;
    cmd.clearB = m_copyClearParams.color.b;
    cmd.clearA = m_copyClearParams.color.a;
    cmd.kind = efb::kCopyKindTexture;
}

void Device::RequestEfbReadback(const void* dest, u16 width, u16 height) {
    if (!m_gpuFrameData || !dest || width == 0 || height == 0) return;
    m_gpuFrameData->readbackDest = dest;
    m_gpuFrameData->readbackW = width;
    m_gpuFrameData->readbackH = height;
}

void Device::EfbColorSnapshot(u8 kind, bool force) {
    if (!m_gpuFrameData || (!force && !rainfall::render::supportsDepthAwareRefraction())) return;
    if (m_gpuFrameData->efbCopyCount >= gpu::kMaxEfbCopies) {
        g_rfOverflowStats.efbCopyArrayFull++;
        return;
    }
    gpu::EFBCopyCmd& cmd = m_gpuFrameData->efbCopies[m_gpuFrameData->efbCopyCount++];
    cmd = gpu::EFBCopyCmd{};
    cmd.afterCommandIndex = m_gpuFrameData->commandCount;
    cmd.kind = kind;
}

void Device::SetForceNoDepthWrite(bool enable) {
    const u8 value = enable ? 1 : 0;
    if (m_forceNoDepthWrite == value) return;
    m_forceNoDepthWrite = value;
    state::setDirty(&m_submitState, gx::dirty::Zmode);
}

void Device::GXClearBoundingBox() { rainfall::logging::stub(); }
void Device::GXReadBoundingBox(u16* left, u16* top, u16* right, u16* bottom) {
    if (left) *left = 0; if (top) *top = 0;
    if (right) *right = (u16)g_rfRenderState.gameWidth;
    if (bottom) *bottom = (u16)g_rfRenderState.gameHeight;
}

u16 Device::GXGetNumXfbLines(u16 efbHeight, f32 yScale) { (void)yScale; return efbHeight; }
f32 Device::GXGetYScaleFactor(u16 efbHeight, u16 xfbHeight) { return efbHeight == 0 ? 1.0f : (f32)xfbHeight / (f32)efbHeight; }
void Device::GXAdjustForOverscan(const GXRenderModeObj* rmin, GXRenderModeObj* rmout, u16 hor, u16 ver) { rainfall::logging::stub(); (void)rmin; (void)rmout; (void)hor; (void)ver; }

} // namespace rainfall::gx
