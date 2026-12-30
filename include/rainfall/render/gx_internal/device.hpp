#pragma once

#include "rainfall/render/gx_internal/internal.h"

namespace rainfall::gpu {
struct RenderState;
} // namespace rainfall::gpu
namespace rainfall::shader {
struct Config;
} // namespace rainfall::shader
namespace rainfall::gpu {
struct FragUniforms;
} // namespace rainfall::gpu
namespace rainfall::gpu {
struct DrawVtxUniforms;
} // namespace rainfall::gpu
namespace rainfall::gpu {
struct BoneVtxUniforms;
} // namespace rainfall::gpu
namespace rainfall::gpu {
struct StateVtxUniforms;
} // namespace rainfall::gpu
namespace rainfall::gpu {
struct TexBinding;
} // namespace rainfall::gpu
namespace rainfall {
struct TexObjState;
} // namespace rainfall
namespace rainfall::gpu {
struct Viewport;
} // namespace rainfall::gpu
namespace rainfall::gpu {
struct Scissor;
} // namespace rainfall::gpu

namespace rainfall::gx {

class Device {
public:
    ~Device();

    void GetRenderState(gpu::RenderState* out);
    void GetShaderConfig(shader::Config* out, int uniformMtx);
    void GetFragUniforms(gpu::FragUniforms* out, u32 dirty, bool dlFogCoefValid, f32 dlFogA, f32 dlFogB, f32 dlFogC);
    void GetDrawVtxUniforms(gpu::DrawVtxUniforms* out, int uniformMtx);
    void GetBoneVtxUniforms(gpu::BoneVtxUniforms* out);
    void GetStateVtxUniformsProjection(gpu::StateVtxUniforms* out);
    void GetStateVtxUniformsTexMtx(gpu::StateVtxUniforms* out);
    void GetStateVtxUniformsLighting(gpu::StateVtxUniforms* out);
    void GetTexBinding(gpu::TexBinding* out, const TexObjState* src);
    void RefreshTexCoordScaleRegs();
    void GetViewportScissor(gpu::Viewport* viewport, gpu::Scissor* scissor);

    void GXSetZMode(GXBool compare_enable, GXCompare func, GXBool update_enable);
    void GXSetZCompLoc(GXBool before_tex);
    void GXSetBlendMode(GXBlendMode type, GXBlendFactor src_factor, GXBlendFactor dst_factor, GXLogicOp op);
    void GXSetColorUpdate(GXBool update_enable);
    void GXSetAlphaUpdate(GXBool update_enable);
    void GXSetDstAlpha(GXBool enable, u8 alpha);
    void GXSetDither(GXBool enable);
    void GXSetPixelFmt(GXPixelFmt pix_fmt, GXZFmt16 z_fmt);
    void GXSetFieldMask(GXBool odd_mask, GXBool even_mask);
    void GXSetFieldMode(GXBool field_mode, GXBool half_aspect_ratio);
    void GXSetCoPlanar(GXBool enable);
    void GXSetCullMode(GXCullMode mode);
    GXCullMode GXGetCullMode();
    void GXSetCopyFilter(GXBool aa, const u8 sample_pattern[12][2], GXBool vf, const u8 vfilter[7]);
    void GXSetTexCopySrc(u16 left, u16 top, u16 wd, u16 ht);
    void GXSetTexCopyDst(u16 wd, u16 ht, GXTexFmt fmt, GXBool mipmap);
    void GXSetDispCopySrc(u16 left, u16 top, u16 wd, u16 ht);
    void GXSetDispCopyDst(u16 wd, u16 ht);
    void GXSetDispCopyFrame2Field(GXCopyMode mode);
    void GXSetCopyClamp(GXClamp clamp);
    void GXSetDispCopyYScale(f32 vscale);
    void GXSetCopyClear(GXColor clear_clr, u32 clear_z);
    void GXSetDispCopyGamma(GXGamma gamma);
    void GXCopyDisp(void* dest, GXBool clear);
    void GXCopyTex(void* dest, GXBool clear);
    void EfbColorSnapshot(u8 kind, bool force = false);
    void RequestEfbReadback(const void* dest, u16 width, u16 height);
    void SetForceNoDepthWrite(bool enable);
    void GXClearBoundingBox();
    void GXReadBoundingBox(u16* left, u16* top, u16* right, u16* bottom);
    u16  GXGetNumXfbLines(u16 efbHeight, f32 yScale);
    f32  GXGetYScaleFactor(u16 efbHeight, u16 xfbHeight);
    void GXAdjustForOverscan(const GXRenderModeObj* rmin, GXRenderModeObj* rmout, u16 hor, u16 ver);

    void GXSetVtxDesc(GXAttr attr, GXAttrType type);
    void GXSetVtxDescv(const GXVtxDescList* attrPtr);
    void GXClearVtxDesc();
    void GXSetVtxAttrFmt(GXVtxFmt vtxfmt, GXAttr attr, GXCompCnt cnt, GXCompType type, u8 frac);
    void GXSetVtxAttrFmtv(GXVtxFmt vtxfmt, const GXVtxAttrFmtList* list);
    void GXSetArray(GXAttr attr, const void* data, u8 stride);
    void GXSetArrayNativeEndian_PC(GXBool native);
    void GXSetArrayImmutable_PC(GXBool immutable);
    void GXInvalidateVtxCache();
    void GXSetTexCoordGen2(GXTexCoordID dst_coord, GXTexGenType func, GXTexGenSrc src_param, u32 mtx, GXBool normalize, u32 pt_texmtx);
    void GXSetNumTexGens(u8 nTexGens);
    void GXSetLineWidth(u8 width, GXTexOffset texOffsets);
    void GXSetPointSize(u8 pointSize, GXTexOffset texOffsets);
    void GXEnableTexOffsets(GXTexCoordID coord, u8 line_enable, u8 point_enable);
    u32  GXGetTexBufferSize(u16 width, u16 height, u32 format, u8 mipmap, u8 max_lod);

    void GXSetProjection(const f32 mtx[4][4], GXProjectionType type);
    void GXSetProjectionv(const f32* ptr);
    void GXGetProjectionv(f32* proj);
    void GXLoadPosMtxImm(const f32 mtx[3][4], u32 id);
    void GXLoadPosMtxIndx(u16 mtx_indx, u32 id);
    void GXLoadNrmMtxImm(const f32 mtx[3][4], u32 id);
    void GXLoadNrmMtxImm3x3(const f32 mtx[3][3], u32 id);
    void GXLoadNrmMtxIndx3x3(u16 mtx_indx, u32 id);
    void GXSetCurrentMtx(u32 id);
    void GXLoadTexMtxImm(const f32 mtx[][4], u32 id, GXTexMtxType type);
    void GXLoadTexMtxIndx(u16 mtx_indx, u32 id, GXTexMtxType type);
    void GXSetViewport(f32 left, f32 top, f32 wd, f32 ht, f32 nearz, f32 farz);
    void GXSetViewportJitter(f32 left, f32 top, f32 wd, f32 ht, f32 nearz, f32 farz, u32 field);
    void GXGetViewportv(f32* viewport);
    void GXSetScissor(u32 left, u32 top, u32 wd, u32 ht);
    void GXGetScissor(u32* left, u32* top, u32* width, u32* height);
    void GXSetScissorBoxOffset(s32 x_off, s32 y_off);
    void GXSetClipMode(GXClipMode mode);
    void GXSetZScaleOffset(f32 scale, f32 offset);
    void GXProject(f32 x, f32 y, f32 z, const f32 mtx[3][4], const f32* pm, const f32* vp, f32* sx, f32* sy, f32* sz);

    void GXSetNumChans(u8 nChans);
    void GXSetChanCtrl(GXChannelID chan, GXBool enable, GXColorSrc amb_src, GXColorSrc mat_src, u32 light_mask, GXDiffuseFn diff_fn, GXAttnFn attn_fn);
    void GXSetChanAmbColor(GXChannelID chan, GXColor amb_color);
    void GXSetChanMatColor(GXChannelID chan, GXColor mat_color);
    void GXInitLightAttn(GXLightObj* lt_obj, f32 a0, f32 a1, f32 a2, f32 k0, f32 k1, f32 k2);
    void GXInitLightAttnA(GXLightObj* lt_obj, f32 a0, f32 a1, f32 a2);
    void GXInitLightAttnK(GXLightObj* lt_obj, f32 k0, f32 k1, f32 k2);
    void GXInitLightSpot(GXLightObj* lt_obj, f32 cutoff, GXSpotFn spot_func);
    void GXInitLightDistAttn(GXLightObj* lt_obj, f32 ref_dist, f32 ref_br, GXDistAttnFn dist_func);
    void GXInitLightPos(GXLightObj* lt_obj, f32 x, f32 y, f32 z);
    void GXInitLightDir(GXLightObj* lt_obj, f32 nx, f32 ny, f32 nz);
    void GXInitSpecularDir(GXLightObj* lt_obj, f32 nx, f32 ny, f32 nz);
    void GXInitSpecularDirHA(GXLightObj* lt_obj, f32 nx, f32 ny, f32 nz, f32 hx, f32 hy, f32 hz);
    void GXInitLightColor(GXLightObj* lt_obj, GXColor color);
    void GXLoadLightObjImm(const GXLightObj* lt_obj, GXLightID light);
    void GXLoadLightObjIndx(u32 lt_obj_indx, GXLightID light);
    void GXSetFog(GXFogType type, f32 startz, f32 endz, f32 nearz, f32 farz, GXColor color);
    void GXSetFogColor(GXColor color);
    void GXInitFogAdjTable(GXFogAdjTable* table, u16 width, const f32 projmtx[4][4]);
    void GXSetFogRangeAdj(GXBool enable, u16 center, const GXFogAdjTable* table);

    void GXSetTevOp(GXTevStageID id, GXTevMode mode);
    void GXSetTevColorIn(GXTevStageID stage, GXTevColorArg a, GXTevColorArg b, GXTevColorArg c, GXTevColorArg d);
    void GXSetTevAlphaIn(GXTevStageID stage, GXTevAlphaArg a, GXTevAlphaArg b, GXTevAlphaArg c, GXTevAlphaArg d);
    void GXSetTevColorOp(GXTevStageID stage, GXTevOp op, GXTevBias bias, GXTevScale scale, GXBool clamp, GXTevRegID out_reg);
    void GXSetTevAlphaOp(GXTevStageID stage, GXTevOp op, GXTevBias bias, GXTevScale scale, GXBool clamp, GXTevRegID out_reg);
    void GXSetTevColor(GXTevRegID id, GXColor color);
    void GXSetTevColorS10(GXTevRegID id, GXColorS10 color);
    void GXSetTevKColor(GXTevKColorID id, GXColor color);
    void GXSetTevKColorSel(GXTevStageID stage, GXTevKColorSel sel);
    void GXSetTevKAlphaSel(GXTevStageID stage, GXTevKAlphaSel sel);
    void GXSetTevSwapMode(GXTevStageID stage, GXTevSwapSel ras_sel, GXTevSwapSel tex_sel);
    void GXSetTevSwapModeTable(GXTevSwapSel table, GXTevColorChan red, GXTevColorChan green, GXTevColorChan blue, GXTevColorChan alpha);
    void GXSetTevClampMode();
    void GXSetTevOrder(GXTevStageID stage, GXTexCoordID coord, GXTexMapID map, GXChannelID color);
    void GXSetNumTevStages(u8 nStages);
    void GXSetAlphaCompare(GXCompare comp0, u8 ref0, GXAlphaOp op, GXCompare comp1, u8 ref1);
    void GXSetZTexture(GXZTexOp op, GXTexFmt fmt, u32 bias);
    void GXSetNumIndStages(u8 nIndStages);
    void GXSetIndTexOrder(GXIndTexStageID ind_stage, GXTexCoordID tex_coord, GXTexMapID tex_map);
    void GXSetIndTexCoordScale(GXIndTexStageID ind_stage, GXIndTexScale scale_s, GXIndTexScale scale_t);
    void GXSetIndTexMtx(GXIndTexMtxID mtx_id, f32 offset[2][3], s8 scale_exp);
    void GXSetTevDirect(GXTevStageID tev_stage);
    void GXSetTevIndirect(GXTevStageID tev_stage, GXIndTexStageID ind_stage, GXIndTexFormat format, GXIndTexBiasSel bias_sel, GXIndTexMtxID matrix_sel, GXIndTexWrap wrap_s, GXIndTexWrap wrap_t, GXBool add_prev, GXBool utc_lod, GXIndTexAlphaSel alpha_sel);
    void GXSetTevIndWarp(GXTevStageID tev_stage, GXIndTexStageID ind_stage, u8 signed_offset, u8 replace_mode, GXIndTexMtxID matrix_sel);
    void GXSetTevIndTile(GXTevStageID tev_stage, GXIndTexStageID ind_stage, u16 tilesize_s, u16 tilesize_t, u16 tilespacing_s, u16 tilespacing_t, GXIndTexFormat format, GXIndTexMtxID matrix_sel, GXIndTexBiasSel bias_sel, GXIndTexAlphaSel alpha_sel);
    void GXSetTevIndBumpST(GXTevStageID tev_stage, GXIndTexStageID ind_stage, GXIndTexMtxID matrix_sel);
    void GXSetTevIndBumpXYZ(GXTevStageID tev_stage, GXIndTexStageID ind_stage, GXIndTexMtxID matrix_sel);
    void GXSetTevIndRepeat(GXTevStageID tev_stage);
    void __GXSetIndirectMask(u32 mask);

    void GXInitTexObj(GXTexObj* obj, const void* data, u16 width, u16 height, GXTexFmt format, GXTexWrapMode wrap_s, GXTexWrapMode wrap_t, GXBool mipmap);
    void GXInitTexObjCI(GXTexObj* obj, const void* data, u16 width, u16 height, GXCITexFmt format, GXTexWrapMode wrap_s, GXTexWrapMode wrap_t, GXBool mipmap, u32 tlut);
    void GXInitTexObjLOD(GXTexObj* obj, GXTexFilter min_filt, GXTexFilter mag_filt, f32 min_lod, f32 max_lod, f32 lod_bias, GXBool bias_clamp, GXBool do_edge_lod, GXAnisotropy max_aniso);
    void GXInitTexObjData(GXTexObj* obj, void* image_ptr);
    void GXInitTexObjWrapMode(GXTexObj* obj, GXTexWrapMode s, GXTexWrapMode t);
    void GXInitTexObjTlut(GXTexObj* obj, u32 tlut_name);
    void GXInitTexObjUserData(GXTexObj* obj, void* user_data);
    void* GXGetTexObjUserData(const GXTexObj* obj);
    u16  GXGetTexObjWidth(const GXTexObj* obj);
    u16  GXGetTexObjHeight(const GXTexObj* obj);
    GXTexWrapMode GXGetTexObjWrapS(const GXTexObj* obj);
    GXTexWrapMode GXGetTexObjWrapT(const GXTexObj* obj);
    u32  GXGetTexObjTlut(const GXTexObj* obj);
    GXTexFmt GXGetTexObjFmt(const GXTexObj* obj);
    GXBool GXGetTexObjMipMap(const GXTexObj* obj);
    void GXGetTexObjAll(const GXTexObj* obj, void** image_ptr, u16* width, u16* height, GXTexFmt* format, GXTexWrapMode* wrap_s, GXTexWrapMode* wrap_t, GXBool* mipmap);
    void GXGetTexObjLODAll(const GXTexObj* obj, GXTexFilter* min_filt, GXTexFilter* mag_filt, f32* min_lod, f32* max_lod, f32* lod_bias, GXBool* bias_clamp, GXBool* do_edge_lod, GXAnisotropy* max_aniso);
    void GXInitTexObjFilter(GXTexObj* obj, GXTexFilter min_filt, GXTexFilter mag_filt);
    void GXInitTexObjMaxLOD(GXTexObj* obj, f32 max_lod);
    void GXInitTexObjMinLOD(GXTexObj* obj, f32 min_lod);
    void GXInitTexObjLODBias(GXTexObj* obj, f32 lod_bias);
    void GXInitTexObjBiasClamp(GXTexObj* obj, u8 bias_clamp);
    void GXInitTexObjEdgeLOD(GXTexObj* obj, u8 do_edge_lod);
    void GXInitTexObjMaxAniso(GXTexObj* obj, GXAnisotropy max_aniso);
    void GXLoadTexObj(const GXTexObj* obj, GXTexMapID id);
    void GXLoadTexObjPreLoaded(GXTexObj* obj, GXTexRegion* region, GXTexMapID id);
    void GXInitTlutObj(GXTlutObj* tlut_obj, const void* data, GXTlutFmt fmt, u16 entries);
    void GXLoadTlut(const GXTlutObj* obj, u32 id);
    void GXInitTexCacheRegion(GXTexRegion* region, u8 is_32b_mipmap, u32 tmem_even, GXTexCacheSize size_even, u32 tmem_odd, GXTexCacheSize size_odd);
    void GXInitTexPreLoadRegion(GXTexRegion* region, u32 tmem_even, u32 size_even, u32 tmem_odd, u32 size_odd);
    void GXInitTlutRegion(GXTlutRegion* region, u32 tmem_addr, GXTlutSize tlut_size);
    void GXInvalidateTexRegion(GXTexRegion* region);
    void GXInvalidateTexAll();
    GXTexRegionCallback GXSetTexRegionCallback(GXTexRegionCallback f);
    GXTlutRegionCallback GXSetTlutRegionCallback(GXTlutRegionCallback f);
    void GXPreLoadEntireTexture(GXTexObj* tex_obj, GXTexRegion* region);
    void GXSetTexCoordScaleManually(GXTexCoordID coord, u8 enable, u16 ss, u16 ts);
    void GXSetTexCoordCylWrap(GXTexCoordID coord, u8 s_enable, u8 t_enable);
    void GXSetTexCoordBias(GXTexCoordID coord, u8 s_enable, u8 t_enable);

    void GXBegin(GXPrimitive type, GXVtxFmt vtxfmt, u16 nverts);
    void GXEnd();
    void GXPosition3f32(f32 x, f32 y, f32 z);
    void GXPosition3u8(u8 x, u8 y, u8 z);
    void GXPosition3s8(s8 x, s8 y, s8 z);
    void GXPosition3u16(u16 x, u16 y, u16 z);
    void GXPosition3s16(s16 x, s16 y, s16 z);
    void GXPosition2f32(f32 x, f32 y);
    void GXPosition2u8(u8 x, u8 y);
    void GXPosition2s8(s8 x, s8 y);
    void GXPosition2u16(u16 x, u16 y);
    void GXPosition2s16(s16 x, s16 y);
    void GXPosition1x8(u8 idx);
    void GXPosition1x16(u16 idx);
    void GXNormal3f32(f32 x, f32 y, f32 z);
    void GXNormal3s16(s16 x, s16 y, s16 z);
    void GXNormal3s8(s8 x, s8 y, s8 z);
    void GXNormal1x8(u8 idx);
    void GXNormal1x16(u16 idx);
    void GXColor4u8(u8 r, u8 g, u8 b, u8 a);
    void GXColor1u32(u32 c);
    void GXColor3u8(u8 r, u8 g, u8 b);
    void GXColor1u16(u16 c);
    void GXColor1x8(u8 idx);
    void GXColor1x16(u16 idx);
    void GXTexCoord2f32(f32 s, f32 t);
    void GXTexCoord2s16(s16 s, s16 t);
    void GXTexCoord2u16(u16 s, u16 t);
    void GXTexCoord2s8(s8 s, s8 t);
    void GXTexCoord2u8(u8 s, u8 t);
    void GXTexCoord1f32(f32 s);
    void GXTexCoord1s16(s16 s);
    void GXTexCoord1u16(u16 s);
    void GXTexCoord1s8(s8 s);
    void GXTexCoord1u8(u8 s);
    void GXTexCoord1x8(u8 idx);
    void GXTexCoord1x16(u16 idx);
    void GXMatrixIndex1u8(u8 x);

    void GXSetMisc(GXMiscToken token, u32 val);
    void GXFlush();
    void GXResetWriteGatherPipe();
    void GXAbortFrame();
    void GXSetDrawSync(u16 token);
    u16  GXReadDrawSync();
    void GXSetDrawDone();
    void GXWaitDrawDone();
    void GXDrawDone();
    void GXPixModeSync();
    void GXTexModeSync();
    void __GXAbortWaitPECopyDone();
    GXDrawSyncCallback GXSetDrawSyncCallback(GXDrawSyncCallback cb);
    GXDrawDoneCallback GXSetDrawDoneCallback(GXDrawDoneCallback cb);
    void GXInitFifoBase(GXFifoObj* fifo, void* base, u32 size);
    void GXInitFifoPtrs(GXFifoObj* fifo, void* readPtr, void* writePtr);
    void GXInitFifoLimits(GXFifoObj* fifo, u32 hiWatermark, u32 loWatermark);
    void GXSetCPUFifo(GXFifoObj* fifo);
    void GXSetGPFifo(GXFifoObj* fifo);
    void GXSaveCPUFifo(GXFifoObj* fifo);
    void GXSaveGPFifo(GXFifoObj* fifo);
    void GXGetGPStatus(GXBool* overhi, GXBool* underlow, GXBool* readIdle, GXBool* cmdIdle, GXBool* brkpt);
    void GXGetFifoStatus(GXFifoObj* fifo, GXBool* overhi, GXBool* underflow, u32* fifoCount, GXBool* cpuWrite, GXBool* gpRead, GXBool* fifowrap);
    void GXGetFifoPtrs(GXFifoObj* fifo, void** readPtr, void** writePtr);
    void* GXGetFifoBase(const GXFifoObj* fifo);
    u32  GXGetFifoSize(const GXFifoObj* fifo);
    void GXGetFifoLimits(const GXFifoObj* fifo, u32* hi, u32* lo);
    GXBreakPtCallback GXSetBreakPtCallback(GXBreakPtCallback cb);
    void GXEnableBreakPt(void* break_pt);
    void GXDisableBreakPt();
    OSThread* GXSetCurrentGXThread();
    OSThread* GXGetCurrentGXThread();
    u32  GXGetOverflowCount();
    u32  GXResetOverflowCount();
    volatile void* GXRedirectWriteGatherPipe(void* ptr);
    void GXRestoreWriteGatherPipe();
    void __GXCalculateVLim();

    void GXPeekZ(u16 x, u16 y, u32* z);
    void GXPokeZ(u16 x, u16 y, u32 z);
    void GXSetAlphaReadMode(GXAlphaReadMode mode);
    void GXPokeAlphaMode(GXCompare func, u8 threshold);
    void GXPokeAlphaRead(GXAlphaReadMode mode);
    void GXPokeAlphaUpdate(GXBool update_enable);
    void GXPokeBlendMode(GXBlendMode type, GXBlendFactor src_factor, GXBlendFactor dst_factor, GXLogicOp op);
    void GXPokeColorUpdate(GXBool update_enable);
    void GXPokeDstAlpha(GXBool enable, u8 alpha);
    void GXPokeDither(GXBool dither);
    void GXPokeZMode(GXBool compare_enable, GXCompare func, GXBool update_enable);

    void GXSetGPMetric(GXPerf0 perf0, GXPerf1 perf1);
    void GXReadGPMetric(u32* cnt0, u32* cnt1);
    void GXClearGPMetric();
    u32  GXReadGP0Metric();
    u32  GXReadGP1Metric();
    void GXReadMemMetric(u32* cp_req, u32* tc_req, u32* cpu_rd_req, u32* cpu_wr_req, u32* dsp_req, u32* io_req, u32* vi_req, u32* pe_req, u32* rf_req, u32* fi_req);
    void GXClearMemMetric();
    void GXReadPixMetric(u32* top_pixels_in, u32* top_pixels_out, u32* bot_pixels_in, u32* bot_pixels_out, u32* clr_pixels_in, u32* copy_clks);
    void GXClearPixMetric();
    void GXSetVCacheMetric(GXVCachePerf attr);
    void GXReadVCacheMetric(u32* check, u32* miss, u32* stall);
    void GXClearVCacheMetric();
    void GXInitXfRasMetric();
    void GXReadXfRasMetric(u32* xf_wait_in, u32* xf_wait_out, u32* ras_busy, u32* clocks);
    u32  GXReadClksPerVtx();

    void GXDrawCylinder(u8 numEdges);
    void GXDrawTorus(f32 rc, u8 numc, u8 numt);
    void GXDrawSphere(u8 numMajor, u8 numMinor);
    void GXDrawCube();
    void GXDrawDodeca();
    void GXDrawOctahedron();
    void GXDrawIcosahedron();
    void GXDrawSphere1(u8 depth);
    u32  GXGenNormalTable(u8 depth, f32* table);

private:
    u8 m_copyFilterDisabled = 0;
    u8 m_forceNoDepthWrite = 0;

    struct {
        u16 srcLeft, srcTop, srcWd, srcHt;
        u16 dstWd, dstHt;
        GXTexFmt dstFmt;
    } m_efbCopyParams = {};

    struct {
        GXColor color;
        u32 z;
    } m_copyClearParams = {};

    u8 m_hasNrms = 0;
    u8 m_hasBiNrms = 0;
    GXAttrType m_nrmType = GX_NONE;
    GXAttrType ResolveNrmDesc(GXAttr attr, GXAttrType type);

    s32 m_scissorBoxOffsetX = 0;
    s32 m_scissorBoxOffsetY = 0;
    u32 m_rawScissorLeft = 0;
    u32 m_rawScissorTop = 0;
    u32 m_rawScissorWidth = 0;
    u32 m_rawScissorHeight = 0;
    void ApplyScissor();

    struct ImmState {
        u8* buffer = nullptr;
        u32 capacity = 0;
        u32 currentVertex = 0;
        u32 vertexCount = 0;
        u8 primitive = 0;
        u8 sdlPrim = 0;
        bool inBegin = false;
        bool needsQuadConvert = false;
        bool needsFanConvert = false;
        u32 outVertCount = 0;
        u8 curTexCoordChannel = 0;
        u8 curColorChannel = 0;
        u8 attrsPerVertex = 0;
        u8 attrsSoFar = 0;
        u8 vtxFmt = 0;
        u8 curMatrixIndex = 0;
        f32 texScale[8] = {};
    } m_imm;

    f32 ImmTexScale();
    u8* ImmCurVtx();
    u8 ImmCalcAttrsPerVertex();
    void ImmAttrWritten();
    void ImmFlush();
    void ImmFlushWideLines(u32 srcCount, float widthPx);
    void ImmFlushWidePoints(u32 srcCount, float widthPx);

    gx::State m_state{};
    gx::State m_submitState{};
    GXBool m_nativeEndianArrays = GX_FALSE;
    GXBool m_immutableArrays = GX_FALSE;
    GXBool m_inBegin = GX_FALSE;
    gpu::FrameData* m_gpuFrameData = nullptr;
    u32 m_frameEpoch = 0;
    DrawSubmitCallback m_drawSubmitCb = nullptr;
    GXBool m_item3DDrawMode = GX_FALSE;

public:
    gx::State* State() { return &m_state; }
    gx::State* SubmitState() { return &m_submitState; }
    gpu::FrameData* GPUFrameData() { return m_gpuFrameData; }
    void SetGPUFrameData(gpu::FrameData* frame);
    u32 FrameEpoch() { return m_frameEpoch; }
    void SetDrawSubmitCallback(DrawSubmitCallback cb) { m_drawSubmitCb = cb; }
    bool IsItem3DDrawMode() { return m_item3DDrawMode != GX_FALSE; }
    void SetItem3DDrawMode(GXBool enabled) { m_item3DDrawMode = enabled; }
    void InitState();
};

Device& getDevice();

void setEfbCopyFallback(const void* source, const void* fallback);
const void* getEfbCopyFallbackSource();
const void* getEfbCopyFallback();

} // namespace rainfall::gx
