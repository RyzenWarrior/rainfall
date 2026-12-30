#pragma once

#ifndef RAINFALL_RF_RENDERER_H
#define RAINFALL_RF_RENDERER_H

#include "dolphin/types.h"
#include "rainfall/render/gpu/gpu.h"
#include "rainfall/render/backend.h"
#include "rainfall/window.h"

namespace rainfall {
struct RendererConfig {
    int gameWidth;
    int gameHeight;
    int windowWidth;
    int windowHeight;
    float renderScale;
    rainfall::WindowMode windowMode;
    const char* windowTitle;
    const char* gpuDriver;
    const char* shaderCacheDir;

    backend::Choice backendChoice;

    void (*getClearColor)(float* r, float* g, float* b, float* a);
    void (*onEvent)(void* event);

    void (*onDepthEFBCopy)(void* cmdBuf, void* depthTex, void* destTex,
                           u16 srcX, u16 srcY, u16 srcW, u16 srcH);

    void (*onSwapchainOverlay)(void* cmdBuf, void* swapchainTex, void* sceneTex,
                               int swapchainW, int swapchainH);

    void (*onGLPresentOverlay)(int fbWidth, int fbHeight);

    void (*onDeko3dPresentOverlay)(void* colorTargetView, int fbWidth, int fbHeight);

    rainfall::Window* hostWindow;

    bool mirrorMode;

    void (*onRenderThreadStart)(void* userData);
    void* renderThreadUserData;
};
} // namespace rainfall

namespace rainfall::renderer {

bool init(const RendererConfig* config);
void shutdown();
bool beginFrame();
void endFrame();
bool processEvents();
bool setVSync(bool enabled);
bool setRenderScale(float scale);

void setMirrorMode(bool enabled);

bool isMirrorModeEnabled();

void setBloomBlur(bool enabled);

bool isBloomBlurEnabled();

void setPixelFormatEmulation(bool enabled);

bool isPixelFormatEmulationEnabled();

float readDepth(u16 x, u16 y, bool* hit);

void* getDevice();
void* getQueue();
void* getCommandBuffer();
void* getOffscreenColor();
void* getDepthTexture();
void* getVertexBuffer();
int   getDepthFormat();
int   getColorFormat();

bool requestScreenshot(ScreenshotCallback callback, void* user);
// EFB copy readback (rainfall::render::requestEfbCopyReadback). Backends call deliver.
void setEfbReadbackCallback(ScreenshotCallback callback, void* user);
void deliverEfbReadback(const unsigned char* rgba, int width, int height);

int getRenderWidth();
int getRenderHeight();
int getWindowWidth();
int getWindowHeight();
int getGameWidth();
int getGameHeight();
void getViewport(int* x, int* y, int* w, int* h);
bool isInitialized();
const char* getBackend();

bool depthIsSampleable();
bool hasStencil();

float* getCPUDepthBuffer();
u32 getDepthBufferWidth();
u32 getDepthBufferHeight();

gpu::FrameData* getFrameData();

void getStats(u32* drawCount, u32* preMergeCount, u32* vertexBytes);
void getDebugStats(float* renderFrameMs, float* gameThreadWaitMs,
                             u32* gameThreadWaitCount, float* renderThreadWaitMs);

void setGameAspectRatio(float aspect);

void setClipDepthRemapEnabled(int enabled);
int clipDepthRemapEnabled();

int reversedDepthActive();

void setWindowMode(rainfall::WindowMode mode);
rainfall::WindowMode getWindowMode();

Window& getWindow();

} // namespace rainfall::renderer

#endif
