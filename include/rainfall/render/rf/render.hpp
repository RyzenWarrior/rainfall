#pragma once

namespace rainfall::render {

void setMirrored(bool val);
bool isMirrored();

void setItem3DDrawMode(bool val);
bool isItem3DDrawMode();

void setEfbCopyFallback(const void* dest, const void* fallbackDest);
void setDepthAwareRefraction(bool enabled);
bool isDepthAwareRefractionEnabled();
bool supportsDepthAwareRefraction();
void saveEfbColor();
void restoreEfbColor();
void setForceNoDepthWrite(bool val);

// Second picture (e.g. a handheld's bottom screen). The game draws it into the EFB between
// saveEfbColorAlways() and restoreEfbColorAlways(), copies it out with GXCopyTex(dest), then calls
// requestEfbCopyReadback(dest, ...): once the GPU has drawn that frame the copy is handed to the
// callback as tightly packed RGBA8, top row first. The callback may run on the render thread.
// One readback per frame; a request made while one is still in flight replaces it.
using EfbReadbackCallback = void (*)(const unsigned char* rgba, int width, int height, void* user);
void setEfbReadbackCallback(EfbReadbackCallback callback, void* user);
void requestEfbCopyReadback(const void* dest, unsigned short width, unsigned short height);
// Like saveEfbColor()/restoreEfbColor(), without needing depth-aware refraction.
void saveEfbColorAlways();
void restoreEfbColorAlways();

} // namespace rainfall::render
