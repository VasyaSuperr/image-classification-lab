#include "texture.h"

#include <GLFW/glfw3.h>

#include <cstdint>
#include <vector>

// The Windows opengl32 headers stop at OpenGL 1.1, so constants added later are
// not declared even though the driver supports them.
#ifndef GL_CLAMP_TO_EDGE
#define GL_CLAMP_TO_EDGE 0x812F
#endif

namespace gui {
namespace {

// The core profile has no single- or three-channel formats that behave like the
// old GL_LUMINANCE/GL_RGB defaults, so everything is widened to RGBA on upload.
std::vector<std::uint8_t> ToRgba(const ic::Image& image) {
    const std::size_t pixel_count = static_cast<std::size_t>(image.width) * image.height;
    std::vector<std::uint8_t> rgba(pixel_count * 4, 255);

    for (std::size_t i = 0; i < pixel_count; ++i) {
        const std::uint8_t* src = image.pixels.data() + i * image.channels;
        std::uint8_t* dst = rgba.data() + i * 4;

        switch (image.channels) {
            case 1:
                dst[0] = dst[1] = dst[2] = src[0];
                break;
            case 2:
                dst[0] = dst[1] = dst[2] = src[0];
                dst[3] = src[1];
                break;
            case 3:
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                break;
            default:
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
                break;
        }
    }

    return rgba;
}

}  // namespace

Texture::~Texture() {
    Reset();
}

void Texture::Reset() {
    if (id_ != 0) {
        GLuint id = id_;
        glDeleteTextures(1, &id);
        id_ = 0;
    }
    width_ = 0;
    height_ = 0;
}

void Texture::Upload(const ic::Image& image) {
    Reset();
    if (image.Empty()) {
        return;
    }

    const std::vector<std::uint8_t> rgba = ToRgba(image);

    GLuint id = 0;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, image.width, image.height, 0, GL_RGBA,
                 GL_UNSIGNED_BYTE, rgba.data());

    id_ = id;
    width_ = image.width;
    height_ = image.height;
}

}  // namespace gui
