// Mithril-Wrapper - MG_Impl/Shader.h
// GLSL (desktop Core Profile) -> SPIR-V translation via glslang.
//
// This is the Vulkan/MoltenVK rewrite of the former gl/shader.h. The old
// pipeline was GLSL -> SPIR-V (glslang, OpenGL client) -> MSL (SPIRV-Cross).
// The new pipeline is GLSL -> SPIR-V (glslang, Vulkan 1.2 client) only —
// MoltenVK cross-translates the Vulkan SPIR-V to MSL internally at
// vkCreateShaderModule time, so SPIRV-Cross is no longer needed here.
//
// The preprocessor injects the MG_MITHRIL / MG_MITHRIL_VERSION macros so host
// shaders can branch on the Mithril backend (mirrors MobileGlues' MG_MOBILEGLUES
// injection), and upgrades GLSL versions below 330 (the Vulkan minimum) so
// desktop GLSL 150 shaders like Minecraft's blit_screen compile under the
// Vulkan client.
#ifndef MITHRIL_SHADER_H
#define MITHRIL_SHADER_H

#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>

#include <GL/gl.h>

namespace mithril {

// Translate a desktop GLSL Core Profile source string into Vulkan SPIR-V
// words. Returns true on success. On failure, out_info_log is populated.
// Results are cached by (stage, source hash, attrib bindings hash, flip_y).
//
// attrib_bindings maps attribute names to the location the application
// requested via glBindAttribLocation(). When non-empty, the translator injects
// `layout(location=N)` qualifiers into the GLSL source before compilation so
// that the SPIR-V stage_input locations match the application's vertex
// descriptor layout. Pass nullptr when no explicit bindings are needed (falls
// back to glslang auto-mapping).
//
// flip_y (vertex shaders only): when true, the translator injects a Y-flip
// (gl_Position.y = -gl_Position.y) in addition to the always-applied Z remap
// (gl_Position.z = (z+w)*0.5). The Y-flipped variant is used for draws into
// the default framebuffer (FBO 0, rendered to the on-screen drawable); the
// non-flipped variant is used for draws into user-created FBOs (whose
// textures are sampled by GL shaders using GL Y-up coords). Fragment shaders
// ignore flip_y. Deep reference: MobileGL GetShaderTransformFlags.
//
// surface_rotate (0 / 90 / 180 / 270): the VkSwapchain preTransform.  MobileGL
// applies PositionYFlip for EVERY default-framebuffer draw, then composes a
// rotation on top (ProgramFactory::InsertPositionFixup).  Mithril used to
// disable the flip for quarter turns instead, which leaves the frame mirrored
// once the presentation engine rotates it.  Pass the same transform here so
// identity keeps exactly the old SPIR-V and rotated surfaces get the
// MobileGL-equivalent composite.
bool shader_translate(GLenum gl_stage, const std::string& glsl_source,
                      std::vector<uint32_t>& out_spirv, std::string& out_info_log,
                      const std::unordered_map<std::string, GLuint>* attrib_bindings = nullptr,
                      bool flip_y = false,
                      int surface_rotate = 0);

// Generate a minimal fallback SPIR-V for a shader stage that failed to
// compile. The fallback renders geometry with a solid gray color so that
// draws are NOT skipped (which would leave only the application's clear
// color visible — the "red screen" symptom on Minecraft's loading screen).
//
// Vertex fallback: reads position at location 0, applies Z-remap + optional
// Y-flip (same transform as real shaders), outputs gl_Position.
// Fragment fallback: outputs vec4(0.5, 0.5, 0.5, 1.0) (neutral gray).
// Other stages: returns false (no fallback for compute/geometry/etc).
//
// Deep reference: MobileGL VulkanRenderer fallback shader substitution
// (VulkanRenderer.cpp GetFallbackShader).
bool get_fallback_spirv(GLenum gl_stage, bool flip_y,
                        std::vector<uint32_t>& out_spirv,
                        int surface_rotate = 0);

} // namespace mithril

#endif // MITHRIL_SHADER_H
