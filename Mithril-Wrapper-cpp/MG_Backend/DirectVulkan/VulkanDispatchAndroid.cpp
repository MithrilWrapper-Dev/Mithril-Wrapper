// Mithril-Wrapper - MG_Backend/DirectVulkan/VulkanDispatchAndroid.cpp
// Android-only Vulkan dispatch shim.
//
// Android never links libvulkan directly: linking hard-binds every vk* call to
// whatever driver the platform loader discovers through hw_get_module, and a
// launcher-selected Turnip driver is not in the system search path.
//
// So every vk* symbol used by this codebase is a thin forwarder that lazily
// resolves the real entry point from one library handle. There are exactly two
// cases for that handle:
//
//   * System driver (launcher switch off):
//         dlopen("libvulkan.so") — the stock platform loader.
//
//   * Turnip (launcher switch on, e.g. MITHRIL_TURNIP=1):
//         load_vulkan_with_driver_helper() — ANGLE's driver_helper, ported in
//         AndroidDriverHelper.cpp. It returns a *patched libvulkan.so* loaded
//         inside a dedicated linker namespace with the launcher's
//         liblinkerhook.so wired in, so the loader's own driver lookup resolves
//         to Turnip. WSI (VK_KHR_surface / android_surface / swapchain) stays
//         in the loader and therefore stays available.
//
// Both cases yield a full platform loader. That is the ANGLE model: never open
// the driver directly, never drive a HAL by hand, never own presentation.
// The old direct-HAL handshake, the self-built mithril_vkhook, and the
// offscreen readback present path have all been removed.

#if defined(__ANDROID__)

#include <vulkan/vulkan.h>
#include <vulkan/vulkan_android.h>

#include <dlfcn.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>

// Implemented in AndroidDriverHelper.cpp (ANGLE libvulkan_loader port).
extern "C" void* load_vulkan_with_driver_helper();

namespace {

void* g_handle = nullptr;
PFN_vkGetInstanceProcAddr g_gipa = nullptr;
PFN_vkGetDeviceProcAddr   g_gdpa = nullptr;
VkInstance g_instance = VK_NULL_HANDLE;
VkDevice   g_device   = VK_NULL_HANDLE;
bool       g_ready    = false;
int        g_failures = 0;

void ensure_library() {
    if (g_ready) return;
    g_ready = true;

    const char* turnip = getenv("MITHRIL_TURNIP");
    const char* angle  = getenv("ANGLE_LOAD_VULKAN_WITH_BUILTIN_DRIVER_HELPER");
    const bool wantTurnip =
        (turnip && (turnip[0] == '1' || turnip[0] == 'y' || turnip[0] == 'Y')) ||
        (angle && std::strcmp(angle, "true") == 0);

    if (wantTurnip) {
        // ANGLE's helper: a patched libvulkan.so whose internal driver lookup
        // is redirected to Turnip by the launcher's liblinkerhook.so. WSI is
        // intact, so no offscreen path is needed.
        void* helper = load_vulkan_with_driver_helper();
        if (helper) {
            g_handle = helper;
            fprintf(stderr, "[mithril] vk-dispatch: launcher choice: turnip "
                            "(ANGLE driver_helper, full libvulkan.so with WSI)\n");
        } else {
            fprintf(stderr, "[mithril] vk-dispatch: driver_helper failed, "
                            "falling back to the platform loader\n");
        }
    } else {
        fprintf(stderr, "[mithril] vk-dispatch: launcher choice: system driver\n");
    }

    if (!g_handle) {
        g_handle = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!g_handle) {
            fprintf(stderr, "[mithril] vk-dispatch: dlopen(libvulkan.so) failed: %s\n",
                    dlerror() ? dlerror() : "unknown");
            return;
        }
    }

    // A platform loader exports the global entrypoints directly. Instance and
    // device commands are fetched through vkGetInstanceProcAddr once the
    // instance exists (see note_instance below).
    g_gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_handle, "vkGetInstanceProcAddr");
    fprintf(stderr, "[mithril] vk-dispatch: gipa=%s handle=%p\n",
            g_gipa ? "yes" : "no", g_handle);
}

// Resolve most-specific first: device -> instance -> global -> dlsym.
void* resolve(const char* name) {
    ensure_library();
    if (g_gdpa && g_device) {
        void* p = (void*)g_gdpa(g_device, name);
        if (p) return p;
    }
    // Global commands (vkEnumerateInstanceExtensionProperties,
    // vkEnumerateInstanceVersion, ...) are asked for BEFORE any instance
    // exists; GetInstanceProcAddr(NULL, name) is the documented way to reach
    // them, so do not gate this on g_instance being non-null.
    if (g_gipa) {
        void* p = (void*)g_gipa(g_instance, name);
        if (p) return p;
    }
    if (g_handle) {
        void* p = dlsym(g_handle, name);
        if (p) return p;
    }
    if (g_failures++ < 12) {
        fprintf(stderr, "[mithril] vk-dispatch: unresolved entrypoint %s\n", name);
    }
    return nullptr;
}

void note_instance(VkInstance inst) {
    g_instance = inst;
    if (g_gipa && !g_gdpa) {
        g_gdpa = (PFN_vkGetDeviceProcAddr)g_gipa(inst, "vkGetDeviceProcAddr");
    }
    fprintf(stderr, "[mithril] vk-dispatch: instance created (gipa=%s gdpa=%s)\n",
            g_gipa ? "yes" : "no", g_gdpa ? "yes" : "no");
}

void note_device(VkDevice dev) {
    g_device = dev;
    fprintf(stderr, "[mithril] vk-dispatch: device created\n");
}

void clear_instance() {
    g_instance = VK_NULL_HANDLE;
    g_gdpa = nullptr;
}

void clear_device() {
    g_device = VK_NULL_HANDLE;
}

} // namespace

extern "C" {

VKAPI_ATTR VkResult VKAPI_CALL vkAcquireNextImageKHR(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout, VkSemaphore semaphore, VkFence fence, uint32_t* pImageIndex) {
    static PFN_vkAcquireNextImageKHR fp = nullptr;
    if (!fp) fp = (PFN_vkAcquireNextImageKHR)resolve("vkAcquireNextImageKHR");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, swapchain, timeout, semaphore, fence, pImageIndex);
}
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(VkDevice device, const VkCommandBufferAllocateInfo* pAllocateInfo, VkCommandBuffer* pCommandBuffers) {
    static PFN_vkAllocateCommandBuffers fp = nullptr;
    if (!fp) fp = (PFN_vkAllocateCommandBuffers)resolve("vkAllocateCommandBuffers");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pAllocateInfo, pCommandBuffers);
}
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo* pAllocateInfo, VkDescriptorSet* pDescriptorSets) {
    static PFN_vkAllocateDescriptorSets fp = nullptr;
    if (!fp) fp = (PFN_vkAllocateDescriptorSets)resolve("vkAllocateDescriptorSets");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pAllocateInfo, pDescriptorSets);
}
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* pAllocateInfo, const VkAllocationCallbacks* pAllocator, VkDeviceMemory* pMemory) {
    static PFN_vkAllocateMemory fp = nullptr;
    if (!fp) fp = (PFN_vkAllocateMemory)resolve("vkAllocateMemory");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pAllocateInfo, pAllocator, pMemory);
}
VKAPI_ATTR VkResult VKAPI_CALL vkBeginCommandBuffer(VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo* pBeginInfo) {
    static PFN_vkBeginCommandBuffer fp = nullptr;
    if (!fp) fp = (PFN_vkBeginCommandBuffer)resolve("vkBeginCommandBuffer");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(commandBuffer, pBeginInfo);
}
VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize memoryOffset) {
    static PFN_vkBindBufferMemory fp = nullptr;
    if (!fp) fp = (PFN_vkBindBufferMemory)resolve("vkBindBufferMemory");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, buffer, memory, memoryOffset);
}
VKAPI_ATTR VkResult VKAPI_CALL vkBindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize memoryOffset) {
    static PFN_vkBindImageMemory fp = nullptr;
    if (!fp) fp = (PFN_vkBindImageMemory)resolve("vkBindImageMemory");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, image, memory, memoryOffset);
}
VKAPI_ATTR void VKAPI_CALL vkCmdBeginQuery(VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t query, VkQueryControlFlags flags) {
    static PFN_vkCmdBeginQuery fp = nullptr;
    if (!fp) fp = (PFN_vkCmdBeginQuery)resolve("vkCmdBeginQuery");
    if (!fp) { return; }
    fp(commandBuffer, queryPool, query, flags);
}
VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderPass(VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pRenderPassBegin, VkSubpassContents contents) {
    static PFN_vkCmdBeginRenderPass fp = nullptr;
    if (!fp) fp = (PFN_vkCmdBeginRenderPass)resolve("vkCmdBeginRenderPass");
    if (!fp) { return; }
    fp(commandBuffer, pRenderPassBegin, contents);
}
VKAPI_ATTR void VKAPI_CALL vkCmdBeginRendering(VkCommandBuffer commandBuffer, const VkRenderingInfo* pRenderingInfo) {
    static PFN_vkCmdBeginRendering fp = nullptr;
    if (!fp) fp = (PFN_vkCmdBeginRendering)resolve("vkCmdBeginRendering");
    if (!fp) { return; }
    fp(commandBuffer, pRenderingInfo);
}
VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderingKHR(VkCommandBuffer commandBuffer, const VkRenderingInfo* pRenderingInfo) {
    static PFN_vkCmdBeginRenderingKHR fp = nullptr;
    if (!fp) fp = (PFN_vkCmdBeginRenderingKHR)resolve("vkCmdBeginRenderingKHR");
    if (!fp) { return; }
    fp(commandBuffer, pRenderingInfo);
}
VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout, uint32_t firstSet, uint32_t descriptorSetCount, const VkDescriptorSet* pDescriptorSets, uint32_t dynamicOffsetCount, const uint32_t* pDynamicOffsets) {
    static PFN_vkCmdBindDescriptorSets fp = nullptr;
    if (!fp) fp = (PFN_vkCmdBindDescriptorSets)resolve("vkCmdBindDescriptorSets");
    if (!fp) { return; }
    fp(commandBuffer, pipelineBindPoint, layout, firstSet, descriptorSetCount, pDescriptorSets, dynamicOffsetCount, pDynamicOffsets);
}
VKAPI_ATTR void VKAPI_CALL vkCmdBindIndexBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, VkIndexType indexType) {
    static PFN_vkCmdBindIndexBuffer fp = nullptr;
    if (!fp) fp = (PFN_vkCmdBindIndexBuffer)resolve("vkCmdBindIndexBuffer");
    if (!fp) { return; }
    fp(commandBuffer, buffer, offset, indexType);
}
VKAPI_ATTR void VKAPI_CALL vkCmdBindPipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipeline pipeline) {
    static PFN_vkCmdBindPipeline fp = nullptr;
    if (!fp) fp = (PFN_vkCmdBindPipeline)resolve("vkCmdBindPipeline");
    if (!fp) { return; }
    fp(commandBuffer, pipelineBindPoint, pipeline);
}
VKAPI_ATTR void VKAPI_CALL vkCmdBindVertexBuffers(VkCommandBuffer commandBuffer, uint32_t firstBinding, uint32_t bindingCount, const VkBuffer* pBuffers, const VkDeviceSize* pOffsets) {
    static PFN_vkCmdBindVertexBuffers fp = nullptr;
    if (!fp) fp = (PFN_vkCmdBindVertexBuffers)resolve("vkCmdBindVertexBuffers");
    if (!fp) { return; }
    fp(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
}
VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage(VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout, VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount, const VkImageBlit* pRegions, VkFilter filter) {
    static PFN_vkCmdBlitImage fp = nullptr;
    if (!fp) fp = (PFN_vkCmdBlitImage)resolve("vkCmdBlitImage");
    if (!fp) { return; }
    fp(commandBuffer, srcImage, srcImageLayout, dstImage, dstImageLayout, regionCount, pRegions, filter);
}
VKAPI_ATTR void VKAPI_CALL vkCmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount, const VkClearAttachment* pAttachments, uint32_t rectCount, const VkClearRect* pRects) {
    static PFN_vkCmdClearAttachments fp = nullptr;
    if (!fp) fp = (PFN_vkCmdClearAttachments)resolve("vkCmdClearAttachments");
    if (!fp) { return; }
    fp(commandBuffer, attachmentCount, pAttachments, rectCount, pRects);
}
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkBuffer dstBuffer, uint32_t regionCount, const VkBufferCopy* pRegions) {
    static PFN_vkCmdCopyBuffer fp = nullptr;
    if (!fp) fp = (PFN_vkCmdCopyBuffer)resolve("vkCmdCopyBuffer");
    if (!fp) { return; }
    fp(commandBuffer, srcBuffer, dstBuffer, regionCount, pRegions);
}
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage(VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount, const VkBufferImageCopy* pRegions) {
    static PFN_vkCmdCopyBufferToImage fp = nullptr;
    if (!fp) fp = (PFN_vkCmdCopyBufferToImage)resolve("vkCmdCopyBufferToImage");
    if (!fp) { return; }
    fp(commandBuffer, srcBuffer, dstImage, dstImageLayout, regionCount, pRegions);
}
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage(VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout, VkImage dstImage, VkImageLayout dstImageLayout, uint32_t regionCount, const VkImageCopy* pRegions) {
    static PFN_vkCmdCopyImage fp = nullptr;
    if (!fp) fp = (PFN_vkCmdCopyImage)resolve("vkCmdCopyImage");
    if (!fp) { return; }
    fp(commandBuffer, srcImage, srcImageLayout, dstImage, dstImageLayout, regionCount, pRegions);
}
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer(VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout, VkBuffer dstBuffer, uint32_t regionCount, const VkBufferImageCopy* pRegions) {
    static PFN_vkCmdCopyImageToBuffer fp = nullptr;
    if (!fp) fp = (PFN_vkCmdCopyImageToBuffer)resolve("vkCmdCopyImageToBuffer");
    if (!fp) { return; }
    fp(commandBuffer, srcImage, srcImageLayout, dstBuffer, regionCount, pRegions);
}
VKAPI_ATTR void VKAPI_CALL vkCmdDispatch(VkCommandBuffer commandBuffer, uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) {
    static PFN_vkCmdDispatch fp = nullptr;
    if (!fp) fp = (PFN_vkCmdDispatch)resolve("vkCmdDispatch");
    if (!fp) { return; }
    fp(commandBuffer, groupCountX, groupCountY, groupCountZ);
}
VKAPI_ATTR void VKAPI_CALL vkCmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset) {
    static PFN_vkCmdDispatchIndirect fp = nullptr;
    if (!fp) fp = (PFN_vkCmdDispatchIndirect)resolve("vkCmdDispatchIndirect");
    if (!fp) { return; }
    fp(commandBuffer, buffer, offset);
}
VKAPI_ATTR void VKAPI_CALL vkCmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) {
    static PFN_vkCmdDraw fp = nullptr;
    if (!fp) fp = (PFN_vkCmdDraw)resolve("vkCmdDraw");
    if (!fp) { return; }
    fp(commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
}
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    static PFN_vkCmdDrawIndexed fp = nullptr;
    if (!fp) fp = (PFN_vkCmdDrawIndexed)resolve("vkCmdDrawIndexed");
    if (!fp) { return; }
    fp(commandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
}
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    static PFN_vkCmdDrawIndexedIndirect fp = nullptr;
    if (!fp) fp = (PFN_vkCmdDrawIndexedIndirect)resolve("vkCmdDrawIndexedIndirect");
    if (!fp) { return; }
    fp(commandBuffer, buffer, offset, drawCount, stride);
}
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirectCount(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride) {
    static PFN_vkCmdDrawIndexedIndirectCount fp = nullptr;
    if (!fp) fp = (PFN_vkCmdDrawIndexedIndirectCount)resolve("vkCmdDrawIndexedIndirectCount");
    if (!fp) { return; }
    fp(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirectCountKHR(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride) {
    static PFN_vkCmdDrawIndexedIndirectCountKHR fp = nullptr;
    if (!fp) fp = (PFN_vkCmdDrawIndexedIndirectCountKHR)resolve("vkCmdDrawIndexedIndirectCountKHR");
    if (!fp) { return; }
    fp(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    static PFN_vkCmdDrawIndirect fp = nullptr;
    if (!fp) fp = (PFN_vkCmdDrawIndirect)resolve("vkCmdDrawIndirect");
    if (!fp) { return; }
    fp(commandBuffer, buffer, offset, drawCount, stride);
}
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirectCount(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride) {
    static PFN_vkCmdDrawIndirectCount fp = nullptr;
    if (!fp) fp = (PFN_vkCmdDrawIndirectCount)resolve("vkCmdDrawIndirectCount");
    if (!fp) { return; }
    fp(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirectCountKHR(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride) {
    static PFN_vkCmdDrawIndirectCountKHR fp = nullptr;
    if (!fp) fp = (PFN_vkCmdDrawIndirectCountKHR)resolve("vkCmdDrawIndirectCountKHR");
    if (!fp) { return; }
    fp(commandBuffer, buffer, offset, countBuffer, countBufferOffset, maxDrawCount, stride);
}
VKAPI_ATTR void VKAPI_CALL vkCmdEndQuery(VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t query) {
    static PFN_vkCmdEndQuery fp = nullptr;
    if (!fp) fp = (PFN_vkCmdEndQuery)resolve("vkCmdEndQuery");
    if (!fp) { return; }
    fp(commandBuffer, queryPool, query);
}
VKAPI_ATTR void VKAPI_CALL vkCmdEndRenderPass(VkCommandBuffer commandBuffer) {
    static PFN_vkCmdEndRenderPass fp = nullptr;
    if (!fp) fp = (PFN_vkCmdEndRenderPass)resolve("vkCmdEndRenderPass");
    if (!fp) { return; }
    fp(commandBuffer);
}
VKAPI_ATTR void VKAPI_CALL vkCmdEndRendering(VkCommandBuffer commandBuffer) {
    static PFN_vkCmdEndRendering fp = nullptr;
    if (!fp) fp = (PFN_vkCmdEndRendering)resolve("vkCmdEndRendering");
    if (!fp) { return; }
    fp(commandBuffer);
}
VKAPI_ATTR void VKAPI_CALL vkCmdEndRenderingKHR(VkCommandBuffer commandBuffer) {
    static PFN_vkCmdEndRenderingKHR fp = nullptr;
    if (!fp) fp = (PFN_vkCmdEndRenderingKHR)resolve("vkCmdEndRenderingKHR");
    if (!fp) { return; }
    fp(commandBuffer);
}
VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask, VkPipelineStageFlags dstStageMask, VkDependencyFlags dependencyFlags, uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers, uint32_t bufferMemoryBarrierCount, const VkBufferMemoryBarrier* pBufferMemoryBarriers, uint32_t imageMemoryBarrierCount, const VkImageMemoryBarrier* pImageMemoryBarriers) {
    static PFN_vkCmdPipelineBarrier fp = nullptr;
    if (!fp) fp = (PFN_vkCmdPipelineBarrier)resolve("vkCmdPipelineBarrier");
    if (!fp) { return; }
    fp(commandBuffer, srcStageMask, dstStageMask, dependencyFlags, memoryBarrierCount, pMemoryBarriers, bufferMemoryBarrierCount, pBufferMemoryBarriers, imageMemoryBarrierCount, pImageMemoryBarriers);
}
VKAPI_ATTR void VKAPI_CALL vkCmdPushConstants(VkCommandBuffer commandBuffer, VkPipelineLayout layout, VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size, const void* pValues) {
    static PFN_vkCmdPushConstants fp = nullptr;
    if (!fp) fp = (PFN_vkCmdPushConstants)resolve("vkCmdPushConstants");
    if (!fp) { return; }
    fp(commandBuffer, layout, stageFlags, offset, size, pValues);
}
VKAPI_ATTR void VKAPI_CALL vkCmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount) {
    static PFN_vkCmdResetQueryPool fp = nullptr;
    if (!fp) fp = (PFN_vkCmdResetQueryPool)resolve("vkCmdResetQueryPool");
    if (!fp) { return; }
    fp(commandBuffer, queryPool, firstQuery, queryCount);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetBlendConstants(VkCommandBuffer commandBuffer, const float blendConstants[4]) {
    static PFN_vkCmdSetBlendConstants fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetBlendConstants)resolve("vkCmdSetBlendConstants");
    if (!fp) { return; }
    fp(commandBuffer, blendConstants);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetCullMode(VkCommandBuffer commandBuffer, VkCullModeFlags cullMode) {
    static PFN_vkCmdSetCullMode fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetCullMode)resolve("vkCmdSetCullMode");
    if (!fp) { return; }
    fp(commandBuffer, cullMode);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetCullModeEXT(VkCommandBuffer commandBuffer, VkCullModeFlags cullMode) {
    static PFN_vkCmdSetCullModeEXT fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetCullModeEXT)resolve("vkCmdSetCullModeEXT");
    if (!fp) { return; }
    fp(commandBuffer, cullMode);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthBias(VkCommandBuffer commandBuffer, float depthBiasConstantFactor, float depthBiasClamp, float depthBiasSlopeFactor) {
    static PFN_vkCmdSetDepthBias fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetDepthBias)resolve("vkCmdSetDepthBias");
    if (!fp) { return; }
    fp(commandBuffer, depthBiasConstantFactor, depthBiasClamp, depthBiasSlopeFactor);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthCompareOp(VkCommandBuffer commandBuffer, VkCompareOp depthCompareOp) {
    static PFN_vkCmdSetDepthCompareOp fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetDepthCompareOp)resolve("vkCmdSetDepthCompareOp");
    if (!fp) { return; }
    fp(commandBuffer, depthCompareOp);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthCompareOpEXT(VkCommandBuffer commandBuffer, VkCompareOp depthCompareOp) {
    static PFN_vkCmdSetDepthCompareOpEXT fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetDepthCompareOpEXT)resolve("vkCmdSetDepthCompareOpEXT");
    if (!fp) { return; }
    fp(commandBuffer, depthCompareOp);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthTestEnable(VkCommandBuffer commandBuffer, VkBool32 depthTestEnable) {
    static PFN_vkCmdSetDepthTestEnable fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetDepthTestEnable)resolve("vkCmdSetDepthTestEnable");
    if (!fp) { return; }
    fp(commandBuffer, depthTestEnable);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthTestEnableEXT(VkCommandBuffer commandBuffer, VkBool32 depthTestEnable) {
    static PFN_vkCmdSetDepthTestEnableEXT fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetDepthTestEnableEXT)resolve("vkCmdSetDepthTestEnableEXT");
    if (!fp) { return; }
    fp(commandBuffer, depthTestEnable);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthWriteEnable(VkCommandBuffer commandBuffer, VkBool32 depthWriteEnable) {
    static PFN_vkCmdSetDepthWriteEnable fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetDepthWriteEnable)resolve("vkCmdSetDepthWriteEnable");
    if (!fp) { return; }
    fp(commandBuffer, depthWriteEnable);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthWriteEnableEXT(VkCommandBuffer commandBuffer, VkBool32 depthWriteEnable) {
    static PFN_vkCmdSetDepthWriteEnableEXT fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetDepthWriteEnableEXT)resolve("vkCmdSetDepthWriteEnableEXT");
    if (!fp) { return; }
    fp(commandBuffer, depthWriteEnable);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetFrontFace(VkCommandBuffer commandBuffer, VkFrontFace frontFace) {
    static PFN_vkCmdSetFrontFace fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetFrontFace)resolve("vkCmdSetFrontFace");
    if (!fp) { return; }
    fp(commandBuffer, frontFace);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetFrontFaceEXT(VkCommandBuffer commandBuffer, VkFrontFace frontFace) {
    static PFN_vkCmdSetFrontFaceEXT fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetFrontFaceEXT)resolve("vkCmdSetFrontFaceEXT");
    if (!fp) { return; }
    fp(commandBuffer, frontFace);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetScissor(VkCommandBuffer commandBuffer, uint32_t firstScissor, uint32_t scissorCount, const VkRect2D* pScissors) {
    static PFN_vkCmdSetScissor fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetScissor)resolve("vkCmdSetScissor");
    if (!fp) { return; }
    fp(commandBuffer, firstScissor, scissorCount, pScissors);
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetViewport(VkCommandBuffer commandBuffer, uint32_t firstViewport, uint32_t viewportCount, const VkViewport* pViewports) {
    static PFN_vkCmdSetViewport fp = nullptr;
    if (!fp) fp = (PFN_vkCmdSetViewport)resolve("vkCmdSetViewport");
    if (!fp) { return; }
    fp(commandBuffer, firstViewport, viewportCount, pViewports);
}
VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp(VkCommandBuffer commandBuffer, VkPipelineStageFlagBits pipelineStage, VkQueryPool queryPool, uint32_t query) {
    static PFN_vkCmdWriteTimestamp fp = nullptr;
    if (!fp) fp = (PFN_vkCmdWriteTimestamp)resolve("vkCmdWriteTimestamp");
    if (!fp) { return; }
    fp(commandBuffer, pipelineStage, queryPool, query);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateAndroidSurfaceKHR(VkInstance instance, const VkAndroidSurfaceCreateInfoKHR* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkSurfaceKHR* pSurface) {
    static PFN_vkCreateAndroidSurfaceKHR fp = nullptr;
    if (!fp) fp = (PFN_vkCreateAndroidSurfaceKHR)resolve("vkCreateAndroidSurfaceKHR");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(instance, pCreateInfo, pAllocator, pSurface);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateBuffer(VkDevice device, const VkBufferCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkBuffer* pBuffer) {
    static PFN_vkCreateBuffer fp = nullptr;
    if (!fp) fp = (PFN_vkCreateBuffer)resolve("vkCreateBuffer");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pBuffer);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateCommandPool(VkDevice device, const VkCommandPoolCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkCommandPool* pCommandPool) {
    static PFN_vkCreateCommandPool fp = nullptr;
    if (!fp) fp = (PFN_vkCreateCommandPool)resolve("vkCreateCommandPool");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pCommandPool);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateComputePipelines(VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount, const VkComputePipelineCreateInfo* pCreateInfos, const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines) {
    static PFN_vkCreateComputePipelines fp = nullptr;
    if (!fp) fp = (PFN_vkCreateComputePipelines)resolve("vkCreateComputePipelines");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDebugUtilsMessengerEXT(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkDebugUtilsMessengerEXT* pMessenger) {
    static PFN_vkCreateDebugUtilsMessengerEXT fp = nullptr;
    if (!fp) fp = (PFN_vkCreateDebugUtilsMessengerEXT)resolve("vkCreateDebugUtilsMessengerEXT");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(instance, pCreateInfo, pAllocator, pMessenger);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorPool(VkDevice device, const VkDescriptorPoolCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkDescriptorPool* pDescriptorPool) {
    static PFN_vkCreateDescriptorPool fp = nullptr;
    if (!fp) fp = (PFN_vkCreateDescriptorPool)resolve("vkCreateDescriptorPool");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pDescriptorPool);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorSetLayout(VkDevice device, const VkDescriptorSetLayoutCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkDescriptorSetLayout* pSetLayout) {
    static PFN_vkCreateDescriptorSetLayout fp = nullptr;
    if (!fp) fp = (PFN_vkCreateDescriptorSetLayout)resolve("vkCreateDescriptorSetLayout");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pSetLayout);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkDevice* pDevice) {
    static PFN_vkCreateDevice fp = nullptr;
    if (!fp) fp = (PFN_vkCreateDevice)resolve("vkCreateDevice");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    VkResult r = fp(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (r == VK_SUCCESS && pDevice && *pDevice) note_device(*pDevice);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateFence(VkDevice device, const VkFenceCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkFence* pFence) {
    static PFN_vkCreateFence fp = nullptr;
    if (!fp) fp = (PFN_vkCreateFence)resolve("vkCreateFence");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pFence);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkFramebuffer* pFramebuffer) {
    static PFN_vkCreateFramebuffer fp = nullptr;
    if (!fp) fp = (PFN_vkCreateFramebuffer)resolve("vkCreateFramebuffer");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pFramebuffer);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateGraphicsPipelines(VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount, const VkGraphicsPipelineCreateInfo* pCreateInfos, const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines) {
    static PFN_vkCreateGraphicsPipelines fp = nullptr;
    if (!fp) fp = (PFN_vkCreateGraphicsPipelines)resolve("vkCreateGraphicsPipelines");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateImage(VkDevice device, const VkImageCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkImage* pImage) {
    static PFN_vkCreateImage fp = nullptr;
    if (!fp) fp = (PFN_vkCreateImage)resolve("vkCreateImage");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pImage);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateImageView(VkDevice device, const VkImageViewCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkImageView* pView) {
    static PFN_vkCreateImageView fp = nullptr;
    if (!fp) fp = (PFN_vkCreateImageView)resolve("vkCreateImageView");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pView);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(const VkInstanceCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkInstance* pInstance) {
    static PFN_vkCreateInstance fp = nullptr;
    if (!fp) fp = (PFN_vkCreateInstance)resolve("vkCreateInstance");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    VkResult r = fp(pCreateInfo, pAllocator, pInstance);
    if (r == VK_SUCCESS && pInstance && *pInstance) note_instance(*pInstance);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineCache(VkDevice device, const VkPipelineCacheCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkPipelineCache* pPipelineCache) {
    static PFN_vkCreatePipelineCache fp = nullptr;
    if (!fp) fp = (PFN_vkCreatePipelineCache)resolve("vkCreatePipelineCache");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pPipelineCache);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineLayout(VkDevice device, const VkPipelineLayoutCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkPipelineLayout* pPipelineLayout) {
    static PFN_vkCreatePipelineLayout fp = nullptr;
    if (!fp) fp = (PFN_vkCreatePipelineLayout)resolve("vkCreatePipelineLayout");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pPipelineLayout);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateQueryPool(VkDevice device, const VkQueryPoolCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkQueryPool* pQueryPool) {
    static PFN_vkCreateQueryPool fp = nullptr;
    if (!fp) fp = (PFN_vkCreateQueryPool)resolve("vkCreateQueryPool");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pQueryPool);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass(VkDevice device, const VkRenderPassCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    static PFN_vkCreateRenderPass fp = nullptr;
    if (!fp) fp = (PFN_vkCreateRenderPass)resolve("vkCreateRenderPass");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pRenderPass);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSampler(VkDevice device, const VkSamplerCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkSampler* pSampler) {
    static PFN_vkCreateSampler fp = nullptr;
    if (!fp) fp = (PFN_vkCreateSampler)resolve("vkCreateSampler");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pSampler);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSemaphore(VkDevice device, const VkSemaphoreCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkSemaphore* pSemaphore) {
    static PFN_vkCreateSemaphore fp = nullptr;
    if (!fp) fp = (PFN_vkCreateSemaphore)resolve("vkCreateSemaphore");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pSemaphore);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkShaderModule* pShaderModule) {
    static PFN_vkCreateShaderModule fp = nullptr;
    if (!fp) fp = (PFN_vkCreateShaderModule)resolve("vkCreateShaderModule");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pShaderModule);
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain) {
    static PFN_vkCreateSwapchainKHR fp = nullptr;
    if (!fp) fp = (PFN_vkCreateSwapchainKHR)resolve("vkCreateSwapchainKHR");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, pCreateInfo, pAllocator, pSwapchain);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyBuffer fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyBuffer)resolve("vkDestroyBuffer");
    if (!fp) { return; }
    fp(device, buffer, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyCommandPool(VkDevice device, VkCommandPool commandPool, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyCommandPool fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyCommandPool)resolve("vkDestroyCommandPool");
    if (!fp) { return; }
    fp(device, commandPool, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyDescriptorPool fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyDescriptorPool)resolve("vkDestroyDescriptorPool");
    if (!fp) { return; }
    fp(device, descriptorPool, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout descriptorSetLayout, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyDescriptorSetLayout fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyDescriptorSetLayout)resolve("vkDestroyDescriptorSetLayout");
    if (!fp) { return; }
    fp(device, descriptorSetLayout, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyDevice fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyDevice)resolve("vkDestroyDevice");
    clear_device();
    if (!fp) { return; }
    fp(device, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyFence(VkDevice device, VkFence fence, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyFence fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyFence)resolve("vkDestroyFence");
    if (!fp) { return; }
    fp(device, fence, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyFramebuffer(VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyFramebuffer fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyFramebuffer)resolve("vkDestroyFramebuffer");
    if (!fp) { return; }
    fp(device, framebuffer, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyImage fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyImage)resolve("vkDestroyImage");
    if (!fp) { return; }
    fp(device, image, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyRenderPass(VkDevice device, VkRenderPass renderPass, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyRenderPass fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyRenderPass)resolve("vkDestroyRenderPass");
    if (!fp) { return; }
    fp(device, renderPass, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyImageView(VkDevice device, VkImageView imageView, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyImageView fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyImageView)resolve("vkDestroyImageView");
    if (!fp) { return; }
    fp(device, imageView, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyInstance fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyInstance)resolve("vkDestroyInstance");
    clear_instance();
    if (!fp) { return; }
    fp(instance, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyPipeline(VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyPipeline fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyPipeline)resolve("vkDestroyPipeline");
    if (!fp) { return; }
    fp(device, pipeline, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineCache(VkDevice device, VkPipelineCache pipelineCache, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyPipelineCache fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyPipelineCache)resolve("vkDestroyPipelineCache");
    if (!fp) { return; }
    fp(device, pipelineCache, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineLayout(VkDevice device, VkPipelineLayout pipelineLayout, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyPipelineLayout fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyPipelineLayout)resolve("vkDestroyPipelineLayout");
    if (!fp) { return; }
    fp(device, pipelineLayout, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyQueryPool(VkDevice device, VkQueryPool queryPool, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyQueryPool fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyQueryPool)resolve("vkDestroyQueryPool");
    if (!fp) { return; }
    fp(device, queryPool, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroySampler(VkDevice device, VkSampler sampler, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroySampler fp = nullptr;
    if (!fp) fp = (PFN_vkDestroySampler)resolve("vkDestroySampler");
    if (!fp) { return; }
    fp(device, sampler, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroySemaphore(VkDevice device, VkSemaphore semaphore, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroySemaphore fp = nullptr;
    if (!fp) fp = (PFN_vkDestroySemaphore)resolve("vkDestroySemaphore");
    if (!fp) { return; }
    fp(device, semaphore, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroyShaderModule(VkDevice device, VkShaderModule shaderModule, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroyShaderModule fp = nullptr;
    if (!fp) fp = (PFN_vkDestroyShaderModule)resolve("vkDestroyShaderModule");
    if (!fp) { return; }
    fp(device, shaderModule, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroySurfaceKHR(VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroySurfaceKHR fp = nullptr;
    if (!fp) fp = (PFN_vkDestroySurfaceKHR)resolve("vkDestroySurfaceKHR");
    if (!fp) { return; }
    fp(instance, surface, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkDestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkDestroySwapchainKHR fp = nullptr;
    if (!fp) fp = (PFN_vkDestroySwapchainKHR)resolve("vkDestroySwapchainKHR");
    if (!fp) { return; }
    fp(device, swapchain, pAllocator);
}
VKAPI_ATTR VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice device) {
    static PFN_vkDeviceWaitIdle fp = nullptr;
    if (!fp) fp = (PFN_vkDeviceWaitIdle)resolve("vkDeviceWaitIdle");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device);
}
VKAPI_ATTR VkResult VKAPI_CALL vkEndCommandBuffer(VkCommandBuffer commandBuffer) {
    static PFN_vkEndCommandBuffer fp = nullptr;
    if (!fp) fp = (PFN_vkEndCommandBuffer)resolve("vkEndCommandBuffer");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(commandBuffer);
}
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(VkPhysicalDevice physicalDevice, const char* pLayerName, uint32_t* pPropertyCount, VkExtensionProperties* pProperties) {
    static PFN_vkEnumerateDeviceExtensionProperties fp = nullptr;
    if (!fp) fp = (PFN_vkEnumerateDeviceExtensionProperties)resolve("vkEnumerateDeviceExtensionProperties");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(physicalDevice, pLayerName, pPropertyCount, pProperties);
}
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(const char* pLayerName, uint32_t* pPropertyCount, VkExtensionProperties* pProperties) {
    static PFN_vkEnumerateInstanceExtensionProperties fp = nullptr;
    if (!fp) fp = (PFN_vkEnumerateInstanceExtensionProperties)resolve("vkEnumerateInstanceExtensionProperties");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(pLayerName, pPropertyCount, pProperties);
}
VKAPI_ATTR VkResult VKAPI_CALL vkEnumeratePhysicalDevices(VkInstance instance, uint32_t* pPhysicalDeviceCount, VkPhysicalDevice* pPhysicalDevices) {
    static PFN_vkEnumeratePhysicalDevices fp = nullptr;
    if (!fp) fp = (PFN_vkEnumeratePhysicalDevices)resolve("vkEnumeratePhysicalDevices");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(instance, pPhysicalDeviceCount, pPhysicalDevices);
}
VKAPI_ATTR void VKAPI_CALL vkFreeCommandBuffers(VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount, const VkCommandBuffer* pCommandBuffers) {
    static PFN_vkFreeCommandBuffers fp = nullptr;
    if (!fp) fp = (PFN_vkFreeCommandBuffers)resolve("vkFreeCommandBuffers");
    if (!fp) { return; }
    fp(device, commandPool, commandBufferCount, pCommandBuffers);
}
VKAPI_ATTR VkResult VKAPI_CALL vkFreeDescriptorSets(VkDevice device, VkDescriptorPool descriptorPool, uint32_t descriptorSetCount, const VkDescriptorSet* pDescriptorSets) {
    static PFN_vkFreeDescriptorSets fp = nullptr;
    if (!fp) fp = (PFN_vkFreeDescriptorSets)resolve("vkFreeDescriptorSets");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, descriptorPool, descriptorSetCount, pDescriptorSets);
}
VKAPI_ATTR void VKAPI_CALL vkFreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* pAllocator) {
    static PFN_vkFreeMemory fp = nullptr;
    if (!fp) fp = (PFN_vkFreeMemory)resolve("vkFreeMemory");
    if (!fp) { return; }
    fp(device, memory, pAllocator);
}
VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements(VkDevice device, VkBuffer buffer, VkMemoryRequirements* pMemoryRequirements) {
    static PFN_vkGetBufferMemoryRequirements fp = nullptr;
    if (!fp) fp = (PFN_vkGetBufferMemoryRequirements)resolve("vkGetBufferMemoryRequirements");
    if (!fp) { return; }
    fp(device, buffer, pMemoryRequirements);
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    static PFN_vkGetDeviceProcAddr fp = nullptr;
    if (!fp) fp = (PFN_vkGetDeviceProcAddr)resolve("vkGetDeviceProcAddr");
    if (!fp) { return (PFN_vkVoidFunction)0; }
    return fp(device, pName);
}
VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue) {
    static PFN_vkGetDeviceQueue fp = nullptr;
    if (!fp) fp = (PFN_vkGetDeviceQueue)resolve("vkGetDeviceQueue");
    if (!fp) { return; }
    fp(device, queueFamilyIndex, queueIndex, pQueue);
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetFenceStatus(VkDevice device, VkFence fence) {
    static PFN_vkGetFenceStatus fp = nullptr;
    if (!fp) fp = (PFN_vkGetFenceStatus)resolve("vkGetFenceStatus");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, fence);
}
VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements(VkDevice device, VkImage image, VkMemoryRequirements* pMemoryRequirements) {
    static PFN_vkGetImageMemoryRequirements fp = nullptr;
    if (!fp) fp = (PFN_vkGetImageMemoryRequirements)resolve("vkGetImageMemoryRequirements");
    if (!fp) { return; }
    fp(device, image, pMemoryRequirements);
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    static PFN_vkGetInstanceProcAddr fp = nullptr;
    if (!fp) fp = (PFN_vkGetInstanceProcAddr)resolve("vkGetInstanceProcAddr");
    if (!fp) { return (PFN_vkVoidFunction)0; }
    return fp(instance, pName);
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures(VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures* pFeatures) {
    static PFN_vkGetPhysicalDeviceFeatures fp = nullptr;
    if (!fp) fp = (PFN_vkGetPhysicalDeviceFeatures)resolve("vkGetPhysicalDeviceFeatures");
    if (!fp) { return; }
    fp(physicalDevice, pFeatures);
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    static PFN_vkGetPhysicalDeviceFeatures2 fp = nullptr;
    if (!fp) fp = (PFN_vkGetPhysicalDeviceFeatures2)resolve("vkGetPhysicalDeviceFeatures2");
    if (!fp) { return; }
    fp(physicalDevice, pFeatures);
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties(VkPhysicalDevice physicalDevice, VkFormat format, VkFormatProperties* pFormatProperties) {
    static PFN_vkGetPhysicalDeviceFormatProperties fp = nullptr;
    if (!fp) fp = (PFN_vkGetPhysicalDeviceFormatProperties)resolve("vkGetPhysicalDeviceFormatProperties");
    if (!fp) { return; }
    fp(physicalDevice, format, pFormatProperties);
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties* pMemoryProperties) {
    static PFN_vkGetPhysicalDeviceMemoryProperties fp = nullptr;
    if (!fp) fp = (PFN_vkGetPhysicalDeviceMemoryProperties)resolve("vkGetPhysicalDeviceMemoryProperties");
    if (!fp) { return; }
    fp(physicalDevice, pMemoryProperties);
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties(VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties* pProperties) {
    static PFN_vkGetPhysicalDeviceProperties fp = nullptr;
    if (!fp) fp = (PFN_vkGetPhysicalDeviceProperties)resolve("vkGetPhysicalDeviceProperties");
    if (!fp) { return; }
    fp(physicalDevice, pProperties);
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice physicalDevice, uint32_t* pQueueFamilyPropertyCount, VkQueueFamilyProperties* pQueueFamilyProperties) {
    static PFN_vkGetPhysicalDeviceQueueFamilyProperties fp = nullptr;
    if (!fp) fp = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)resolve("vkGetPhysicalDeviceQueueFamilyProperties");
    if (!fp) { return; }
    fp(physicalDevice, pQueueFamilyPropertyCount, pQueueFamilyProperties);
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice physicalDevice, VkSurfaceKHR surface, VkSurfaceCapabilitiesKHR* pSurfaceCapabilities) {
    static PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR fp = nullptr;
    if (!fp) fp = (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)resolve("vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(physicalDevice, surface, pSurfaceCapabilities);
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice physicalDevice, VkSurfaceKHR surface, uint32_t* pSurfaceFormatCount, VkSurfaceFormatKHR* pSurfaceFormats) {
    static PFN_vkGetPhysicalDeviceSurfaceFormatsKHR fp = nullptr;
    if (!fp) fp = (PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)resolve("vkGetPhysicalDeviceSurfaceFormatsKHR");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(physicalDevice, surface, pSurfaceFormatCount, pSurfaceFormats);
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice physicalDevice, VkSurfaceKHR surface, uint32_t* pPresentModeCount, VkPresentModeKHR* pPresentModes) {
    static PFN_vkGetPhysicalDeviceSurfacePresentModesKHR fp = nullptr;
    if (!fp) fp = (PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)resolve("vkGetPhysicalDeviceSurfacePresentModesKHR");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(physicalDevice, surface, pPresentModeCount, pPresentModes);
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetQueryPoolResults(VkDevice device, VkQueryPool queryPool, uint32_t firstQuery, uint32_t queryCount, size_t dataSize, void* pData, VkDeviceSize stride, VkQueryResultFlags flags) {
    static PFN_vkGetQueryPoolResults fp = nullptr;
    if (!fp) fp = (PFN_vkGetQueryPoolResults)resolve("vkGetQueryPoolResults");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, queryPool, firstQuery, queryCount, dataSize, pData, stride, flags);
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain, uint32_t* pSwapchainImageCount, VkImage* pSwapchainImages) {
    static PFN_vkGetSwapchainImagesKHR fp = nullptr;
    if (!fp) fp = (PFN_vkGetSwapchainImagesKHR)resolve("vkGetSwapchainImagesKHR");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, swapchain, pSwapchainImageCount, pSwapchainImages);
}
VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags, void** ppData) {
    static PFN_vkMapMemory fp = nullptr;
    if (!fp) fp = (PFN_vkMapMemory)resolve("vkMapMemory");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, memory, offset, size, flags, ppData);
}
VKAPI_ATTR VkResult VKAPI_CALL vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    static PFN_vkQueuePresentKHR fp = nullptr;
    if (!fp) fp = (PFN_vkQueuePresentKHR)resolve("vkQueuePresentKHR");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(queue, pPresentInfo);
}
VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence) {
    static PFN_vkQueueSubmit fp = nullptr;
    if (!fp) fp = (PFN_vkQueueSubmit)resolve("vkQueueSubmit");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(queue, submitCount, pSubmits, fence);
}
VKAPI_ATTR VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue queue) {
    static PFN_vkQueueWaitIdle fp = nullptr;
    if (!fp) fp = (PFN_vkQueueWaitIdle)resolve("vkQueueWaitIdle");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(queue);
}
VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandBuffer(VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags) {
    static PFN_vkResetCommandBuffer fp = nullptr;
    if (!fp) fp = (PFN_vkResetCommandBuffer)resolve("vkResetCommandBuffer");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(commandBuffer, flags);
}
VKAPI_ATTR VkResult VKAPI_CALL vkResetDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool, VkDescriptorPoolResetFlags flags) {
    static PFN_vkResetDescriptorPool fp = nullptr;
    if (!fp) fp = (PFN_vkResetDescriptorPool)resolve("vkResetDescriptorPool");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, descriptorPool, flags);
}
VKAPI_ATTR VkResult VKAPI_CALL vkResetFences(VkDevice device, uint32_t fenceCount, const VkFence* pFences) {
    static PFN_vkResetFences fp = nullptr;
    if (!fp) fp = (PFN_vkResetFences)resolve("vkResetFences");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, fenceCount, pFences);
}
VKAPI_ATTR void VKAPI_CALL vkUnmapMemory(VkDevice device, VkDeviceMemory memory) {
    static PFN_vkUnmapMemory fp = nullptr;
    if (!fp) fp = (PFN_vkUnmapMemory)resolve("vkUnmapMemory");
    if (!fp) { return; }
    fp(device, memory);
}
VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount, const VkWriteDescriptorSet* pDescriptorWrites, uint32_t descriptorCopyCount, const VkCopyDescriptorSet* pDescriptorCopies) {
    static PFN_vkUpdateDescriptorSets fp = nullptr;
    if (!fp) fp = (PFN_vkUpdateDescriptorSets)resolve("vkUpdateDescriptorSets");
    if (!fp) { return; }
    fp(device, descriptorWriteCount, pDescriptorWrites, descriptorCopyCount, pDescriptorCopies);
}
VKAPI_ATTR VkResult VKAPI_CALL vkWaitForFences(VkDevice device, uint32_t fenceCount, const VkFence* pFences, VkBool32 waitAll, uint64_t timeout) {
    static PFN_vkWaitForFences fp = nullptr;
    if (!fp) fp = (PFN_vkWaitForFences)resolve("vkWaitForFences");
    if (!fp) { return VK_ERROR_UNKNOWN; }
    return fp(device, fenceCount, pFences, waitAll, timeout);
}
} // extern "C"

#endif // __ANDROID__
