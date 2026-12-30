#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "vk.hpp"
#include "vram.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <stdexcept>

#define FN_GLOBAL(X) X(vkCreateInstance)
#define FN_INST(X) X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceMemoryProperties2) X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr) \
    X(vkEnumerateDeviceExtensionProperties) X(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
#define FN_DEV(X) X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkFreeCommandBuffers) X(vkBeginCommandBuffer) \
    X(vkEndCommandBuffer) X(vkResetCommandBuffer) X(vkQueueSubmit) X(vkCreateFence) X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkWaitSemaphores) X(vkGetSemaphoreCounterValue) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences) \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkGetBufferDeviceAddress) \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline) X(vkCmdBindPipeline) X(vkCmdPushConstants) X(vkCmdPushDescriptorSet) \
    X(vkCmdDispatch) X(vkCmdDispatchIndirect) X(vkCmdPipelineBarrier) X(vkCmdCopyBuffer) X(vkCmdFillBuffer) X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkCmdResetQueryPool) \
    X(vkCmdWriteTimestamp) X(vkGetQueryPoolResults) X(vkDeviceWaitIdle)
static PFN_vkGetShaderInfoAMD vkGetShaderInfoAMD;
#define DECL(f) static PFN_##f f;
FN_GLOBAL(DECL) FN_INST(DECL) FN_DEV(DECL)
#undef DECL

namespace rx {

double now() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return double(c.QuadPart) / double(f.QuadPart);
}

void Device::check(VkResult r, const char* what) {
    if (r == VK_SUCCESS) return;
    if (r == VK_ERROR_DEVICE_LOST) { lost = true; std::fprintf(stderr, "DEVICE LOST in %s - stop all GPU work\n", what); }
    throw std::runtime_error(std::string(what) + " failed: " + std::to_string(int(r)));
}

Device::Device(const std::string& shader_dir) : dir_(shader_dir) {
    // Overlays and recorders hook in as implicit layers; keep them out of this process only.
    SetEnvironmentVariableA("VK_LOADER_LAYERS_DISABLE", "~implicit~");
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    if (!lib) throw std::runtime_error("vulkan-1.dll not found");
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(lib, "vkGetInstanceProcAddr"));
#define LOAD(f) f = reinterpret_cast<PFN_##f>(gipa(nullptr, #f));
    FN_GLOBAL(LOAD)
#undef LOAD
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "stoker"; ai.apiVersion = VK_API_VERSION_1_4;
    VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ii.pApplicationInfo = &ai;
    const char* val = "VK_LAYER_KHRONOS_validation";
    if (std::getenv("RX_VALIDATE")) { ii.enabledLayerCount = 1; ii.ppEnabledLayerNames = &val; }
    check(vkCreateInstance(&ii, nullptr, &inst_), "vkCreateInstance");
#define LOAD(f) f = reinterpret_cast<PFN_##f>(gipa(inst_, #f));
    FN_INST(LOAD)
#undef LOAD
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst_, &n, nullptr);
    std::vector<VkPhysicalDevice> pd(n); vkEnumeratePhysicalDevices(inst_, &n, pd.data());
    for (auto p : pd) {
        VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp};
        vkGetPhysicalDeviceProperties2(p, &p2);
        if (!phys_ || p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys_ = p; name = p2.properties.deviceName; driver = std::string(dp.driverName) + " " + dp.driverInfo;
            period_ = p2.properties.limits.timestampPeriod;
        }
    }
    if (!phys_) throw std::runtime_error("no Vulkan device");
    vkGetPhysicalDeviceMemoryProperties(phys_, &mp_);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qs(n); vkGetPhysicalDeviceQueueFamilyProperties(phys_, &n, qs.data());
    qf_ = ~0u;   // prefer an async compute family so that the desktop's graphics queue is not blocked
    for (uint32_t i = 0; i < n; i++) if ((qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { qf_ = i; break; }
    if (qf_ == ~0u) for (uint32_t i = 0; i < n; i++) if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf_ = i; break; }

    tf_ = qf_; for (uint32_t i = 0; i < n; i++) if ((qs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) { tf_ = i; break; }

    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ex(n); vkEnumerateDeviceExtensionProperties(phys_, nullptr, &n, ex.data());
    auto has = [&](const char* e) { return std::any_of(ex.begin(), ex.end(), [&](auto& x) { return !std::strcmp(x.extensionName, e); }); };
    has_coop = has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    std::vector<const char*> en;
    if (has_coop) en.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool info = std::getenv("RX_SHADER_DUMP") && has(VK_AMD_SHADER_INFO_EXTENSION_NAME);
    if (info) en.push_back(VK_AMD_SHADER_INFO_EXTENSION_NAME);

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR}; cm.cooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceVulkan14Features f14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, has_coop ? &cm : nullptr}; f14.pushDescriptor = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f14};
    f13.subgroupSizeControl = f13.computeFullSubgroups = f13.synchronization2 = f13.maintenance4 = f13.shaderIntegerDotProduct = f13.shaderZeroInitializeWorkgroupMemory = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    f12.shaderFloat16 = f12.shaderInt8 = f12.storageBuffer8BitAccess = f12.scalarBlockLayout = f12.vulkanMemoryModel = f12.vulkanMemoryModelDeviceScope = f12.timelineSemaphore = f12.shaderSubgroupExtendedTypes = f12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = f2.features.shaderInt64 = VK_TRUE;
    float pr = 0.5f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueFamilyIndex = qf_; qi.queueCount = 1; qi.pQueuePriorities = &pr; VkDeviceQueueCreateInfo qis[2] = {qi, qi}; qis[1].queueFamilyIndex = tf_;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2}; di.queueCreateInfoCount = tf_ == qf_ ? 1 : 2; di.pQueueCreateInfos = qis;
    di.enabledExtensionCount = uint32_t(en.size()); di.ppEnabledExtensionNames = en.data();
    check(vkCreateDevice(phys_, &di, nullptr, &dev_), "vkCreateDevice");
#define LOAD(f) f = reinterpret_cast<PFN_##f>(vkGetDeviceProcAddr(dev_, #f)); if (!f) throw std::runtime_error("missing " #f);
    FN_DEV(LOAD)
#undef LOAD
    if (info) vkGetShaderInfoAMD = reinterpret_cast<PFN_vkGetShaderInfoAMD>(vkGetDeviceProcAddr(dev_, "vkGetShaderInfoAMD"));
    vkGetDeviceQueue(dev_, qf_, 0, &q_); vkGetDeviceQueue(dev_, tf_, 0, &tq_);
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pi.queueFamilyIndex = qf_;
    check(vkCreateCommandPool(dev_, &pi, nullptr, &pool_), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = pool_; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(dev_, &ca, &cb_), "vkAllocateCommandBuffers");
    pi.queueFamilyIndex = tf_; check(vkCreateCommandPool(dev_, &pi, nullptr, &tpool_), "vkCreateCommandPool");
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO}; ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE; VkSemaphoreCreateInfo smi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti}; check(vkCreateSemaphore(dev_, &smi, nullptr, &sc_), "vkCreateSemaphore"); check(vkCreateSemaphore(dev_, &smi, nullptr, &st_), "vkCreateSemaphore");
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; check(vkCreateFence(dev_, &fi, nullptr, &fence_), "vkCreateFence");
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 4096;
    check(vkCreateQueryPool(dev_, &qpi, nullptr, &qp_), "vkCreateQueryPool");
}

Device::~Device() {
    if (dev_) {
        if (!lost) vkDeviceWaitIdle(dev_);
        free(staging_);
        vkDestroyQueryPool(dev_, qp_, nullptr); vkDestroyFence(dev_, fence_, nullptr); vkDestroyCommandPool(dev_, pool_, nullptr); vkDestroyCommandPool(dev_, tpool_, nullptr); vkDestroySemaphore(dev_, sc_, nullptr); vkDestroySemaphore(dev_, st_, nullptr);
        vkDestroyDevice(dev_, nullptr);
    }
    if (inst_) vkDestroyInstance(inst_, nullptr);
}

uint32_t Device::mem_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) const {
    for (uint32_t i = 0; i < mp_.memoryTypeCount; i++) {
        auto f = mp_.memoryTypes[i].propertyFlags;
        if ((bits >> i & 1) && (f & want) == want && !(f & avoid)) return i;
    }
    throw std::runtime_error("no matching memory type");
}

Buffer Device::alloc(VkDeviceSize size, Mem kind) {
    Buffer b; b.size = (size + 255) & ~VkDeviceSize(255);
    if (dry) {   // counted only; what the CPU writes while loading gets ordinary memory unless it is large
        b.h = reinterpret_cast<VkBuffer>(uintptr_t(1)); if (kind == Mem::Device || kind == Mem::DeviceMapped) allocated_ += b.size; else host_ += b.size;
        if (kind != Mem::Device && b.size <= 64u << 20) b.map = std::calloc(1, size_t(b.size)); return b;
    }
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = b.size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    const uint32_t fam[2] = {qf_, tf_}; if (tf_ != qf_) { bi.sharingMode = VK_SHARING_MODE_CONCURRENT; bi.queueFamilyIndexCount = 2; bi.pQueueFamilyIndices = fam; }
    check(vkCreateBuffer(dev_, &bi, nullptr, &b.h), "vkCreateBuffer");
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev_, b.h, &mr);
    const VkMemoryPropertyFlags D = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, V = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, K = VK_MEMORY_PROPERTY_HOST_CACHED_BIT, U = VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD;
    uint32_t t = 0;
    switch (kind) {
        case Mem::Device: t = mem_type(mr.memoryTypeBits, D, V | U); break;
        case Mem::DeviceMapped: t = mem_type(mr.memoryTypeBits, D | V, U); break;
        case Mem::HostWrite: t = mem_type(mr.memoryTypeBits, V, D | K | U); break;
        case Mem::HostRead: t = mem_type(mr.memoryTypeBits, V | K, D | U); break;
    }
    VkMemoryAllocateFlagsInfo mf{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; mf.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &mf}; mi.allocationSize = mr.size; mi.memoryTypeIndex = t;
    if (const VkResult r = vkAllocateMemory(dev_, &mi, nullptr, &b.mem); r != VK_SUCCESS) throw std::runtime_error("vkAllocateMemory failed: " + std::to_string(r) + " for " + std::to_string(mi.allocationSize >> 20) + (kind == Mem::Device ? " MB of VRAM" : " MB the CPU can see") + ", " + std::to_string(allocated_ >> 20) + " MB of VRAM and " + std::to_string(host_ >> 20) + " MB of host memory allocated before");
    check(vkBindBufferMemory(dev_, b.h, b.mem, 0), "vkBindBufferMemory");
    if (kind != Mem::Device) check(vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
    else allocated_ += b.size;
    if (kind == Mem::HostRead || kind == Mem::HostWrite) host_ += b.size;
    if (kind == Mem::DeviceMapped) allocated_ += b.size;
    return b;
}

VkDeviceAddress Device::address(const Buffer& b) const { VkBufferDeviceAddressInfo i{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; i.buffer = b.h; return dry ? 0 : vkGetBufferDeviceAddress(dev_, &i); }
void Device::free(Buffer& b) {
    if (dry) { std::free(b.map); b = Buffer{}; return; }
    if (b.h) vkDestroyBuffer(dev_, b.h, nullptr);
    if (b.mem) vkFreeMemory(dev_, b.mem, nullptr);
    b = Buffer{};
}

Kernel Device::kernel(const std::string& spv, const KernelOpts& o) {
    std::ifstream f(dir_ + "/" + spv + ".spv", std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("shader not found: " + dir_ + "/" + spv + ".spv");
    std::vector<uint32_t> code(size_t(f.tellg()) / 4); f.seekg(0); f.read(reinterpret_cast<char*>(code.data()), std::streamsize(code.size() * 4));
    VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; si.codeSize = code.size() * 4; si.pCode = code.data();
    VkShaderModule m; check(vkCreateShaderModule(dev_, &si, nullptr, &m), "vkCreateShaderModule");
    Kernel k; k.nbind = o.binds; k.push = o.push; k.name = spv;
    std::vector<VkDescriptorSetLayoutBinding> lb(o.binds);
    for (uint32_t i = 0; i < o.binds; i++) lb[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT; li.bindingCount = o.binds; li.pBindings = lb.data();
    check(vkCreateDescriptorSetLayout(dev_, &li, nullptr, &k.dsl), "vkCreateDescriptorSetLayout");
    VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, o.push};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pl.setLayoutCount = 1; pl.pSetLayouts = &k.dsl; pl.pushConstantRangeCount = o.push ? 1 : 0; pl.pPushConstantRanges = &pc;
    check(vkCreatePipelineLayout(dev_, &pl, nullptr, &k.layout), "vkCreatePipelineLayout");
    std::vector<VkSpecializationMapEntry> me; for (uint32_t i = 0; i < o.spec.size(); i++) me.push_back({i, i * 4, 4});
    VkSpecializationInfo sp{uint32_t(me.size()), me.data(), o.spec.size() * 4, o.spec.data()};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO}; rs.requiredSubgroupSize = o.subgroup;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; ci.layout = k.layout;
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, o.subgroup ? &rs : nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", o.spec.empty() ? nullptr : &sp};
    if (o.subgroup) ci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    VkResult r = vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &ci, nullptr, &k.pipe);
    vkDestroyShaderModule(dev_, m, nullptr);
    check(r, ("pipeline " + spv).c_str());
    if (vkGetShaderInfoAMD) {   // RX_SHADER_DUMP=dir : ISA text and register use of every pipeline
        VkShaderStatisticsInfoAMD st{}; size_t n = sizeof st;
        if (vkGetShaderInfoAMD(dev_, k.pipe, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_STATISTICS_AMD, &n, &st) == VK_SUCCESS)
            std::fprintf(stderr, "[isa] %s vgpr %u/%u sgpr %u/%u scratch %zu\n", spv.c_str(), st.resourceUsage.numUsedVgprs, st.numAvailableVgprs, st.resourceUsage.numUsedSgprs, st.numAvailableSgprs, st.resourceUsage.scratchMemUsageInBytes);
        if (vkGetShaderInfoAMD(dev_, k.pipe, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &n, nullptr) == VK_SUCCESS && n) {
            std::string t(n, 0); vkGetShaderInfoAMD(dev_, k.pipe, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &n, t.data());
            std::string tag; for (auto v : o.spec) tag += "_" + std::to_string(v);
            std::ofstream(std::string(std::getenv("RX_SHADER_DUMP")) + "/" + spv + tag + "_w" + std::to_string(o.subgroup) + ".s") << t;
        }
    }
    return k;
}

void Device::free(Kernel& k) {
    vkDestroyPipeline(dev_, k.pipe, nullptr); vkDestroyPipelineLayout(dev_, k.layout, nullptr); vkDestroyDescriptorSetLayout(dev_, k.dsl, nullptr); k = Kernel{};
}

void Device::begin_static() {
    if (!once_) once_ = cb_; VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = pool_; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(dev_, &ca, &cb_), "vkAllocateCommandBuffers"); VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cb_, &bi), "vkBeginCommandBuffer"); vkCmdResetQueryPool(cb_, qp_, 0, 4096); nstamp_ = 0;
}
void Device::free(Recording& r) { if (r.first) vkFreeCommandBuffers(dev_, pool_, 1, &r.first); r = {}; }
double Device::replay(const Recording& r) { nstamp_ = r.second; return run(r.first); }
void Device::begin() {
    if (dry) return;
    if (!once_) once_ = cb_; cb_ = once_;
    check(vkResetCommandBuffer(cb_, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cb_, &bi), "vkBeginCommandBuffer");
    vkCmdResetQueryPool(cb_, qp_, 0, 4096); nstamp_ = 0;
}

static void write_binds(VkCommandBuffer cb, const Kernel& k, const Bind* b, size_t n) {
    if (n != k.nbind) throw std::runtime_error("binding count mismatch in " + k.name);
    VkDescriptorBufferInfo bi[32]; VkWriteDescriptorSet w[32];
    for (uint32_t i = 0; i < n; i++) {
        bi[i] = {b[i].b->h, b[i].off, b[i].size};
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr};
    }
    vkCmdPushDescriptorSet(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k.layout, 0, uint32_t(n), w);
}
void Device::dispatch(const Kernel& k, std::initializer_list<Bind> b, const void* push, uint32_t x, uint32_t y, uint32_t z) {
    vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe); write_binds(cb_, k, b.begin(), b.size());
    if (k.push) vkCmdPushConstants(cb_, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, k.push, push);
    vkCmdDispatch(cb_, x, y, z);
}
void Device::dispatch(const Kernel& k, const std::vector<Bind>& b, const void* push, uint32_t x, uint32_t y, uint32_t z) {
    vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe); write_binds(cb_, k, b.data(), b.size());
    if (k.push) vkCmdPushConstants(cb_, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, k.push, push);
    vkCmdDispatch(cb_, x, y, z);
}

void Device::dispatch_indirect(const Kernel& k, const std::vector<Bind>& b, const void* push, const Buffer& args, VkDeviceSize off) {
    vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe); write_binds(cb_, k, b.data(), b.size());
    if (k.push) vkCmdPushConstants(cb_, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, k.push, push);
    vkCmdDispatchIndirect(cb_, args.h, off);
}
void Device::barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    const VkPipelineStageFlags s = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    vkCmdPipelineBarrier(cb_, s, s | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
void Device::copy(const Buffer& s, const Buffer& d, VkDeviceSize n, VkDeviceSize so, VkDeviceSize dof) { if (dry) return; VkBufferCopy c{so, dof, n}; vkCmdCopyBuffer(cb_, s.h, d.h, 1, &c); }
void Device::fill(const Buffer& b, uint32_t v) { if (dry) return; vkCmdFillBuffer(cb_, b.h, 0, VK_WHOLE_SIZE, v); }
uint32_t Device::stamp() { vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp_, nstamp_); return nstamp_++; }

// Vulkan does not check copies without the validation layer; a wrong index here must not reach the driver.
static void check_ops(const std::vector<Device::CopyOp>& ops, const char* who) { for (size_t i = 0; i < ops.size(); i++) { const auto& o = ops[i]; if (!o.src || !o.dst || !o.src->h || !o.dst->h || o.so + o.n > o.src->size || o.dof + o.n > o.dst->size) throw std::runtime_error(std::string(who) + ": copy " + std::to_string(i) + " of " + std::to_string(ops.size()) + " is out of range (from " + std::to_string(o.so) + " to " + std::to_string(o.dof) + ", " + std::to_string(o.n) + " bytes, sizes " + std::to_string(o.src ? o.src->size : 0) + ", " + std::to_string(o.dst ? o.dst->size : 0) + ")"); } }
static VkCommandBuffer next_cb(VkDevice dev, VkCommandPool pool, std::vector<VkCommandBuffer>& v, size_t i) {
    if (i >= v.size()) { VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = pool; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1; VkCommandBuffer c; if (vkAllocateCommandBuffers(dev, &ca, &c)) throw std::runtime_error("vkAllocateCommandBuffers"); v.push_back(c); }
    vkResetCommandBuffer(v[i], 0); VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; vkBeginCommandBuffer(v[i], &bi); return v[i];
}
static VkResult timeline_submit(VkQueue q, VkCommandBuffer cb, VkSemaphore wait, uint64_t wv, VkSemaphore sig, uint64_t sv) {
    VkTimelineSemaphoreSubmitInfo t{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO}; t.waitSemaphoreValueCount = t.signalSemaphoreValueCount = 1; t.pWaitSemaphoreValues = &wv; t.pSignalSemaphoreValues = &sv; const VkPipelineStageFlags st = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO, &t}; s.waitSemaphoreCount = s.signalSemaphoreCount = 1; s.pWaitSemaphores = &wait; s.pWaitDstStageMask = &st; s.pSignalSemaphores = &sig; s.commandBufferCount = 1; s.pCommandBuffers = &cb; return vkQueueSubmit(q, 1, &s, VK_NULL_HANDLE);
}
void Device::parts_begin() { if (!once_) once_ = cb_; bc_ = vc_; bt_ = vt_; nc_ = nt_ = 0; nstamp_ = 0; t0_ = now(); cb_ = next_cb(dev_, pool_, ccb_, nc_++); vkCmdResetQueryPool(cb_, qp_, 0, 4096); }
void Device::copy_part(const std::vector<CopyOp>& ops, uint64_t after) {
    check_ops(ops, "copy_part");
    VkCommandBuffer c = next_cb(dev_, tpool_, tcb_, nt_++); for (auto& o : ops) { VkBufferCopy r{o.so, o.dof, o.n}; vkCmdCopyBuffer(c, o.src->h, o.dst->h, 1, &r); }
    check(vkEndCommandBuffer(c), "vkEndCommandBuffer"); check(timeline_submit(tq_, c, sc_, bc_ + after, st_, vt_ + 1), "vkQueueSubmit (copy)"); vt_++;
}
uint64_t Device::copy_async(const std::vector<CopyOp>& ops) {
    check_ops(ops, "copy_async");
    VkCommandBuffer c = next_cb(dev_, tpool_, acb_, na_++ % 4); for (auto& o : ops) { VkBufferCopy r{o.so, o.dof, o.n}; vkCmdCopyBuffer(c, o.src->h, o.dst->h, 1, &r); }
    check(vkEndCommandBuffer(c), "vkEndCommandBuffer"); check(timeline_submit(tq_, c, st_, 0, st_, vt_ + 1), "vkQueueSubmit (async copy)"); return ++vt_;   // waiting for value 0 = no wait
}
bool Device::copy_done(uint64_t v, bool wait) {
    if (wait) { VkSemaphoreWaitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO}; w.semaphoreCount = 1; w.pSemaphores = &st_; w.pValues = &v; check(vkWaitSemaphores(dev_, &w, 10'000'000'000ull), "vkWaitSemaphores"); return true; }
    uint64_t x = 0; check(vkGetSemaphoreCounterValue(dev_, st_, &x), "vkGetSemaphoreCounterValue"); return x >= v;
}
void Device::wait_copies(uint64_t n) { const uint64_t v = bt_ + n; VkSemaphoreWaitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO}; w.semaphoreCount = 1; w.pSemaphores = &st_; w.pValues = &v; check(vkWaitSemaphores(dev_, &w, 10'000'000'000ull), "vkWaitSemaphores"); }
void Device::compute_part(uint64_t after, bool last) {
    barrier(); check(vkEndCommandBuffer(cb_), "vkEndCommandBuffer"); check(timeline_submit(q_, cb_, st_, bt_ + after, sc_, vc_ + 1), "vkQueueSubmit (part)"); vc_++;
    if (!last) cb_ = next_cb(dev_, pool_, ccb_, nc_++);
}
double Device::parts_wait() {
    const VkSemaphore s[2] = {sc_, st_}; const uint64_t v[2] = {vc_, vt_}; VkSemaphoreWaitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO}; w.semaphoreCount = 2; w.pSemaphores = s; w.pValues = v; check(vkWaitSemaphores(dev_, &w, 10'000'000'000ull), "vkWaitSemaphores"); cb_ = once_;
    if (nstamp_) { stamps_.resize(nstamp_); check(vkGetQueryPoolResults(dev_, qp_, 0, nstamp_, nstamp_ * 8, stamps_.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults"); }
    return now() - t0_;
}
void Device::pieces_begin() { begin_static(); pcb_.clear(); }
void Device::piece_cut() {
    barrier(); VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT}; vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(cb_), "vkEndCommandBuffer"); pcb_.push_back(cb_); VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = pool_; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(dev_, &ca, &cb_), "vkAllocateCommandBuffers"); VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; check(vkBeginCommandBuffer(cb_, &bi), "vkBeginCommandBuffer");
}
Device::Pieces Device::pieces_end() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT}; vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(cb_), "vkEndCommandBuffer"); pcb_.push_back(cb_); cb_ = once_; Pieces p; p.cb.swap(pcb_); p.stamps = nstamp_; return p;
}
double Device::piece_run(VkCommandBuffer cb) {
    const double t = now(); VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO}; const uint64_t v = vc_ + 1; ti.signalSemaphoreValueCount = 1; ti.pSignalSemaphoreValues = &v; VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ti}; s.signalSemaphoreCount = 1; s.pSignalSemaphores = &sc_; s.commandBufferCount = 1; s.pCommandBuffers = &cb;
    check(vkQueueSubmit(q_, 1, &s, VK_NULL_HANDLE), "vkQueueSubmit (piece)"); vc_ = v;
    for (uint64_t x = 0; now() - t < 1e-3;) { check(vkGetSemaphoreCounterValue(dev_, sc_, &x), "vkGetSemaphoreCounterValue"); if (x >= v) return now() - t; }
    VkSemaphoreWaitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO}; w.semaphoreCount = 1; w.pSemaphores = &sc_; w.pValues = &v; check(vkWaitSemaphores(dev_, &w, 10'000'000'000ull), "vkWaitSemaphores"); return now() - t;
}
void Device::pieces_finish() { if (nstamp_) { stamps_.resize(nstamp_); check(vkGetQueryPoolResults(dev_, qp_, 0, nstamp_, nstamp_ * 8, stamps_.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults"); } }
double Device::submit() {
    if (dry) return 0;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(cb_), "vkEndCommandBuffer"); return run(cb_);
}
double Device::run(VkCommandBuffer cb) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    double t = now();
    check(vkQueueSubmit(q_, 1, &si, fence_), "vkQueueSubmit");
    check(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, 10'000'000'000ull), "vkWaitForFences");
    t = now() - t;
    check(vkResetFences(dev_, 1, &fence_), "vkResetFences");
    if (nstamp_) {
        stamps_.resize(nstamp_);
        check(vkGetQueryPoolResults(dev_, qp_, 0, nstamp_, nstamp_ * 8, stamps_.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
    }
    return t;
}

const Buffer& Device::staging() {
    if (!staging_.h) staging_ = alloc(16u << 20, Mem::HostRead);
    return staging_;
}
void Device::upload(const Buffer& dst, const void* data, VkDeviceSize size, VkDeviceSize off) {
    if (dry) return;
    if (dst.map) { std::memcpy(static_cast<char*>(dst.map) + off, data, size); return; }
    const VkDeviceSize S = staging().size;
    for (VkDeviceSize o = 0; o < size; o += S) {
        VkDeviceSize n = std::min(S, size - o);
        std::memcpy(staging_.map, static_cast<const char*>(data) + o, n);
        begin(); copy(staging_, dst, n, 0, off + o); submit();
    }
}
void Device::download(const Buffer& src, void* data, VkDeviceSize size, VkDeviceSize off) {
    if (src.map) { std::memcpy(data, static_cast<char*>(src.map) + off, size); return; }
    const VkDeviceSize S = staging().size;
    for (VkDeviceSize o = 0; o < size; o += S) {
        VkDeviceSize n = std::min(S, size - o);
        begin(); copy(src, staging_, n, off + o, 0); submit();
        std::memcpy(static_cast<char*>(data) + o, staging_.map, n);
    }
}

std::vector<CoopType> Device::coop_types() const {
    std::vector<CoopType> out; if (!has_coop || !vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) return out;
    uint32_t n = 0; vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(phys_, &n, nullptr);
    std::vector<VkCooperativeMatrixPropertiesKHR> p(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(phys_, &n, p.data());
    for (auto& x : p) out.push_back({x.MSize, x.NSize, x.KSize, uint32_t(x.AType), uint32_t(x.BType), uint32_t(x.CType), uint32_t(x.ResultType), uint32_t(x.scope), x.saturatingAccumulation == VK_TRUE});
    return out;
}

uint32_t Device::device_heap() const {
    // Match Mem::Device. A separate BAR heap cannot fund these allocations.
    const auto type = mem_type(~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD);
    return mp_.memoryTypes[type].heapIndex;
}

double Device::expert_room(double reference_gb, double expert_limit_gb) const {
    const VkDeviceSize capacity = dry ? 16ull << 30 : mp_.memoryHeaps[device_heap()].size;
    const char* setting = std::getenv("RX_VRAM_TOTAL");
    return expert_budget(double(capacity), double(vram_budget()), double(allocated()),
                         reference_gb, setting ? std::atof(setting) : 0, expert_limit_gb);
}

VkDeviceSize Device::vram_budget() const {
    if (dry) return 15'000'000'000ull;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 m{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &b};
    vkGetPhysicalDeviceMemoryProperties2(phys_, &m);
    const auto i = device_heap();
    return b.heapBudget[i] > b.heapUsage[i] ? b.heapBudget[i] - b.heapUsage[i] : 0;
}

} // namespace rx
