// Thin Vulkan compute layer: one device, one compute queue, push descriptors, timestamps. No external dependencies.
#pragma once
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstddef>
#include <initializer_list>
#include <string>
#include <vector>

namespace rx {

enum class Mem { Device, DeviceMapped /* resizable BAR, write-combined */, HostWrite /* GTT, uncached */, HostRead /* GTT, cached */ };

struct Buffer {
    VkBuffer h = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* map = nullptr;
};

struct Bind { const Buffer* b; VkDeviceSize off = 0; VkDeviceSize size = VK_WHOLE_SIZE; };

struct Kernel {
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    uint32_t nbind = 0, push = 0;
    std::string name;
};

struct KernelOpts {
    uint32_t binds = 1, push = 0;
    std::vector<uint32_t> spec;   // constant ids 0..n-1
    uint32_t subgroup = 0;        // 0 = driver default, else 32 or 64 (full subgroups required)
};

struct CoopType { uint32_t m, n, k, a, b, c, r, scope; bool sat; };

class Device {
public:
    explicit Device(const std::string& shader_dir);
    struct Dry {}; explicit Device(Dry) : dry(true) {}               // no Vulkan at all: buffers are only counted (tools/rxcheck.cpp)
    const bool dry = false;
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    Buffer alloc(VkDeviceSize size, Mem kind);
    void free(Buffer& b);
    VkDeviceAddress address(const Buffer& b) const;
    Kernel kernel(const std::string& spv, const KernelOpts& o);
    void free(Kernel& k);

    // Recording. One command buffer at a time; submit() waits for completion and returns wall seconds.
    void begin();
    // Reusable recordings: begin_static records into a new command buffer, submit runs it, replay runs it again later.
    using Recording = std::pair<VkCommandBuffer, uint32_t>;   // command buffer, number of timestamps
    void begin_static();
    Recording recording() const { return {cb_, nstamp_}; }
    double replay(const Recording& r);
    void free(Recording& r);
    void dispatch(const Kernel& k, std::initializer_list<Bind> binds, const void* push, uint32_t x, uint32_t y = 1, uint32_t z = 1);
    void dispatch(const Kernel& k, const std::vector<Bind>& binds, const void* push, uint32_t x, uint32_t y = 1, uint32_t z = 1);
    void dispatch_indirect(const Kernel& k, const std::vector<Bind>& binds, const void* push, const Buffer& args, VkDeviceSize off);
    void barrier();
    void copy(const Buffer& src, const Buffer& dst, VkDeviceSize size, VkDeviceSize so = 0, VkDeviceSize dof = 0);
    void fill(const Buffer& b, uint32_t v);
    // Overlapped work: copies on the separate copy queue and compute parts, ordered by two timelines (one per direction).
    struct CopyOp { const Buffer *src, *dst; VkDeviceSize n, so, dof; };
    void parts_begin();                                              // all parts of the previous batch must have finished
    void copy_part(const std::vector<CopyOp>& ops, uint64_t after_compute);   // starts when that many compute parts are done
    uint64_t copy_async(const std::vector<CopyOp>& ops);             // starts at once beside other work; at most 4 unfinished. Returns a ticket
    bool copy_done(uint64_t ticket, bool wait = false);
    void compute_part(uint64_t after_copies, bool last);              // ends the current recording as one part, begins the next unless last
    void wait_copies(uint64_t n);                                     // until the first n copy parts since parts_begin are done
    double parts_wait();                                             // waits for everything, returns wall seconds since parts_begin
    // A pass recorded in pieces with work for the CPU between them. The pieces are kept and sent again for later passes; a piece is submitted only when
    // everything it needs is in place, so that the GPU never waits inside a submission.
    struct Pieces { std::vector<VkCommandBuffer> cb; uint32_t stamps = 0; };
    void pieces_begin();                                              // starts recording the first piece
    void piece_cut();                                                 // ends it and starts the next
    Pieces pieces_end();
    void pieces_start(const Pieces& p) { nstamp_ = p.stamps; }        // before the first piece_run of a pass
    double piece_run(VkCommandBuffer cb);                             // submits one piece and waits for its end, awake for the first millisecond; returns seconds
    void pieces_finish();                                             // after the last piece: reads the timestamps
    void free(Pieces& p) { for (auto c : p.cb) { Recording r{c, 0}; free(r); } p = {}; }
    uint32_t stamp();                       // GPU timestamp after all previous work
    double submit();
    double between(uint32_t a, uint32_t b) const { return double(stamps_[b] - stamps_[a]) * period_ * 1e-9; }

    // Shared with upload/download. Finish the copy before the next transfer.
    const Buffer& staging();
    void upload(const Buffer& dst, const void* data, VkDeviceSize size, VkDeviceSize off = 0);
    void download(const Buffer& src, void* data, VkDeviceSize size, VkDeviceSize off = 0);

    std::vector<CoopType> coop_types() const;
    VkDeviceSize vram_budget() const;       // bytes the driver says this process may still use
    double expert_room(double reference_gb, double expert_limit_gb) const;
    VkDeviceSize allocated() const { return allocated_; }
    VkDeviceSize host_allocated() const { return host_; }
    std::string name, driver;
    bool has_coop = false, lost = false;

private:
    void check(VkResult r, const char* what);
    uint32_t device_heap() const;
    uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) const;
    VkInstance inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue q_ = VK_NULL_HANDLE;
    uint32_t qf_ = 0, tf_ = 0; VkQueue tq_ = VK_NULL_HANDLE; VkCommandPool tpool_ = VK_NULL_HANDLE; std::vector<VkCommandBuffer> ccb_, tcb_, acb_; size_t na_ = 0; size_t nc_ = 0, nt_ = 0;
    VkSemaphore sc_ = VK_NULL_HANDLE, st_ = VK_NULL_HANDLE; uint64_t vc_ = 0, vt_ = 0, bc_ = 0, bt_ = 0; double t0_ = 0;   // compute and copy timelines: current values, values at the start of the batch
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cb_ = VK_NULL_HANDLE, once_ = VK_NULL_HANDLE;   // current, and the one for one-time work
    double run(VkCommandBuffer cb); std::vector<VkCommandBuffer> pcb_;
    VkFence fence_ = VK_NULL_HANDLE;
    VkQueryPool qp_ = VK_NULL_HANDLE;
    uint32_t nstamp_ = 0;
    std::vector<uint64_t> stamps_;
    double period_ = 1;
    VkPhysicalDeviceMemoryProperties mp_{};
    Buffer staging_;
    VkDeviceSize allocated_ = 0, host_ = 0;   // bytes in VRAM and in pinned system RAM
   
    std::string dir_;
};

double now();   // monotonic seconds

} // namespace rx
