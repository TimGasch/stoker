// Reads pieces of files past the page cache with several threads: experts that fit neither into VRAM nor into system RAM.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
namespace rx {
struct DiskPiece { const std::string* path = nullptr; uint64_t off = 0, bytes = 0; };
class DiskReader {
public:
    // One piece is read, then done(src) turns it into the engine's layout; both happen on a worker thread.
    // The files must not be mapped into memory: Windows then reads them one request at a time, whatever the number of threads (1.75 instead of 4 GB/s, JOURNAL E-087).
    struct Job { DiskPiece p; std::function<void(const uint8_t* src)> done; };
    explicit DiskReader(uint32_t threads);
    ~DiskReader();
    void run(std::vector<Job>& jobs);                            // returns when all are finished; throws if one could not be read
    uint64_t bytes = 0, count = 0; double seconds = 0;
private:
    void work(); std::vector<std::thread> th_; std::mutex m_; std::condition_variable cv_; std::vector<Job>* jobs_ = nullptr; std::atomic<size_t> next_{0}, left_{0}; std::atomic<bool> bad_{false}; uint64_t round_ = 0; std::atomic<uint32_t> in_{0}; bool stop_ = false;   // in_: workers inside the current round
};
}
