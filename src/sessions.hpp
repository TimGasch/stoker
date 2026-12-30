// One live GPU context. Inactive named contexts are kept in LRU order.
#pragma once
#include "session.hpp"
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <list>
#include <cstring>

namespace rx {
class Sessions {
    struct Entry { std::string name; std::vector<char> data; };
    Session& s;
    std::filesystem::path dir;
    size_t limit, used = 0;
    std::list<Entry> ram;
    std::string active;

    void validate(const std::string& name) const {
        if (!s.model.supports_state()) throw std::runtime_error("saved sessions require qwen4exp, unsupported model family");
        if (name.empty() || name == "." || name == ".." || name.size() > 200 ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-") != std::string::npos)
            throw std::runtime_error("invalid session name (use ASCII letters, digits, dot and hyphen)");
    }
    std::string path(const std::string& name, bool manual = false) const {
        return (dir / ((manual ? "chat-" : "cache-") + name + ".state")).string();
    }
    void evict() {
        auto& e = ram.front();
        std::filesystem::create_directories(dir);
        const auto dest = path(e.name), tmp = dest + ".part";
        std::ofstream f(tmp, std::ios::binary);
        f.write(e.data.data(), std::streamsize(e.data.size()));
        f.close();
        if (!f) throw std::runtime_error("cannot write " + tmp);
        std::filesystem::rename(tmp, dest);
        used -= e.data.size();
        ram.pop_front();
    }
    void park() {
        if (active.empty() || !s.checkpoint() || !s.model.state_storable()) return;   // with pictures: read again next time
        if (s.model.park_gpu(active)) return;
        const size_t bytes = s.model.state_size();
        if (bytes > limit) {
            std::filesystem::create_directories(dir);
            s.model.store(path(active));
            return;
        }
        while (used > limit - bytes) evict();
        Entry e{active, std::vector<char>(bytes)};
        size_t offset = 0;
        s.model.write_state([&](const char* p, size_t n) {
            if (n > bytes - offset) throw std::runtime_error("state exceeds reserved space");
            std::memcpy(e.data.data() + offset, p, n);
            offset += n;
        });
        ram.push_back(std::move(e));
        used += bytes;
    }
    std::string resume(const std::string& name, bool manual) {
        s.clear();
        try {
            if (!manual && s.model.resume_gpu(name)) {
                s.adopt();
                return {};
            }
            auto it = std::find_if(ram.begin(), ram.end(), [&](const Entry& e) { return e.name == name; });
            if (!manual && it != ram.end()) {
                auto data = std::move(it->data);
                used -= data.size();
                ram.erase(it);
                size_t offset = 0;
                s.model.read_state([&](char* p, size_t n) {
                    if (n > data.size() - offset) throw std::runtime_error("truncated RAM state");
                    std::memcpy(p, data.data() + offset, n);
                    offset += n;
                });
            } else {
                const auto file = path(name, manual);
                if (!manual && !std::filesystem::exists(file)) return {};
                s.model.load(file);
            }
            s.adopt();
            return {};
        } catch (const std::exception& e) {
            s.clear();
            std::string warning = name + ": " + e.what() + ", rereading messages";
            std::fprintf(stderr, "%s\n", warning.c_str());
            return warning;
        }
    }
public:
    Sessions(Session& session, const std::string& folder, size_t budget)
        : s(session), dir(folder), limit(budget) {}
    std::string select(std::string name) {
        if (!name.empty()) {
            validate(name);
            for (auto& c : name) if (c >= 'A' && c <= 'Z') c = char(c + 32);
        }
        if (name == active) return {};
        park();
        active = name;
        s.named(!active.empty());
        if (name.empty()) { s.clear(); return {}; }
        return resume(name, false);
    }
    // Explicit terminal checkpoints are immutable until the next /save.
    std::string manual(const std::string& name, bool save) {
        validate(name);
        if (save) {
            if (!active.empty() || !s.checkpoint()) throw std::runtime_error("no terminal prompt to save");
            std::filesystem::create_directories(dir);
            s.model.store(path(name, true));
            return {};
        }
        select("");
        return resume(name, true);
    }
};
}
