#pragma once
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <sstream>
#include <fstream>
#include <map>
#include <stdexcept>
namespace ace_native {
inline size_t row_bytes(int typ, int n) {
    if (typ == 0)
        return (size_t)n * 4;
    if (typ == 1 || typ == 30)
        return (size_t)n * 2;
    if ((typ == 12 || typ == 13 || typ == 14) && n % 256 == 0)
        return (size_t)(n / 256) * (typ == 12 ? 144 : typ == 13 ? 176 : 210);
    throw std::runtime_error("unsupported tensor type/row size " + std::to_string(typ) + "/" + std::to_string(n));
}
struct W {
    const uint8_t *ptr = nullptr;
    int typ = 0, n = 0;
    size_t rows = 0, rowbytes = 0;
    std::vector<int> dims;
};
struct Bank {
    uint8_t *p;
    size_t size;
    std::map<std::string, W> w;
    std::map<std::string, std::string> meta;
    Bank(const std::string &path, const std::string &index) {
        int fd = open(path.c_str(), O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st))
            throw std::runtime_error("model open");
        size = st.st_size;
        p = (uint8_t *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED)
            throw std::runtime_error("mmap");
        std::ifstream f(index);
        std::string line;
        while (getline(f, line)) {
            std::istringstream s(line);
            std::string key;
            s >> key;
            if (key == "#") {
                s >> key;
                getline(s, meta[key]);
                continue;
            }
            size_t off;
            W t;
            if (!(s >> off >> t.typ))
                throw std::runtime_error("index");
            int d;
            while (s >> d) {
                if (d < 1)
                    throw std::runtime_error("dim");
                t.dims.push_back(d);
            }
            if (t.dims.empty())
                throw std::runtime_error("empty dim " + key);
            t.n = t.dims[0];
            t.rows = 1;
            t.rowbytes = row_bytes(t.typ, t.n);
            for (size_t i = 1; i < t.dims.size(); i++) {
                if (t.rows > size / (size_t)t.dims[i])
                    throw std::runtime_error("rows overflow");
                t.rows *= t.dims[i];
            }
            if (off > size || t.rows > (size - off) / t.rowbytes)
                throw std::runtime_error("index range " + key);
            t.ptr = p + off;
            w.emplace(key, t);
        }
        if (w.empty())
            throw std::runtime_error("empty index");
    }
    Bank(const Bank &) = delete;
    Bank &operator=(const Bank &) = delete;
    ~Bank() { munmap(p, size); }
    const W &operator[](const std::string &name) const { return w.at(name); }
};
} // namespace ace_native
