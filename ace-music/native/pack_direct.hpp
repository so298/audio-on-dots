#pragma once
#include <oneapi/dnnl/dnnl.hpp>
#include <vector>
#include <array>
#include <optional>
#include <cstdint>
#include <cstddef>
#include <algorithm>
// Map logical coordinates to physical offsets for a known oneDNN blocked F32
// weight descriptor. Every factor of a dimension's outer/inner index contributes
// independently to the final address, so precompute four small offset tables.
// Unsupported layouts deliberately fall back to the library's reorder.
static std::optional<std::array<std::vector<size_t>, 4>> pack_offsets(const dnnl::memory::desc &md) {
    using M = dnnl::memory;
    if (md.get_format_kind() != M::format_kind::blocked || md.get_data_type() != M::data_type::f32 ||
        md.get_submemory_offset() != 0)
        return std::nullopt;
    auto d = md.get_dims(), str = md.get_strides(), ib = md.get_inner_blks(), ix = md.get_inner_idxs(),
         off = md.get_padded_offsets();
    if (d.size() != 4 || str.size() != 4 || off.size() != 4 || ib.size() != ix.size())
        return std::nullopt;
    for (int k = 0; k < 4; k++)
        if (d[k] < 1 || str[k] < 1 || off[k])
            return std::nullopt;
    for (size_t k = 0; k < ix.size(); k++)
        if (ix[k] < 0 || ix[k] >= 4 || ib[k] < 1)
            return std::nullopt;
    std::array<std::vector<size_t>, 4> tables;
    size_t max_addr = 0;
    for (int j = 0; j < 4; j++) {
        auto &table = tables[j];
        table.resize(d[j], 0);
        for (size_t i = 0; i < table.size(); i++) {
            size_t v = i, off = 0, step = 1;
            for (int k = int(ib.size()) - 1; k >= 0; k--) {
                size_t block = (size_t)ib[k];
                if (ix[k] == j) {
                    off += (v % block) * step;
                    v /= block;
                }
                step *= block;
            }
            table[i] = off + v * (size_t)str[j];
        }
        max_addr += *std::max_element(table.begin(), table.end());
    }
    if ((max_addr + 1) * sizeof(float) > md.get_size())
        return std::nullopt;
    return tables;
}
