#pragma once

#include "transformer/core/error.hpp"
#include "transformer/core/tensor.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tlab::data {

// Byte-level tokenizer (vocab 0..255) — enough for demos while studying BPE later.
class ByteTokenizer {
public:
    static constexpr std::size_t kVocabSize = 256;

    [[nodiscard]] std::vector<std::uint32_t> encode(const std::string& text) const {
        std::vector<std::uint32_t> ids;
        ids.reserve(text.size());
        for (unsigned char ch : text) {
            ids.push_back(static_cast<std::uint32_t>(ch));
        }
        return ids;
    }

    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids) const {
        std::string out;
        out.reserve(ids.size());
        for (std::uint32_t id : ids) {
            if (id >= kVocabSize) {
                throw Error("ByteTokenizer: id out of range");
            }
            out.push_back(static_cast<char>(id));
        }
        return out;
    }

    [[nodiscard]] Tensor encode_tensor(const std::string& text) const {
        const auto ids = encode(text);
        Tensor t({ids.size()});
        for (std::size_t i = 0; i < ids.size(); ++i) {
            t.at(i) = static_cast<float>(ids[i]);
        }
        return t;
    }
};

}  // namespace tlab::data
