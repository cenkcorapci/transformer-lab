#include "transformer/data/tokenizer.hpp"
#include "transformer/gpu/metal_context.hpp"
#include "transformer/nn/gpt.hpp"

#include "tools/cpp/runfiles/runfiles.h"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>

namespace {

std::string FindMetallib(const std::string& argv0) {
    using bazel::tools::cpp::runfiles::Runfiles;
    std::string error;
    std::unique_ptr<Runfiles> runfiles(Runfiles::Create(argv0, &error));
    if (!runfiles) {
        return {};
    }
    const std::string candidates[] = {
        "transformer_lab/shaders/kernels.metallib",
        "shaders/kernels.metallib",
        "_main/shaders/kernels.metallib",
    };
    for (const auto& c : candidates) {
        const std::string path = runfiles->Rlocation(c);
        if (!path.empty()) {
            return path;
        }
    }
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    std::string device_flag = "auto";
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        constexpr std::string_view kPrefix = "--device=";
        if (arg.substr(0, kPrefix.size()) == kPrefix) {
            device_flag = std::string(arg.substr(kPrefix.size()));
        }
    }

    tlab::gpu::MetalContext metal;
    const bool want_metal =
        device_flag == "metal" ||
        (device_flag == "auto" && metal.available());

    bool using_metal = false;
    if (want_metal) {
        if (!metal.available()) {
            if (device_flag == "metal") {
                std::cerr << "Metal requested but no device available\n";
                return 1;
            }
        } else {
            const std::string metallib = FindMetallib(argv[0]);
            if (!metallib.empty() && metal.load_library(metallib)) {
                using_metal = true;
                std::cout << "device: metal (" << metal.device_name() << ")\n";
            } else if (device_flag == "metal") {
                std::cerr << "Failed to load Metal kernels (accept Xcode license + "
                             "xcodebuild -downloadComponent MetalToolchain)\n";
                return 1;
            }
        }
    }
    if (!using_metal) {
        std::cout << "device: cpu\n";
    }

    tlab::nn::GPTConfig cfg;
    cfg.vocab_size = tlab::data::ByteTokenizer::kVocabSize;
    cfg.block_size = 16;
    cfg.n_embd = 32;
    cfg.n_head = 4;
    cfg.n_layer = 2;

    tlab::nn::GPTModel model(cfg);
    tlab::data::ByteTokenizer tok;
    const auto ids = tok.encode_tensor("Hi");
    // Pad / truncate to a short sequence for the smoke forward.
    tlab::Tensor idx({4});
    for (std::size_t i = 0; i < 4; ++i) {
        idx.at(i) = (i < ids.numel()) ? ids.at(i) : 0.f;
    }

    const tlab::Tensor logits = model.forward(idx);
    std::cout << "gpt forward ok — logits shape: [" << logits.shape()[0] << ", "
              << logits.shape()[1] << "]\n";
    std::cout << "transformer-lab spine is alive\n";
    return 0;
}
