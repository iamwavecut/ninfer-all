#include "models/direction.h"
#include "models/qwen3_5/frontend/steering.h"
#include "ninfer/engine_options.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models {
namespace {
struct EditedModel {
    const char* architecture;
    unsigned layers, width;
    const char* feed_forward; // null: the edits cover attention alone
};

EditedModel edited_model(DirectionModel model) {
    switch (model) {
    case DirectionModel::Qwen4_35B: return {"qwen4_35b", 40, 2048, ".ffn_output"};
    case DirectionModel::Agnes31Flash: return {"agnes_31_flash", 48, 2048, ".ffn_output"};
    case DirectionModel::Inkling2Mini: return {"inkling2_mini", 24, 2304, nullptr};
    case DirectionModel::DeepSeek1214: return {"deepseek_v41_1214", 40, 5120, ".ffn_down_shexp"};
    }
    throw std::logic_error("unknown direction model");
}
} // namespace

std::shared_ptr<const DirectionPlan> load_directions(DirectionModel model, unsigned width,
                                                     unsigned layers,
                                                     const std::vector<LoraAdapterSource>& sources,
                                                     qwen3_5::Steering& steering) {
    if (sources.empty()) { return {}; }
    const EditedModel edited       = edited_model(model);
    const std::string architecture = edited.architecture;
    if (layers != edited.layers || width != edited.width) {
        throw std::invalid_argument("LoRA requires the geometry of " + architecture);
    }
    auto plan      = std::make_shared<DirectionPlan>();
    plan->width    = int(width);
    plan->adapters = int(sources.size());
    plan->layers.resize(layers);
    std::vector<qwen3_5::LoraFile> files = qwen3_5::read_lora_files(sources, true, steering);
    for (const auto& file : files) {
        if (!file.direction || file.architecture != architecture) {
            throw std::invalid_argument("expected a direction adapter for " + architecture +
                                        ", got one for '" + file.architecture + "'");
        }
    }
    for (unsigned layer = 0; layer < layers; ++layer) {
        for (int site = 0; site < (edited.feed_forward ? 2 : 1); ++site) {
            auto& range           = plan->layers[layer][site];
            range.first           = int(plan->owners.size());
            const std::string key = "blk." + std::to_string(layer) +
                                    (site == 0 ? ".attn_output" : edited.feed_forward);
            for (int id = 0; id < plan->adapters; ++id) {
                auto node = files[id].sites.extract(key);
                if (node.empty()) { continue; }
                const auto& value = node.mapped();
                const int rank    = int(value.b[0]);
                if (rank < 1 || rank > kMaximumDirectionRank || value.b[1] != width) {
                    throw std::invalid_argument("expected a basis of one to " +
                                                std::to_string(kMaximumDirectionRank) +
                                                " directions of the model width at " + key);
                }
                for (int j = 0; j < rank; ++j) {
                    for (int k = 0; k <= j; ++k) {
                        double dot = 0;
                        for (unsigned i = 0; i < width; ++i) {
                            const float* row = value.b_values.data() + std::size_t(i) * rank;
                            dot += double(row[j]) * row[k];
                        }
                        if (std::abs(dot - (k == j)) > 1.e-4) {
                            throw std::invalid_argument("expected orthonormal directions at " +
                                                        key);
                        }
                    }
                    for (unsigned i = 0; i < width; ++i) {
                        plan->basis.push_back(value.b_values[i * rank + j]);
                    }
                    plan->owners.push_back(id);
                    plan->factors.push_back(value.strengths[j]);
                    ++range.count;
                }
            }
        }
    }
    for (const auto& file : files) {
        if (!file.sites.empty()) {
            throw std::invalid_argument("invalid LoRA site " + file.sites.begin()->first);
        }
    }
    return plan;
}

void DirectionState::init(const DirectionPlan* plan, unsigned slots) {
    if (!plan) { return; }
    plan_             = plan;
    const auto upload = [](DeviceBuffer& dst, const auto& src) {
        dst = DeviceBuffer(src.size() * sizeof(src.front()));
        dst.copy_from_host(src.data(), dst.bytes);
    };
    upload(basis_, plan->basis);
    upload(factors_, plan->factors);
    upload(owners_, plan->owners);
    scales_ = DeviceBuffer(slots * plan->adapters * sizeof(float));
    scales_.fill();
}
} // namespace ninfer::models
