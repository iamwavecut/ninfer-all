#pragma once

// Loads a Muse Glimmer artifact for the tests on real artifacts: the text model only (no vision
// tower or DFlash2 drafter), with the artifact's ablation when it carries one.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/muse_glimmer/model.h"

#include <memory>

namespace ninfer::test {

inline std::unique_ptr<models::muse_glimmer::Model> load_muse(const artifact::Reader& reader,
                                                              const char* path,
                                                              DeviceContext& device) {
    models::muse_glimmer::LoadOptions load;
    load.artifact = path;
    return models::muse_glimmer::load_model(reader, load, device);
}

} // namespace ninfer::test
