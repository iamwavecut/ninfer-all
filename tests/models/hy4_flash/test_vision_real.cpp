// Hy4-Flash's vision path against real artifacts (skipped without them):
//   NINFER_HY4_FLASH_ARTIFACT         a .ninfer of the family with its vision tower
//   NINFER_HY4_FLASH_VISION_IMAGE     an image file
//   NINFER_HY4_FLASH_VISION_DIR       a directory: the test writes the frontend's patches there
//                                     (patches.bin, BF16 words, and grid.json) and the tower's rows
//                                     (rows.bin, FP32 [span][text hidden]); when reference.bin is
//                                     there too (tools/reference/hy4_flash_vision.py --patches
//                                     patches.bin --grid W H --out reference.bin: FP64 projector
//                                     rows, raw), the tower's rows are checked against it
// The frontend prepares a user turn holding the image: rows x (columns + 1) pad tokens for a grid
// of 2 x 2 patch cells. The tower's row after each row of cells is the learned newline row rounded
// to BF16. Against the FP64 oracle the tower, which rounds its matrices' inputs, Q, K, V and the
// attention probabilities to BF16 (its products stay FP32), keeps every row's cosine at 0.98 or
// more and the relative RMS error within 3%. The experts stay in the artifact's files (disk
// residency): the tower needs none of them.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/weight_view.h"
#include "models/hy4_flash/model.h"
#include "models/hy4_flash/vision.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include <cuda_bf16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace hy4  = ninfer::models::hy4_flash;
namespace qwen = ninfer::models::qwen3_5;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void compare(const std::vector<float>& got, const std::vector<double>& want, std::size_t width) {
    expect(got.size() == want.size(), "the reference holds the image's cells");
    if (got.size() != want.size()) { return; }
    double err = 0.0, norm = 0.0, worst = 1.0;
    for (std::size_t t = 0; t < got.size() / width; ++t) {
        double dot = 0.0, a = 0.0, b = 0.0;
        for (std::size_t c = 0; c < width; ++c) {
            const double x = got[t * width + c], y = want[t * width + c];
            dot += x * y;
            a += x * x;
            b += y * y;
            err += (x - y) * (x - y);
        }
        norm += b;
        worst = std::min(worst, dot / std::sqrt(a * b));
    }
    const double relative = std::sqrt(err / norm);
    std::cout << "worst row cosine " << worst << ", relative RMS error " << relative << '\n';
    expect(worst >= 0.98, "a row's cosine is below 0.98");
    expect(relative <= 0.03, "relative RMS error above 3%");
}

} // namespace

int main() {
    const char* model_path = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    const char* image_path = std::getenv("NINFER_HY4_FLASH_VISION_IMAGE");
    const char* dir_value  = std::getenv("NINFER_HY4_FLASH_VISION_DIR");
    if (model_path == nullptr || image_path == nullptr || dir_value == nullptr) {
        std::cout << "SKIP: set NINFER_HY4_FLASH_ARTIFACT, _VISION_IMAGE and _VISION_DIR\n";
        return 77;
    }
    try {
        const std::filesystem::path dir(dir_value);
        std::filesystem::create_directories(dir);
        DeviceContext device(0);
        device.bind_to_current_thread();
        const artifact::Reader reader(model_path);
        const auto load = [&](hy4::VisionPlacement vision) {
            return hy4::load_model(reader,
                                   {.artifact    = model_path,
                                    .experts     = ExpertResidency::Disk,
                                    .load_engram = false,
                                    .vision      = vision},
                                   device);
        };
        auto model                 = load(hy4::VisionPlacement::Device);
        const hy4::VisionConfig vc = *model->vision_config();

        auto frontend =
            qwen::make_frontend(model->resources(), {.architecture = models::Architecture::Hy4Flash,
                                                     .vision_enabled = true,
                                                     .max_context    = 8192});
        PromptInput input;
        ChatMessage user;
        user.role = ChatRole::User;
        MessagePart image;
        image.kind        = MessagePartKind::Media;
        image.media.kind  = MediaKind::Image;
        image.media.bytes = read_bytes(image_path);
        user.parts.push_back(std::move(image));
        MessagePart text;
        text.text = "Describe this image.";
        user.parts.push_back(std::move(text));
        input.messages.push_back(std::move(user));
        const auto prompt = frontend.prepare(std::move(input));
        const auto& data  = qwen::PreparedPromptAccess::view(prompt);
        expect(data.vision_items.size() == 1, "one vision item");
        if (data.vision_items.size() != 1) { return 1; }
        const auto& item = data.vision_items.front();
        const int gw = item.grid.width, gh = item.grid.height;
        const int merge = int(vc.spatial_merge), rows = gh / merge, columns = gw / merge;
        const std::size_t span = std::size_t(rows) * (columns + 1);
        std::cout << "image: patch grid " << gw << " x " << gh << ", " << span << " positions\n";
        expect(item.token_spans.size() == 1 && item.token_spans[0].count == span,
               "one span of the image's positions");
        const auto begin = data.token_ids.begin() + std::ptrdiff_t(item.token_spans[0].begin);
        expect(std::all_of(begin, begin + std::ptrdiff_t(span),
                           [&](TokenId id) { return id == TokenId(vc.image_token_id); }),
               "the span is the image's pad tokens");

        const auto patches = data.media_payloads.front()->span();
        {
            std::ofstream out(dir / "patches.bin", std::ios::binary);
            out.write(reinterpret_cast<const char*>(patches.data()),
                      std::streamsize(patches.size() * 2));
            std::ofstream(dir / "grid.json")
                << nlohmann::json{{"w", gw}, {"h", gh}, {"span", span}}.dump() << '\n';
        }

        const std::size_t width = vc.projection_dim, elements = span * width;
        const Tensor stored =
            weight_tensor(model->weight(model->vision()->image_newline).view, {int(width)});
        std::vector<float> newline(width);
        CUDA_CHECK(cudaMemcpy(newline.data(), stored.data, width * 4, cudaMemcpyDeviceToHost));

        // Two encodes with the model's tower. The rows overwrite the patches in one buffer, as in
        // the executor.
        const auto encode = [&](const char* placement, std::vector<__nv_bfloat16>& first,
                                std::vector<__nv_bfloat16>& second) {
            const hy4::VisionTower tower(*model, std::uint32_t(gw * gh));
            WorkspaceArena workspace(tower.workspace_bytes());
            std::cout << placement << ": " << (model->storage_stats().device_bytes(0) >> 20)
                      << " MiB of weights on the device, " << (tower.workspace_bytes() >> 20)
                      << " MiB of scratch\n";
            DeviceBuffer media(std::max(patches.size(), elements) * 2);
            for (auto* out : {&first, &second}) {
                media.copy_from_host(patches.data(), patches.size() * 2);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                const auto start = std::chrono::steady_clock::now();
                auto* io         = static_cast<__nv_bfloat16*>(media.p);
                tower.encode(io, gw, gh, io, workspace, device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                std::cout << "encode: "
                          << std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count()
                          << " ms\n";
                media.copy_to_host(out->data(), elements * 2);
            }
        };
        std::vector<__nv_bfloat16> raw(elements), again(elements), passed(elements),
            passed_again(elements);
        encode("resident", raw, again);
        // One model at a time, for the cards that hold no two.
        model.reset();
        model = load(hy4::VisionPlacement::Pinned);
        encode("streamed", passed, passed_again);
        expect(std::memcmp(raw.data(), again.data(), elements * 2) == 0,
               "a second encoding gives the same rows");
        expect(std::memcmp(raw.data(), passed.data(), elements * 2) == 0 &&
                   std::memcmp(raw.data(), passed_again.data(), elements * 2) == 0,
               "matrices from pinned memory give the resident tower's rows");
        std::vector<float> values(elements);
        for (std::size_t i = 0; i < elements; ++i) { values[i] = __bfloat162float(raw[i]); }
        std::ofstream(dir / "rows.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(values.data()), std::streamsize(elements * 4));

        std::vector<float> cells;
        for (int y = 0; y < rows; ++y) {
            const auto first =
                values.begin() + std::ptrdiff_t(std::size_t(y) * (columns + 1) * width);
            const auto last = first + std::ptrdiff_t(std::size_t(columns) * width);
            cells.insert(cells.end(), first, last);
            bool same = true;
            for (std::size_t i = 0; i < width; ++i) {
                same = same &&
                       last[std::ptrdiff_t(i)] == __bfloat162float(__float2bfloat16_rn(newline[i]));
            }
            expect(same, "row " + std::to_string(y) + " ends with the newline row");
        }
        if (std::filesystem::exists(dir / "reference.bin")) {
            const auto bytes = read_bytes(dir / "reference.bin");
            std::vector<double> reference(bytes.size() / sizeof(double));
            std::memcpy(reference.data(), bytes.data(), reference.size() * sizeof(double));
            compare(cells, reference, width);
        } else {
            std::cout << "patches written to " << dir
                      << "; run tools/reference/hy4_flash_vision.py and save reference.bin\n";
        }
        std::cout << (failures == 0 ? "PASS" : "FAIL") << " hy4_flash vision real\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Hy4-Flash vision: " << error.what() << '\n';
        return 1;
    }
}
