/*=============================================================================
  Written by   (contributor)
  Task         test-vla_jepa-vision — the Qwen3-VL vision encoder alone (ViT, merger,
               DeepStack mergers) with the real LIBERO weights, against LeRobot's FP32
               outputs (lerobot-reference.py writes DIR):
                 test-vla_jepa-vision [--fp32] [--data dir] DIR
               --fp32   weights and activations in FP32; FP16 if left out
               --data   the data root the checkpoint is read from; the repo's data/
                        (VAI_DATA_DIR) if left out
               - 2 images: DIR's pixels [2, 3, 256, 256] -> image tokens and DeepStack
                 taps 0..2, each [2 * 64, 2048], against the reference's
               - 1 image: pixels[0] alone -> [64, 2048] against the reference's rows
                 0..63. HF's ViT runs the images packed, attention cut per image
                 (cu_seqlens), and the mergers emit them in order: rows 0..63 are image
                 0 and no image sees the other. The 1-image outputs are also compared
                 with the 2-image run's rows 0..63 (same engine, other batch size).
               Only the vision weights load (lerobot::loadVisionWeights), so it fits in
               FP32 where the whole model does not. Exits 1 when any check fails.

  Tolerances (verify.h's for these stages, rel L2)    FP32    FP16
    image tokens, DeepStack taps                      1e-4    2e-2
    1 image vs the 2-image run's rows 0..63           1e-4    2e-2
  Every row also prints max |diff| and the cosine similarity.
=============================================================================*/

#include "net.h"
#include "lerobot-weights.h"
#include "verify.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vai;
namespace jepa = model::experimental::vla_jepa;
namespace gr00t = model::experimental::vla_jepa::group;   // GR00T N1.7 groups, kept in this port (groups/)


namespace {

bool allPassed = true;

std::vector<float> hostFloats(const Checkpoint& ckpt, const std::string& key)
{
    const Tensor t(ckpt[key], Dtype::Fp32);
    const float* v = static_cast<const float*>(t.hostData());
    return { v, v + t.numElements() };
}

void compare(const std::string& name, const std::vector<float>& got, const std::vector<float>& want, double limit)
{
    double err = 0, norm = 0, dot = 0, gg = 0, maxDiff = 0;
    bool finite = got.size() == want.size();
    for (size_t i = 0; finite && i < want.size(); ++i)
    {
        const double a = got[i], e = want[i], d = a - e;
        if (!std::isfinite(d))
        {
            finite = false;
            break;
        }
        maxDiff = std::max(maxDiff, std::abs(d));
        err += d * d;
        norm += e * e;
        dot += a * e;
        gg += a * a;
    }
    const double relL2 = !finite ? INFINITY : norm > 0 ? std::sqrt(err / norm) : std::sqrt(err);
    const double cosine = (finite && norm > 0 && gg > 0) ? dot / std::sqrt(norm * gg) : 0.0;
    const bool ok = finite && relL2 <= limit;
    allPassed = allPassed && ok;
    printf(
        "  [%s] %-34s rel L2 %.2e (limit %.0e)  max |diff| %.3e  cos %.7f%s\n",
        ok ? " ok " : "FAIL",
        name.c_str(),
        relL2,
        limit,
        maxDiff,
        cosine,
        finite ? "" : "  NON-FINITE or size mismatch");
}


/////////////////////////////////////////////////////////////////////////////////////////
// The vision encoder as Net builds it, with its outputs and DeepStack taps as outputs
/////////////////////////////////////////////////////////////////////////////////////////
struct VisionNet : public NeuralNet
{
    jepa::ModelConfig modelCfg;
    gr00t::VisionEncoder visionEncoder;

    VisionNet(const NeuralNetConfig& cfg, const jepa::ModelConfig& modelCfg)
    : NeuralNet(cfg)
    , modelCfg(modelCfg)
    , visionEncoder({
          .base = modelCfg.vision,
          .patchSize = modelCfg.patchSize,
          .mergeSize = modelCfg.mergeSize,
          .deepstack = modelCfg.deepstack,
          .outDim = modelCfg.language.embedDim,
      })
    {
        // clang-format off
        input("inImages") - visionEncoder - output("outImageTokens", config().oDefaultDtype);
        for (size_t j = 0; j < modelCfg.deepstack.size(); ++j)
            visionEncoder/("deep" + std::to_string(j)) - output("outDeep" + std::to_string(j), config().oDefaultDtype);
        // clang-format on
    }

    // images [B, 3, S, S] in [-1, 1] -> the image tokens and the DeepStack taps, as floats
    std::vector<std::vector<float>> operator()(const std::vector<float>& pixels, uint32_t images)
    {
        const uint32_t S = modelCfg.visionSize;
        visionEncoder.setGridWidth(S / modelCfg.patchSize);

        Tensor imageTok, deep0, deep1, deep2;
        // clang-format off
        NeuralNet::operator()({
            { "inImages", Tensor({ images, 3, S, S }).setFloats(pixels) },
        }, {
            { "outImageTokens", &imageTok },
            { "outDeep0", &deep0 },
            { "outDeep1", &deep1 },
            { "outDeep2", &deep2 },
        });
        // clang-format on
        return { jepa::toFloats(imageTok), jepa::toFloats(deep0), jepa::toFloats(deep1), jepa::toFloats(deep2) };
    }
};

}   // namespace


int main(int argc, char** argv)
{
    Dtype dtype = Dtype::Fp16;
    std::string dataDir = VAI_DATA_DIR;
    std::string refDir;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--fp32")
            dtype = Dtype::Fp32;
        else if (arg == "--data" && i + 1 < argc)
            dataDir = argv[++i];
        else if (!arg.starts_with("--") && refDir.empty())
            refDir = arg;
        else
            refDir.clear(), i = argc;   // falls through to the usage below
    }
    if (refDir.empty())
    {
        fprintf(stderr, "usage: test-vla_jepa-vision [--fp32] [--data dir] DIR  (lerobot-reference.py --out DIR)\n");
        return 2;
    }

    try
    {
        const bool fp16 = dtype == Dtype::Fp16;
        constexpr auto modelCfg = jepa::ModelConfig::libero();
        printf(
            "=== VLA-JEPA-%s vision encoder against %s (%s) ===\n",
            modelCfg.variant,
            refDir.c_str(),
            fp16 ? "FP16" : "FP32");

        VisionNet net({ .wDefaultDtype = dtype, .oDefaultDtype = dtype }, modelCfg);
        const Checkpoint ckpt(dataDir + "/ckpts/vla_jepa/lerobot/" + modelCfg.variant);
        jepa::lerobot::loadVisionWeights(net.visionEncoder, modelCfg, ckpt, dtype);

        const Checkpoint ref(refDir);
        const std::vector<float> pixels = hostFloats(ref, "pixels");
        const uint32_t S = modelCfg.visionSize;
        const size_t imageSize = size_t(3) * S * S;
        const uint32_t images = uint32_t(pixels.size() / imageSize);
        const size_t rowsPerImage = size_t(modelCfg.tokensPerImage()) * modelCfg.language.embedDim;
        if (images != modelCfg.cameras || pixels.size() != images * imageSize)
            throw std::runtime_error("reference pixels are not [2, 3, 256, 256]");

        const char* names[] = { "image tokens", "deepstack 0", "deepstack 1", "deepstack 2" };
        const char* keys[] = { "image_tokens", "deepstack0", "deepstack1", "deepstack2" };
        const double limit = fp16 ? 2e-2 : 1e-4;

        printf(
            "-- 2 images [2, 3, %u, %u] -> [%zu, %u]\n",
            S,
            S,
            size_t(images) * modelCfg.tokensPerImage(),
            modelCfg.language.embedDim);
        const auto two = net(pixels, images);
        for (size_t k = 0; k < 4; ++k)
            compare(names[k], two[k], hostFloats(ref, keys[k]), limit);

        printf(
            "-- 1 image [1, 3, %u, %u] (image 0) -> [%u, %u], against the reference's rows 0..%u\n",
            S,
            S,
            modelCfg.tokensPerImage(),
            modelCfg.language.embedDim,
            modelCfg.tokensPerImage() - 1);
        const auto one = net({ pixels.begin(), pixels.begin() + imageSize }, 1);
        for (size_t k = 0; k < 4; ++k)
        {
            const std::vector<float> want = hostFloats(ref, keys[k]);
            compare(names[k], one[k], { want.begin(), want.begin() + rowsPerImage }, limit);
        }
        for (size_t k = 0; k < 4; ++k)
            compare(
                std::string(names[k]) + " vs 2-image rows 0..63",
                one[k],
                { two[k].begin(), two[k].begin() + rowsPerImage },
                limit);

        printf("Vision checks %s\n", allPassed ? "PASSED" : "FAILED");
        return allPassed ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "test-vla_jepa-vision: %s\n", e.what());
        return 2;
    }
}
