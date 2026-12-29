/*=============================================================================
  Written by   (contributor)
  Task         test-vla_jepa-host — VLA-JEPA's host side without a GPU:
                 test-vla_jepa-host
               (arguments are ignored: conformance.py passes every unit test a folder)
               - fp16 to float: all 65,536 bit patterns through the engine's conversion
                 against the definition (ldexp), bit for bit, any NaN for a NaN
               - integers (prompt tokens, future ids) through a Tensor and back
               - layoutPrompt's MRoPE positions and image rows against the loop
                 Net::prefill had when it wrote them into mapped buffers
               It makes no Vulkan instance or device: Tensors here never leave the host.
               Exits 1 when any check fails.
=============================================================================*/

#include "processing.h"
#include "prompt-layout.h"
#include "verify.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace vai;
namespace jepa = model::experimental::vla_jepa;


namespace {

bool allPassed = true;

void report(bool ok, const std::string& name, const std::string& detail)
{
    allPassed = allPassed && ok;
    printf("  [%s] %-56s %s\n", ok ? " ok " : "FAIL", name.c_str(), detail.c_str());
}


/////////////////////////////////////////////////////////////////////////////////////////
// fp16 to float
/////////////////////////////////////////////////////////////////////////////////////////

// The value a half stands for, from the format's definition: what toFloats computed itself.
float halfByDefinition(uint16_t half)
{
    const uint32_t exponent = (half >> 10) & 31;
    const uint32_t mantissa = half & 1023;
    float value;
    if (exponent == 31)
        value = mantissa ? NAN : INFINITY;
    else if (exponent == 0)
        value = std::ldexp(float(mantissa), -24);
    else
        value = std::ldexp(float(mantissa + 1024), int(exponent) - 25);
    return half >> 15 ? -value : value;
}

void compareHalves(const std::string& name, const std::vector<uint16_t>& halves, const std::vector<float>& got)
{
    size_t bad = got.size() == halves.size() ? 0 : halves.size(), nans = 0, firstBad = 0;
    for (size_t i = 0; bad < halves.size() && i < halves.size(); ++i)
    {
        const float want = halfByDefinition(halves[i]);
        nans += std::isnan(want);
        const bool same =
            std::isnan(want) ? std::isnan(got[i]) : std::bit_cast<uint32_t>(want) == std::bit_cast<uint32_t>(got[i]);
        if (!same && bad++ == 0)
            firstBad = i;
    }
    std::string detail = std::to_string(halves.size()) + " patterns (" + std::to_string(nans) + " NaN), " +
                         std::to_string(bad) + " differ";
    if (bad)
        detail += ", first at " + std::to_string(firstBad);
    report(bad == 0, name, detail);
}

void testHalves()
{
    std::vector<uint16_t> halves(65536);
    std::iota(halves.begin(), halves.end(), uint16_t(0));

    // What getData<float>() calls once the values are on the host.
    std::vector<float> converted(halves.size());
    convertDtype(halves.data(), Dtype::Fp16, converted.data(), Dtype::Fp32, halves.size());
    compareHalves("fp16 -> float, convertDtype", halves, converted);

#ifdef NDEBUG
    // downloadToHost() asserts a GPU buffer, so a debug build aborts here. Without the asserts it
    // has nothing newer to fetch for a tensor no forward wrote, and leaves the host data alone.
    Tensor tensor = Tensor({ uint32_t(halves.size()) }, Dtype::Fp16) << halves;
    compareHalves("fp16 -> float, Tensor::getData<float>", halves, tensor.getData<float>());
    compareHalves("fp16 -> float, toFloats", halves, jepa::toFloats(tensor));
#else
    printf("  [skip] Tensor::getData needs a GPU buffer in a debug build\n");
#endif
}


/////////////////////////////////////////////////////////////////////////////////////////
// Integers through a Tensor
/////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
void testIntegers(const std::string& name, const std::vector<T>& values)
{
    static_assert(sizeof(T) == 4, "a 16-bit integer would be read as an fp16 value");
    const Tensor tensor = Tensor({ uint32_t(values.size()) }) << values;

    // As Net::prefill reads the prompt: the host bytes as uint32_t.
    const uint32_t* host = static_cast<const uint32_t*>(tensor.hostData());
    report(tensor.dtype() == Dtype::Fp32 && std::equal(values.begin(), values.end(), host,
                                                       [](T a, uint32_t b) { return uint32_t(a) == b; }),
           name + ", host data", std::to_string(values.size()) + " values");

#ifdef NDEBUG   // see testHalves
    Tensor copy = tensor;
    const std::vector<uint32_t> asUint = copy.getData<uint32_t>();
    const std::vector<int32_t> asInt = copy.getData<int32_t>();
    bool ok = asUint.size() == values.size() && asInt.size() == values.size();
    for (size_t i = 0; ok && i < values.size(); ++i)
        ok = asUint[i] == uint32_t(values[i]) && asInt[i] == int32_t(values[i]);
    report(ok, name + ", getData<uint32_t / int32_t>", std::to_string(values.size()) + " values");
#endif
}


/////////////////////////////////////////////////////////////////////////////////////////
// Positions and image rows
/////////////////////////////////////////////////////////////////////////////////////////

// Net::prefill's loop as it was when it wrote the mapped buffers.
void oldLayout(const uint32_t* ids, uint32_t total, uint32_t imageTokenId, uint32_t imageCount, uint32_t th,
               uint32_t tw, uint32_t* pos, uint32_t* index)
{
    const uint32_t tokensPerImage = th * tw;
    uint32_t p = 0;
    uint32_t image = 0;
    for (uint32_t n = 0; n < total;)
    {
        if (ids[n] != imageTokenId)
        {
            uint32_t* at = pos + 3 * size_t(n);
            at[0] = at[1] = at[2] = p++;
            ++n;
            continue;
        }

        if (imageCount == image || total - n < tokensPerImage ||
            !std::all_of(ids + n, ids + n + tokensPerImage, [&](uint32_t id) { return id == imageTokenId; }))
            throw std::runtime_error("placeholders do not match");

        for (uint32_t r = 0; r < th; ++r)
            for (uint32_t c = 0; c < tw; ++c)
            {
                const uint32_t k = n + r * tw + c;
                uint32_t* at = pos + 3 * size_t(k);
                at[0] = p;
                at[1] = p + r;
                at[2] = p + c;
                *index++ = k;
            }

        p += std::max(th, tw);
        n += tokensPerImage;
        ++image;
    }
    if (image != imageCount)
        throw std::runtime_error("placeholders do not match");
}

void testLayout(const std::string& name, const std::vector<uint32_t>& ids, const jepa::ModelConfig& cfg,
                uint32_t images, uint32_t th, uint32_t tw)
{
    const uint32_t total = uint32_t(ids.size());
    std::vector<uint32_t> pos(size_t(512) * 3, ~0u), index(512, ~0u);   // maxTokens rows, as the buffers had
    oldLayout(ids.data(), total, cfg.imageTokenId, images, th, tw, pos.data(), index.data());
    const size_t indexCount = size_t(std::find(index.begin(), index.end(), ~0u) - index.begin());

    jepa::PromptLayout layout = jepa::layoutPrompt(ids, cfg.imageTokenId, images, th, tw);
    const size_t imageTokens = size_t(images) * th * tw;

    report(layout.positions.size() == total && layout.imageRows.size() == imageTokens && indexCount == imageTokens,
           name + ", sizes",
           "positions [" + std::to_string(layout.positions.size()) + ", 3], index [" +
               std::to_string(layout.imageRows.size()) + "]");

    bool samePositions = layout.positions.size() == total;
    for (size_t n = 0; samePositions && n < total; ++n)
        for (size_t a = 0; a < 3; ++a)
            samePositions = samePositions && layout.positions[n][a] == pos[3 * n + a];
    report(samePositions, name + ", positions = old loop", "last text position " + std::to_string(pos[3 * total - 1]));
    report(layout.imageRows.size() == indexCount &&
               std::equal(layout.imageRows.begin(), layout.imageRows.end(), index.begin()),
           name + ", image rows = old loop",
           "rows " + std::to_string(index[0]) + ".." + std::to_string(index[indexCount - 1]));

    // Into the tensors as Net::prefill moves them.
    const Tensor positions = Tensor({ total, 3 }) << std::move(layout.positions);
    const Tensor rows = Tensor({ uint32_t(imageTokens) }) << std::move(layout.imageRows);
    report(positions.isShapeOf(total, 3) && positions.numBytes() == size_t(total) * 3 * 4 &&
               std::memcmp(positions.hostData(), pos.data(), positions.numBytes()) == 0 &&
               rows.isShapeOf(imageTokens) && std::memcmp(rows.hostData(), index.data(), rows.numBytes()) == 0,
           name + ", tensors hold the same words", "");
}

// processing.h's frame with filler for the words: <|im_start|> user \n, each image between
// <|vision_start|> and <|vision_end|>, the text, 24 action tokens, more text, the 32
// <|embodied_action|> and the promptTail tokens. Only the ids layoutPrompt looks for matter.
std::vector<uint32_t> framedPrompt(const jepa::ModelConfig& cfg, uint32_t images, uint32_t th, uint32_t tw,
                                   uint32_t total)
{
    std::vector<uint32_t> ids = { 151644, 872, 198 };
    for (uint32_t i = 0; i < images; ++i)
    {
        ids.push_back(151652);
        ids.insert(ids.end(), size_t(th) * tw, cfg.imageTokenId);
        ids.push_back(151653);
    }
    ids.resize(total - cfg.condTokens - cfg.promptTail, 1000);
    ids.insert(ids.end(), cfg.condTokens, cfg.embodiedTokenId);
    ids.insert(ids.end(), cfg.promptTail, 13);
    return ids;
}

void testMismatch(const std::string& name, const std::vector<uint32_t>& ids, const jepa::ModelConfig& cfg,
                  uint32_t images, uint32_t side)
{
    bool threw = false;
    try
    {
        jepa::layoutPrompt(ids, cfg.imageTokenId, images, side, side);
    }
    catch (const std::runtime_error&)
    {
        threw = true;
    }
    report(threw, name, threw ? "throws" : "accepted");
}

}   // namespace


int main()
{
    try
    {
        const auto cfg = jepa::ModelConfig::libero();
        printf("=== VLA-JEPA host checks, no GPU ===\n");
        testHalves();

        const uint32_t side = cfg.visionSize / (cfg.patchSize * cfg.mergeSize);
        const std::vector<uint32_t> two = framedPrompt(cfg, 2, side, side, 221);
        const std::vector<uint32_t> one = framedPrompt(cfg, 1, side, side, 155);

        // The element types Net and the demo use: std::vector<int> from the tokenizer, uint32_t ids.
        static_assert(std::is_same_v<decltype(jepa::promptTokens(
                                         std::declval<const utils::Tokenizer&>(), std::string(), cfg)),
                                     std::vector<int>>);
        testIntegers("prompt tokens (int)", std::vector<int>(two.begin(), two.end()));
        std::vector<uint32_t> futureIds(cfg.condTokens);
        std::iota(futureIds.begin(), futureIds.end(), 0u);
        testIntegers("future ids (uint32_t)", futureIds);

        testLayout("221 tokens, 2 images 8x8", two, cfg, 2, side, side);
        testLayout("155 tokens, 1 image 8x8", one, cfg, 1, side, side);
        testLayout("155 tokens, 1 image 4x8", framedPrompt(cfg, 1, 4, 8, 155), cfg, 1, 4, 8);
        testMismatch("2 images in the prompt, 1 in the batch", two, cfg, 1, side);
        testMismatch("1 image in the prompt, 2 in the batch", one, cfg, 2, side);

        // The demo's own prompt, when the tokenizer is there.
        const std::string tokenizerPath = VAI_DATA_DIR "/tokenizers/qwen3vl/tokenizer.json";
        if (std::filesystem::exists(tokenizerPath))
        {
            const utils::Tokenizer tokenizer(tokenizerPath);
            const std::vector<int> ids = jepa::promptTokens(tokenizer, "put the bowl on the plate", cfg);
            testLayout("demo prompt, " + std::to_string(ids.size()) + " tokens", { ids.begin(), ids.end() }, cfg,
                       cfg.cameras, side, side);
        }
        else
            printf("  [skip] demo prompt: no %s\n", tokenizerPath.c_str());

        printf("Host checks %s\n", allPassed ? "PASSED" : "FAILED");
        return allPassed ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "test-vla_jepa-host: %s\n", e.what());
        return 2;
    }
}
