/*=============================================================================
  Written by   (contributor)
  Prompt       Where each prompt token sits for Qwen3-VL's MRoPE, and which rows
               the image tokens take. Host only: plain vectors in and out, so
               test-vla_jepa-host checks it without a GPU.
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_JEPA_PROMPT_LAYOUT_H
#define EXPERIMENTAL_VLA_JEPA_PROMPT_LAYOUT_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace model::experimental::vla_jepa {


struct PromptLayout
{
    std::vector<std::array<uint32_t, 3>> positions;   // [T], each token's (t, h, w)
    std::vector<uint32_t> imageRows;                  // [imageCount * th * tw], the image tokens' rows in order
};

// ids: the prompt, each image's placeholders expanded to its th x tw tokens.
//
// A text token takes the next position on all three axes. An image's tokens
// share t, spread over h and w by their row and column of its th x tw token
// grid, and move the text after them on by the longer side.
inline PromptLayout layoutPrompt(
    std::span<const uint32_t> ids, uint32_t imageTokenId, uint32_t imageCount, uint32_t th, uint32_t tw)
{
    if (th == 0 || tw == 0)
        throw std::invalid_argument("VLA-JEPA: an image has no tokens");

    const size_t total = ids.size();
    const size_t tokensPerImage = size_t(th) * tw;

    PromptLayout layout;
    layout.positions.resize(total);
    layout.imageRows.reserve(imageCount * tokensPerImage);

    uint32_t p = 0;
    uint32_t image = 0;
    for (size_t n = 0; n < total;)
    {
        if (ids[n] != imageTokenId)
        {
            layout.positions[n] = { p, p, p };
            ++p;
            ++n;
            continue;
        }

        if (image == imageCount || total - n < tokensPerImage ||
            !std::all_of(ids.begin() + n, ids.begin() + n + tokensPerImage, [&](uint32_t id) {
                return id == imageTokenId;
            }))
            throw std::runtime_error("VLA-JEPA image placeholders do not match the image batch");

        for (uint32_t r = 0; r < th; ++r)
            for (uint32_t c = 0; c < tw; ++c)
            {
                const size_t k = n + size_t(r) * tw + c;
                layout.positions[k] = { p, p + r, p + c };
                layout.imageRows.push_back(uint32_t(k));
            }

        p += std::max(th, tw);
        n += tokensPerImage;
        ++image;
    }
    if (image != imageCount)
        throw std::runtime_error("VLA-JEPA image placeholders do not match the image batch");

    return layout;
}


}   // namespace model::experimental::vla_jepa

#endif   // EXPERIMENTAL_VLA_JEPA_PROMPT_LAYOUT_H
