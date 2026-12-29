/*=============================================================================
  Written by   (contributor)
  Profile      Net's profile tags, "profile0": one tag per tower and kernel shape, so
               the same-shape nodes of a tower share a row in demo-vla_jepa --profile.
               Net::enableProfile() hands them to the profiler.
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_JEPA_PROFILE_H
#define EXPERIMENTAL_VLA_JEPA_PROFILE_H

#include "net.h"
#include <cstdint>
#include <string>
#include <variant>

namespace model::experimental::vla_jepa {

// Tags by tower and kernel shape, so identical-shape ops across a tower collapse to one
// row per distinct kernel.
template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    auto lin = [](const char* tower, uint32_t in, uint32_t out) {
        return std::string(tower) + ".Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };
    const auto& cfg = modelCfg;
    const uint32_t Dv = cfg.vision.embedDim, Dvff = cfg.vision.ffnHiddenDim, D = cfg.language.embedDim;

    auto& vision = visionEncoder;
    for (auto& b : vision.encoder.blocks)
    {
        tag(b.norm1, "Vision.LayerNorm");
        tag(b.mhAttn.projQKV, lin("Vision", Dv, 3 * Dv));
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "Vision.Rope");
        tag(b.mhAttn.attn, "Vision.Attn");
        tag(b.mhAttn.projOut, lin("Vision", Dv, Dv));
        tag(b.norm2, "Vision.LayerNorm");
        tag(b.ffn.fc1, lin("Vision", Dv, Dvff));
        tag(b.ffn.fc2, lin("Vision", Dvff, Dv));
    }
    tag(vision.patchEmbed.perPatches, "Vision.Permute");
    tag(vision.patchEmbed.project, lin("Vision", vision.patchEmbed.K, Dv));
    tag(vision.posEmbed, "Vision.PosEmbed");
    if (auto& norm = vision.encoder.finalNorm)
        tag(*norm, "Vision.LayerNorm");
    tag(vision.connector.projector.fc1, lin("Vision", 4 * Dv, 4 * Dv));
    tag(vision.connector.projector.fc2, lin("Vision", 4 * Dv, D));
    for (auto& c : vision.deepConnectors)
    {
        if (c.tokenNorm)
            tag(*c.tokenNorm, "Vision.LayerNorm");
        tag(c.projector.fc1, lin("Vision", 4 * Dv, 4 * Dv));
        tag(c.projector.fc2, lin("Vision", 4 * Dv, D));
    }
    tag(imageCopy, "Language.IndexCopy");
    tag(embedding, "Language.Embedding");

    const auto& lc = cfg.language;
    const uint32_t Dq = lc.numQHeads * lc.headDim, Dkv = lc.numKVHeads * lc.headDim, Dff = lc.ffnHiddenDim;
    for (auto& b : decoder.blocks)
    {
        tag(b.norm1, "Language.RmsNorm");
        tag(b.mhAttn.projQKV, lin("Language", D, Dq + 2 * Dkv));
        if (b.mhAttn.normQK)
            tag(*b.mhAttn.normQK, "Language.RmsNorm.QK");
        if (b.mhAttn.cacheMgr)
            tag(*b.mhAttn.cacheMgr, "Language.Rope");
        tag(b.mhAttn.attn, "Language.Attn");
        tag(b.mhAttn.projOut, lin("Language", Dq, D));
        tag(b.norm2, "Language.RmsNorm");
        tag(b.ffn.gateValue, lin("Language", D, 2 * Dff));
        tag(b.ffn.gatedMul, "Language.GatedMul");
        tag(b.ffn.out, lin("Language", Dff, D));
    }
    for (auto& add : decoder.deepAdds)
        tag(add, "Language.IndexAdd");

    const uint32_t Da = cfg.action.embedDim, Daff = cfg.action.ffnHiddenDim;
    for (auto& kv : crossKv)
    {
        tag(kv.projK, lin("Context", D, Da));
        tag(kv.projV, lin("Context", D, Da));
        tag(kv.perK, "Context.Permute");
        tag(kv.perV, "Context.Permute");
    }
    tag(stateEncoder.fc1, lin("State", cfg.stateDim, cfg.hiddenDim));
    tag(stateEncoder.fc2, lin("State", cfg.hiddenDim, Da));
    tag(futureTokens, "State.Embedding");
    tag(catPrefix, "State.Concat");

    for (auto& b : actionDiT.blocks)
    {
        tag(b.norm1, "Action.LayerNorm");
        if (auto* self = std::get_if<group::ActionDiTBlock::SelfAttention>(&b.attn))
        {
            tag(self->projQKV, lin("Action", Da, 3 * Da));
            if (self->cacheMgr)
                tag(*self->cacheMgr, "Action.CacheManager");
            tag(self->attn, "Action.Attn");
            tag(self->projOut, lin("Action", Da, Da));
        }
        else if (auto* cross = std::get_if<group::CrossAttention>(&b.attn))
        {
            tag(cross->projQ, lin("Action", Da, Da));
            tag(cross->attn, "Action.CrossAttn");
            tag(cross->projOut, lin("Action", Da, Da));
        }
        tag(b.norm3, "Action.LayerNorm");
        tag(b.ffn.fc1, lin("Action", Da, Daff));
        tag(b.ffn.fc2, lin("Action", Daff, Da));
    }
    tag(actionDiT.finalNorm, "Action.LayerNorm");
    tag(actionDiT.projOut, lin("Action", Da, cfg.hiddenDim));
    tag(stepTable, "Action.CyclicTableReader");
    tag(actionEncoder.w1, lin("Action", cfg.actionDim, Da));
    tag(actionEncoder.w2, lin("Action", Da, Da));
    tag(actionEncoder.w3, lin("Action", Da, Da));
    tag(catSequence, "Action.Concat");
    tag(actionDecoder, lin("Action", cfg.hiddenDim, cfg.hiddenDim));
    tag(velocityHead, "Action.VelocityHead");
}

}   // namespace model::experimental::vla_jepa

#endif   // EXPERIMENTAL_VLA_JEPA_PROFILE_H
