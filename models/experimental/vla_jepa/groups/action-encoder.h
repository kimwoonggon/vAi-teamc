#ifndef EXPERIMENTAL_VLA_JEPA_GROUPS_ACTION_ENCODER_H
#define EXPERIMENTAL_VLA_JEPA_GROUPS_ACTION_ENCODER_H

#include "vai/nodes/linear.h"

namespace model::experimental::vla_jepa::group {


/////////////////////////////////////////////////////////////////////////////////////////
// ActionEncoder - the noisy action chunk to DiT tokens, its timestep and positions added
// Input: in0       [T, actionDim]
//        timeBias  [1, embedDim]   W2's timestep half applied to this step's sinusoid, and W2's bias
//        positions [T, embedDim]   the learned position rows
// Output: out0 [T, embedDim]
//
// out0 = W3 swish(W2 [W1 in0 ; tau]) + positions
//
// tau is one sinusoid per denoise step, so W2's half that reads it is a row the
// host computes once per step: w2 takes the action half alone and reads the row
// as its bias, which the Linear adds before its activation.
/////////////////////////////////////////////////////////////////////////////////////////
struct ActionEncoder : public vai::NodeGroup
{
    vai::node::Linear w1;   // [T, actionDim] -> [T, D]
    vai::node::Linear w2;   //                -> [T, D], swish(... + timeBias)
    vai::node::Linear w3;   //                -> [T, D], + positions

    struct Config
    {
        uint32_t actionDim;
        uint32_t embedDim;
    };

    ActionEncoder(Config config)
    : w1({ .inDim = config.actionDim, .outDim = config.embedDim })
    , w2({
          .inDim = config.embedDim,
          .outDim = config.embedDim,
          .actType = vai::ActType::Silu,
      })
    , w3({ .inDim = config.embedDim, .outDim = config.embedDim })
    {
        // clang-format off
        w1 - w2 - w3;
        // clang-format on

        defineSlot("in0", w1.slot("in0"));
        defineSlot("timeBias", w2.slot("bias"));   // wired bias: added before the activation
        defineSlot("positions", w3.slot("residual"));
        defineSlot("out0", w3.slot("out0"));
    }
};


}   // namespace model::experimental::vla_jepa::group

#endif   // EXPERIMENTAL_VLA_JEPA_GROUPS_ACTION_ENCODER_H
