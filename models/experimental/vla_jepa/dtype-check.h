/*=============================================================================
  Written by   (contributor)
  Dtypes       What dtype each of Net's outputs comes back at. An output takes the
               dtype its node writes, so a changed node changes it with no error:
               outActions has to be FP32 (the Euler state), every other output the
               net's oDefaultDtype. Building a Net needs a device, so these run in
               demo-vla_jepa --verify and test-vla_jepa-blocks, not in the host test.
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_JEPA_DTYPE_CHECK_H
#define EXPERIMENTAL_VLA_JEPA_DTYPE_CHECK_H

#include "net.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <cstdio>
#include <string>
#include <vector>

namespace model::experimental::vla_jepa {


inline const char* dtypeName(vai::Dtype dtype)
{
    return dtype == vai::Dtype::Fp32 ? "FP32" : dtype == vai::Dtype::Fp16 ? "FP16" : "none";
}

inline bool printDtypeRow(const std::string& name, vai::Dtype got, vai::Dtype want)
{
    const bool ok = got == want;
    printf("  [%s] %-34s %s, expected %s\n", ok ? " ok " : "FAIL", name.c_str(), dtypeName(got), dtypeName(want));
    return ok;
}

// The dtype the wiring gives an input slot: a computing node's oDtype(), or the
// input's through a node that only moves values. None when a node is unknown, the
// slot is not wired, or a Concat's inputs disagree.
inline vai::Dtype wiredDtype(const vai::NodeSlot& in, vai::Dtype netDefault)
{
    const vai::NodeSlot* producer = in.fromSlot();
    if (!producer)
        return vai::Dtype::None;
    // oDtype() has no const form; the node itself is not const, and is only read here.
    vai::Node& node = const_cast<vai::Node&>(producer->parent());

    const auto orDefault = [&](vai::Dtype dtype) { return dtype == vai::Dtype::None ? netDefault : dtype; };
    const auto ofInput = [&](const std::string& name) { return wiredDtype(node.slot(name), netDefault); };

    if (auto* linear = dynamic_cast<vai::node::Linear*>(&node))
        return orDefault(linear->oDtype());
    if (auto* embedding = dynamic_cast<vai::node::TokenEmbedding*>(&node))
        return orDefault(embedding->oDtype());
    if (auto* permute = dynamic_cast<vai::node::Permute*>(&node))
        return permute->config_.oDtype == vai::Dtype::None ? ofInput("in0") : permute->config_.oDtype;
    if (dynamic_cast<vai::node::Slice*>(&node) || dynamic_cast<vai::node::Reshape*>(&node))
        return ofInput("in0");
    if (auto* concat = dynamic_cast<vai::node::Concat*>(&node))
    {
        const vai::Dtype first = ofInput("in0");
        for (uint32_t i = 1; i < concat->config_.inputCount; ++i)
            if (ofInput("in" + std::to_string(i)) != first)
                return vai::Dtype::None;
        return first;
    }
    return vai::Dtype::None;
}

// Every output of the net, as wired. Prints a row each; true when all are as expected.
inline bool checkWiredDtypes(Net& net)
{
    const vai::Dtype working = net.config().oDefaultDtype;

    std::vector<std::string> names = { "outImageTokens", "outHidden0", "outHiddenMid", "outCond", "outPrefix" };
    for (size_t j = 0; j < net.modelCfg.deepstack.size(); ++j)
        names.push_back("outDeep" + std::to_string(j));
    for (size_t j = 0; j < net.crossKv.size(); ++j)
        for (const char* kv : { "outCrossK", "outCrossV" })
            names.push_back(kv + std::to_string(j));

    // The Euler step adds the FP32 actions on its "shift", which must have the node's oDtype.
    bool ok = printDtypeRow(
        "wired dtype outActions", wiredDtype(net.output("outActions").slot("in0"), working), vai::Dtype::Fp32);
    for (const std::string& name : names)
        ok = printDtypeRow("wired dtype " + name, wiredDtype(net.output(name).slot("in0"), working), working) && ok;
    return ok;
}


}   // namespace model::experimental::vla_jepa

#endif   // EXPERIMENTAL_VLA_JEPA_DTYPE_CHECK_H
