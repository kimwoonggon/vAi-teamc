/*=============================================================================
  Written by   (contributor)
  Task         test-vla_jepa-blocks — unit checks of VLA-JEPA's pieces against
               PyTorch with random weights (block-test-reference.py writes DIR):
                 test-vla_jepa-blocks DIR
               - one DiT block, cross-attention (KvProjection + ActionDiTBlock)
               - one DiT block, self-attention
               - one Qwen3-VL decoder block (causal, interleaved MRoPE, QK norm)
                 each in FP32 and in FP16
               - the host-side step table (lerobot::stepTable): timestep sinusoids,
                 timestep MLP, AdaLN (scale, shift) and norm_out (shift, scale) order,
                 the action encoder's time bias and position rows
               - the dtype each of Net's outputs is wired to come back at, FP32 and FP16
               Exits 1 when any check fails.

  Tolerances (picked by what the computation does, python/tests/node_check.py):
    step table (host, fp32 / fp64 math)        rtol 1e-5  atol 1e-5    (FP32 tier)
    block, FP32 weights and activations        rtol 1e-4  atol 1e-4    (TRANS tier:
        exp / tanh / rsqrt inside, O(1) values after K <= 6144 sums)
    block, FP16 weights and activations        rel L2 <= 4e-3 (~8 unit roundoffs) and
        max |diff| <= 1e-2 * max |ref|. FP16 rounds the inputs and every weight at
        2^-11 relative, so an output's error scales with the terms summed into it,
        not with the output itself: an elementwise rtol misjudges cancelling sums.
=============================================================================*/

#include "net.h"
#include "dtype-check.h"
#include "lerobot-weights.h"
#include "verify.h"
#include <cmath>
#include <cstdio>
#include <string>
#include <variant>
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

std::vector<uint32_t> shapeOf(const Checkpoint& ckpt, const std::string& key)
{
    const Tensor t(ckpt[key], Dtype::Fp32);
    return { t.shape().begin(), t.shape().end() };
}

// An input in the net's activation dtype: nodes read their inputs as oDefaultDtype.
Dtype inputDtype = Dtype::Fp32;
Tensor input(const Checkpoint& ckpt, const std::string& key)
{
    return Tensor(ckpt[key], inputDtype);
}

double maxAbs(const std::vector<float>& v)
{
    double m = 0;
    for (float x : v)
        m = std::max(m, double(std::abs(x)));
    return m;
}

void compare(const std::string& name, const std::vector<float>& got, const std::vector<float>& want, double rtol,
             double atol, double relL2Limit = INFINITY)
{
    double err = 0, norm = 0, maxDiff = 0;
    size_t bad = 0, worst = 0;
    bool finite = got.size() == want.size();
    for (size_t i = 0; finite && i < want.size(); ++i)
    {
        const double d = double(got[i]) - want[i];
        if (!std::isfinite(d))
        {
            finite = false;
            break;
        }
        err += d * d;
        norm += double(want[i]) * want[i];
        if (std::abs(d) > maxDiff)
            maxDiff = std::abs(d), worst = i;
        if (std::abs(d) > atol + rtol * std::abs(want[i]))
            ++bad;
    }
    const double relL2 = norm > 0 ? std::sqrt(err / norm) : std::sqrt(err);
    const bool ok = finite && bad == 0 && relL2 <= relL2Limit;
    allPassed = allPassed && ok;
    printf("  [%s] %-28s rel L2 %.2e  max |diff| %.3e (at %zu, want %.4f)  outside rtol %.0e/atol %.1e: %zu/%zu%s\n",
           ok ? " ok " : "FAIL", name.c_str(), relL2, maxDiff, worst, finite ? want[worst] : 0.0, rtol, atol, bad,
           want.size(), finite ? "" : "  NON-FINITE or size mismatch");
}


/////////////////////////////////////////////////////////////////////////////////////////
// One DiT block as Net runs it: cond rows [1 + scale; shift], cross K/V from KvProjection
/////////////////////////////////////////////////////////////////////////////////////////
struct DitBlockNet : public NeuralNet
{
    gr00t::KvProjection kv;
    gr00t::ActionDiTBlock block;

    DitBlockNet(const NeuralNetConfig& cfg, const TransformerConfig& base, bool cross)
    : NeuralNet(cfg)
    , kv({ .base = base, .contextDim = 2048 })
    , block({ .base = base, .crossAttention = cross })
    {
        input("x") - block - output("y");
        input("cond") - "cond"/block;
        if (cross)
        {
            input("ctx") - kv;
            kv/"K" - "K"/block;
            kv/"V" - "V"/block;
        }
    }
};

void testDitBlock(const Checkpoint& ckpt, bool cross, Dtype dt)
{
    const std::string p = cross ? "dit_cross." : "dit_self.";
    const TransformerConfig base = jepa::ModelConfig::libero().action;
    DitBlockNet net({ .wDefaultDtype = dt, .oDefaultDtype = dt }, base, cross);

    auto lin = [&](auto& node, const std::string& key) {
        node["weight"] = Tensor(ckpt[p + key + ".weight"], dt);
        node["bias"] = Tensor(ckpt[p + key + ".bias"], dt);
    };
    auto& b = net.block;
    if (auto* crossAttn = std::get_if<gr00t::CrossAttention>(&b.attn))
    {
        lin(net.kv.projK, "attn1.to_k");
        lin(net.kv.projV, "attn1.to_v");
        lin(crossAttn->projQ, "attn1.to_q");
        lin(crossAttn->projOut, "attn1.to_out.0");
    }
    else if (auto* selfAttn = std::get_if<gr00t::ActionDiTBlock::SelfAttention>(&b.attn))
    {
        // to_q, to_k and to_v stacked into the one projection
        for (const char* param : { "weight", "bias" })
            selfAttn->projQKV[param] = concat(
                { ckpt[p + "attn1.to_q." + param], ckpt[p + "attn1.to_k." + param], ckpt[p + "attn1.to_v." + param] },
                dt);
        lin(selfAttn->projOut, "attn1.to_out.0");
    }
    b.norm3["scale"] = Tensor({ base.embedDim }, Dtype::Fp32) << std::vector<float>(base.embedDim, 1.0f);
    lin(b.ffn.fc1, "ff.net.0.proj");
    lin(b.ffn.fc2, "ff.net.2");

    TensorDict in = { { "x", input(ckpt, p + "x") }, { "cond", input(ckpt, p + "cond") } };
    if (cross)
        in.emplace("ctx", input(ckpt, p + "ctx"));
    Tensor y;
    net(std::move(in), { { "y", &y } });
    const std::vector<float> got = jepa::toFloats(y);

    const std::string name = std::string(cross ? "DiT block, cross" : "DiT block, self") +
                             (dt == Dtype::Fp16 ? " FP16" : " FP32");
    if (dt == Dtype::Fp16)
        compare(name, got, hostFloats(ckpt, p + "out"), 0.0, 1e-2 * maxAbs(hostFloats(ckpt, p + "out")), 4e-3);
    else
        compare(name, got, hostFloats(ckpt, p + "out"), 1e-4, 1e-4);

    // A second forward replays the recorded commands: it must give the same bits.
    TensorDict again = { { "x", input(ckpt, p + "x") }, { "cond", input(ckpt, p + "cond") } };
    if (cross)
        again.emplace("ctx", input(ckpt, p + "ctx"));
    Tensor y2;
    net(std::move(again), { { "y", &y2 } });
    const std::vector<float> got2 = jepa::toFloats(y2);
    const bool same = got2 == got;
    allPassed = allPassed && same;
    printf("  [%s] %-28s rerun bit-identical\n", same ? " ok " : "FAIL", name.c_str());
}


/////////////////////////////////////////////////////////////////////////////////////////
// One Qwen3-VL decoder block as Decoder runs it
/////////////////////////////////////////////////////////////////////////////////////////
struct DecoderBlockNet : public NeuralNet
{
    jepa::group::DecoderBlock block;
    eva::Buffer mask;

    DecoderBlockNet(const NeuralNetConfig& cfg, const TransformerConfig& base)
    : NeuralNet(cfg)
    , block({ .base = base })
    {
        input("x") - block - output("y");
        mask = createCausalMask(device(), 1);
        block.mhAttn.attn.setCausalMask(mask);
        input("positions") - "positions"/block.mhAttn.attn;
        if (block.mhAttn.cacheMgr)
            input("positions") - "positions"/ *block.mhAttn.cacheMgr;
    }
};

void testDecoderBlock(const Checkpoint& ckpt, Dtype dt)
{
    const std::string p = "dec.";
    const TransformerConfig base = jepa::ModelConfig::libero().language;
    const std::vector<float> pos = hostFloats(ckpt, p + "positions");
    const uint32_t T = uint32_t(pos.size() / 3);
    DecoderBlockNet net({ .wDefaultDtype = dt, .oDefaultDtype = dt }, base);
    Tensor positions = Tensor({ T, 3 }) << std::vector<uint32_t>(pos.begin(), pos.end());

    auto& b = net.block;
    b.norm1["scale"] = Tensor(ckpt[p + "input_layernorm.weight"], Dtype::Fp32);
    b.norm2["scale"] = Tensor(ckpt[p + "post_attention_layernorm.weight"], Dtype::Fp32);
    b.mhAttn.projQKV["weight"] = concat(
        { ckpt[p + "self_attn.q_proj.weight"], ckpt[p + "self_attn.k_proj.weight"], ckpt[p + "self_attn.v_proj.weight"] },
        dt);
    b.mhAttn.projOut["weight"] = Tensor(ckpt[p + "self_attn.o_proj.weight"], dt);
    // One QK norm over Q's heads then K's: q_norm's row Hq times, then k_norm's Hkv times.
    if (auto& normQK = b.mhAttn.normQK)
    {
        std::vector<SafetensorRef> scales(b.mhAttn.Hq, ckpt[p + "self_attn.q_norm.weight"]);
        scales.insert(scales.end(), b.mhAttn.Hkv, ckpt[p + "self_attn.k_norm.weight"]);
        (*normQK)["scale"] = concat(scales, Dtype::Fp32).reshape({ b.mhAttn.Hq + b.mhAttn.Hkv, b.mhAttn.Dh });
    }
    b.ffn.gateValue["weight"] = concat({ ckpt[p + "mlp.gate_proj.weight"], ckpt[p + "mlp.up_proj.weight"] }, dt);
    b.ffn.out["weight"] = Tensor(ckpt[p + "mlp.down_proj.weight"], dt);

    Tensor y;
    net({ { "x", input(ckpt, p + "x") }, { "positions", positions } }, { { "y", &y } });
    const std::string name = std::string("Qwen3-VL decoder block") + (dt == Dtype::Fp16 ? " FP16" : " FP32");
    if (dt == Dtype::Fp16)
        compare(name, jepa::toFloats(y), hostFloats(ckpt, p + "out"), 0.0, 1e-2 * maxAbs(hostFloats(ckpt, p + "out")),
                4e-3);
    else
        compare(name, jepa::toFloats(y), hostFloats(ckpt, p + "out"), 1e-4, 1e-4);
}


void testStepTable(const Checkpoint& ckpt)
{
    jepa::Net net({ .wDefaultDtype = Dtype::Fp32, .oDefaultDtype = Dtype::Fp32 }, jepa::ModelConfig::libero());
    const std::vector<float> got = jepa::lerobot::stepTable(net, ckpt);
    compare("step table (host)", got, hostFloats(ckpt, "step_table"), 1e-5, 1e-5);
}

// Net's outputs come back at the dtype their nodes are set to write, in either mode.
void testWiredDtypes(Dtype dt)
{
    printf("-- output dtypes of an %s net\n", jepa::dtypeName(dt));
    jepa::Net net({ .wDefaultDtype = dt, .oDefaultDtype = dt }, jepa::ModelConfig::libero());
    allPassed = jepa::checkWiredDtypes(net) && allPassed;
}

}   // namespace


int main(int argc, char** argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "usage: test-vla_jepa-blocks DIR  (block-test-reference.py --out DIR)\n");
        return 2;
    }
    try
    {
        const Checkpoint ckpt(argv[1]);
        printf("=== VLA-JEPA unit checks against PyTorch, random weights ===\n");
        testStepTable(ckpt);
        for (Dtype dt : { Dtype::Fp32, Dtype::Fp16 })
            testWiredDtypes(dt);
        for (Dtype dt : { Dtype::Fp32, Dtype::Fp16 })
        {
            inputDtype = dt;
            testDitBlock(ckpt, true, dt);
            testDitBlock(ckpt, false, dt);
            testDecoderBlock(ckpt, dt);
        }
        printf("Unit checks %s\n", allPassed ? "PASSED" : "FAILED");
        return allPassed ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "test-vla_jepa-blocks: %s\n", e.what());
        return 2;
    }
}
