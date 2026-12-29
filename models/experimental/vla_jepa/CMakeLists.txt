cmake_minimum_required(VERSION 3.20)

project(demo-vla_jepa)

# demo-vla_jepa — turns two camera views, a task and the robot's state into one action chunk
add_executable(${PROJECT_NAME}
    demo.cpp
)

# The Qwen3-VL vision tower's resampled position table is GR00T N1.7's kernel.
add_dependencies(${PROJECT_NAME} production-gr00t17-shaders)

# test-vla_jepa-blocks — one DiT block (cross, self), one decoder block and the host step
# table against PyTorch with random weights; block-test-reference.py writes its inputs.
add_executable(test-vla_jepa-blocks
    block-test.cpp
)
add_dependencies(test-vla_jepa-blocks production-gr00t17-shaders)

# test-vla_jepa-vision — the Qwen3-VL vision encoder alone with the real weights against
# lerobot-reference.py's image tokens and DeepStack taps (2 images and 1), FP16 or FP32.
add_executable(test-vla_jepa-vision
    vision-test.cpp
)
add_dependencies(test-vla_jepa-vision production-gr00t17-shaders)

# test-vla_jepa-host — the host side alone (fp16 reads, integer tensors, the prompt's MRoPE
# positions and image rows). It makes no Vulkan instance or device.
add_executable(test-vla_jepa-host
    host-test.cpp
)
