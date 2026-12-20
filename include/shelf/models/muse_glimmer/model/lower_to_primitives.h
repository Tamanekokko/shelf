#pragma once

#include <shelf/core/status.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/runtime/graph/lowered_primitives.h>

#include <cstdint>

namespace shelf::muse_glimmer {

Result<::shelf::runtime::LoweredPrimitives> lower_to_primitives(
    const Config& config,
    const ModelWeights& weights,
    std::uint32_t max_context_tokens = 0u);

}  // namespace shelf::muse_glimmer
