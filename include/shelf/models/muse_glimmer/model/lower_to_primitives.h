#pragma once

#include <shelf/core/status.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/runtime/graph/lowered_primitives.h>

namespace shelf::muse_glimmer {

Result<::shelf::runtime::LoweredPrimitives> lower_to_primitives(
    const Config& config, const ModelWeights& weights);

}  // namespace shelf::muse_glimmer
