#pragma once

#include <napi.h>

namespace torchjs {

void RegisterOpsNNExtra(Napi::Env env, Napi::Object exports);

}  // namespace torchjs
