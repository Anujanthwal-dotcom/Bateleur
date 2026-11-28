#pragma once

#include <napi.h>

namespace torchjs {

void RegisterOps(Napi::Env env, Napi::Object exports);

}  // namespace torchjs
