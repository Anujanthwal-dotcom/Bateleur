#pragma once

#include <napi.h>

namespace torchjs {

void RegisterSerialization(Napi::Env env, Napi::Object exports);

}  // namespace torchjs
