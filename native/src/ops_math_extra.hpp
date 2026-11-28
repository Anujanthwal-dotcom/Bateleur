#pragma once

#include <napi.h>

namespace torchjs {

void RegisterOpsMathExtra(Napi::Env env, Napi::Object exports);

}  // namespace torchjs
