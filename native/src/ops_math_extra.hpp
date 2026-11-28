#pragma once

#include <napi.h>

namespace node_torch {

void RegisterOpsMathExtra(Napi::Env env, Napi::Object exports);

}  // namespace node_torch
