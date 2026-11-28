#pragma once

#include <napi.h>

namespace node_torch {

void RegisterOps(Napi::Env env, Napi::Object exports);

}  // namespace node_torch
