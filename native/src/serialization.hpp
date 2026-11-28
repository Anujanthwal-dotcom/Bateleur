#pragma once

#include <napi.h>

namespace bateleur {

void RegisterSerialization(Napi::Env env, Napi::Object exports);

}  // namespace bateleur
