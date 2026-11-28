#include <napi.h>

#include "jit.hpp"
#include "ops.hpp"
#include "ops_math_extra.hpp"
#include "ops_nn_extra.hpp"
#include "serialization.hpp"
#include "tensor_wrap.hpp"
#include "utils.hpp"

namespace node_torch {

Napi::Object Init(Napi::Env env, Napi::Object exports) {
  auto* data = new AddonData();
  Napi::Function tensorCtor = TensorWrap::Init(env);
  Napi::Function scriptModCtor = ScriptModuleWrap::Init(env);
  data->tensorConstructor = Napi::Persistent(tensorCtor);
  data->scriptModuleConstructor = Napi::Persistent(scriptModCtor);
  env.SetInstanceData(data);

  exports.Set("NativeTensor", tensorCtor);
  exports.Set("NativeScriptModule", scriptModCtor);
  RegisterOps(env, exports);
  RegisterOpsNNExtra(env, exports);
  RegisterOpsMathExtra(env, exports);
  RegisterSerialization(env, exports);
  RegisterJit(env, exports);
  return exports;
}

NODE_API_MODULE(node_torch, Init)

}  // namespace node_torch
