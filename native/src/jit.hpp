#pragma once

#include <napi.h>
#include <torch/script.h>

namespace node_torch {

class ScriptModuleWrap : public Napi::ObjectWrap<ScriptModuleWrap> {
 public:
  static Napi::Function Init(Napi::Env env);
  static Napi::Object Wrap(Napi::Env env, torch::jit::Module module);
  static ScriptModuleWrap* FromJS(Napi::Env env, Napi::Value val);

  explicit ScriptModuleWrap(const Napi::CallbackInfo& info);

 private:
  Napi::Value Define(const Napi::CallbackInfo& info);
  Napi::Value Forward(const Napi::CallbackInfo& info);
  Napi::Value Save(const Napi::CallbackInfo& info);
  Napi::Value Eval(const Napi::CallbackInfo& info);
  Napi::Value Train(const Napi::CallbackInfo& info);
  Napi::Value To(const Napi::CallbackInfo& info);

  torch::jit::Module module_;
};

void RegisterJit(Napi::Env env, Napi::Object exports);

}  // namespace node_torch
