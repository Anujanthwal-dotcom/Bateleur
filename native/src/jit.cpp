#include "jit.hpp"
#include "tensor_wrap.hpp"
#include "utils.hpp"

#include <string>
#include <vector>

namespace node_torch {

namespace {

Napi::Value IValueToJS(Napi::Env env, const torch::IValue& val) {
  if (val.isTensor()) {
    return TensorWrap::Wrap(env, val.toTensor());
  }
  if (val.isTensorList()) {
    auto list = val.toTensorVector();
    Napi::Array arr = Napi::Array::New(env, list.size());
    for (size_t i = 0; i < list.size(); ++i) {
      arr.Set(static_cast<uint32_t>(i), TensorWrap::Wrap(env, list[i]));
    }
    return arr;
  }
  if (val.isTuple()) {
    auto elems = val.toTupleRef().elements();
    Napi::Array arr = Napi::Array::New(env, elems.size());
    for (size_t i = 0; i < elems.size(); ++i) {
      arr.Set(static_cast<uint32_t>(i), IValueToJS(env, elems[i]));
    }
    return arr;
  }
  if (val.isDouble()) return Napi::Number::New(env, val.toDouble());
  if (val.isInt()) return Napi::Number::New(env, static_cast<double>(val.toInt()));
  if (val.isBool()) return Napi::Boolean::New(env, val.toBool());
  if (val.isString()) return Napi::String::New(env, val.toStringRef());
  if (val.isNone()) return env.Null();
  throw Napi::TypeError::New(env, "Unsupported TorchScript return IValue type");
}

Napi::Value JitLoad(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    if (info.Length() < 1 || !info[0].IsString()) {
      throw Napi::TypeError::New(env, "torch.jit.load(filePath) expects a string path");
    }
    const std::string path = info[0].As<Napi::String>().Utf8Value();
    c10::optional<torch::Device> device = c10::nullopt;
    if (info.Length() > 1 && info[1].IsString()) {
      device = ParseDevice(env, info[1]);
    }
    torch::jit::Module mod = torch::jit::load(path, device);
    return ScriptModuleWrap::Wrap(env, std::move(mod));
  });
}

Napi::Value JitCreate(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const std::string name =
        (info.Length() > 0 && info[0].IsString()) ? info[0].As<Napi::String>().Utf8Value()
                                                  : "ScriptModule";
    torch::jit::Module mod(name);
    return ScriptModuleWrap::Wrap(env, std::move(mod));
  });
}

}  // namespace

Napi::Function ScriptModuleWrap::Init(Napi::Env env) {
  return DefineClass(env, "NativeScriptModule",
                     {
                         InstanceMethod("define", &ScriptModuleWrap::Define),
                         InstanceMethod("forward", &ScriptModuleWrap::Forward),
                         InstanceMethod("save", &ScriptModuleWrap::Save),
                         InstanceMethod("eval", &ScriptModuleWrap::Eval),
                         InstanceMethod("train", &ScriptModuleWrap::Train),
                         InstanceMethod("to", &ScriptModuleWrap::To),
                     });
}

Napi::Object ScriptModuleWrap::Wrap(Napi::Env env, torch::jit::Module module) {
  auto* data = env.GetInstanceData<AddonData>();
  if (!data) throw Napi::Error::New(env, "AddonData not initialized");
  Napi::Object obj = data->scriptModuleConstructor.New({});
  auto* wrap = Napi::ObjectWrap<ScriptModuleWrap>::Unwrap(obj);
  wrap->module_ = std::move(module);
  return obj;
}

ScriptModuleWrap* ScriptModuleWrap::FromJS(Napi::Env env, Napi::Value val) {
  auto* data = env.GetInstanceData<AddonData>();
  if (!data || !val.IsObject() ||
      !val.As<Napi::Object>().InstanceOf(data->scriptModuleConstructor.Value())) {
    throw Napi::TypeError::New(env, "Expected NativeScriptModule instance");
  }
  return Napi::ObjectWrap<ScriptModuleWrap>::Unwrap(val.As<Napi::Object>());
}

ScriptModuleWrap::ScriptModuleWrap(const Napi::CallbackInfo& info)
    : Napi::ObjectWrap<ScriptModuleWrap>(info) {}

Napi::Value ScriptModuleWrap::Define(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    module_.define(info[0].As<Napi::String>().Utf8Value());
    return info.This();
  });
}

Napi::Value ScriptModuleWrap::Forward(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    std::vector<torch::IValue> inputs;
    inputs.reserve(info.Length());
    for (size_t i = 0; i < info.Length(); ++i) {
      if (TensorWrap::IsInstance(env, info[i])) {
        inputs.emplace_back(TensorWrap::FromJS(env, info[i])->tensor());
      } else if (info[i].IsNumber()) {
        inputs.emplace_back(info[i].As<Napi::Number>().DoubleValue());
      } else if (info[i].IsBoolean()) {
        inputs.emplace_back(info[i].As<Napi::Boolean>().Value());
      } else if (info[i].IsString()) {
        inputs.emplace_back(info[i].As<Napi::String>().Utf8Value());
      } else {
        throw Napi::TypeError::New(env, "Unsupported input type for ScriptModule.forward()");
      }
    }
    return IValueToJS(env, module_.forward(inputs));
  });
}

Napi::Value ScriptModuleWrap::Save(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    module_.save(info[0].As<Napi::String>().Utf8Value());
    return env.Undefined();
  });
}

Napi::Value ScriptModuleWrap::Eval(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    module_.eval();
    return info.This();
  });
}

Napi::Value ScriptModuleWrap::Train(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const bool mode = info.Length() > 0 ? info[0].As<Napi::Boolean>().Value() : true;
    module_.train(mode);
    return info.This();
  });
}

Napi::Value ScriptModuleWrap::To(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    if (info[0].IsString()) {
      const std::string s = info[0].As<Napi::String>().Utf8Value();
      if (s == "cpu" || s == "mps" || s.rfind("cuda", 0) == 0) {
        module_.to(torch::Device(s));
      } else {
        module_.to(ParseDtype(env, info[0]));
      }
    }
    return info.This();
  });
}

void RegisterJit(Napi::Env env, Napi::Object exports) {
  exports.Set("jitLoad", Napi::Function::New(env, JitLoad, "jitLoad"));
  exports.Set("jitCreate", Napi::Function::New(env, JitCreate, "jitCreate"));
}

}  // namespace node_torch
