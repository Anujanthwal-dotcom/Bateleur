#include "serialization.hpp"
#include "tensor_wrap.hpp"
#include "utils.hpp"

#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace node_torch {

namespace {

Napi::Value Save(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    if (info.Length() < 2 || !info[1].IsString()) {
      throw Napi::TypeError::New(env, "torch.save(obj, filePath) expects a filePath string");
    }
    const std::string path = info[1].As<Napi::String>().Utf8Value();
    torch::IValue ivalue;

    if (TensorWrap::IsInstance(env, info[0])) {
      ivalue = TensorWrap::FromJS(env, info[0])->tensor().detach().cpu();
    } else if (info[0].IsObject() && !info[0].IsNull()) {
      Napi::Object obj = info[0].As<Napi::Object>();
      Napi::Array keys = obj.GetPropertyNames();
      c10::Dict<c10::IValue, c10::IValue> dict(c10::StringType::get(), c10::TensorType::get());
      for (uint32_t i = 0; i < keys.Length(); ++i) {
        std::string key = keys.Get(i).As<Napi::String>().Utf8Value();
        Napi::Value val = obj.Get(key);
        if (!TensorWrap::IsInstance(env, val)) {
          throw Napi::TypeError::New(
              env, "torch.save stateDict entries must all be Tensors (failed at key: " + key + ")");
        }
        dict.insert(key, TensorWrap::FromJS(env, val)->tensor().detach().cpu());
      }
      ivalue = dict;
    } else {
      throw Napi::TypeError::New(env, "torch.save expects a Tensor or Record<string, Tensor>");
    }

    std::vector<char> bytes = torch::pickle_save(ivalue);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
      throw Napi::Error::New(env, "Failed to open file for writing: " + path);
    }
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out.good()) {
      throw Napi::Error::New(env, "Failed while writing file: " + path);
    }
    return env.Undefined();
  });
}

Napi::Value Load(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() -> Napi::Value {
    if (info.Length() < 1 || !info[0].IsString()) {
      throw Napi::TypeError::New(env, "torch.load(filePath) expects a filePath string");
    }
    const std::string path = info[0].As<Napi::String>().Utf8Value();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      throw Napi::Error::New(env, "Failed to open file for reading: " + path);
    }
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    torch::IValue ivalue = torch::pickle_load(bytes);

    if (ivalue.isTensor()) {
      return TensorWrap::Wrap(env, ivalue.toTensor());
    }
    if (ivalue.isGenericDict()) {
      auto dict = ivalue.toGenericDict();
      Napi::Object out = Napi::Object::New(env);
      for (auto it = dict.begin(); it != dict.end(); ++it) {
        if (!it->key().isString() || !it->value().isTensor()) {
          throw Napi::TypeError::New(
              env, "Loaded dictionary contains non-string keys or non-tensor values");
        }
        out.Set(it->key().toStringRef(), TensorWrap::Wrap(env, it->value().toTensor()));
      }
      return out;
    }
    throw Napi::TypeError::New(env, "Unsupported pickled object in file: " + path);
  });
}

}  // namespace

void RegisterSerialization(Napi::Env env, Napi::Object exports) {
  exports.Set("save", Napi::Function::New(env, Save, "save"));
  exports.Set("load", Napi::Function::New(env, Load, "load"));
}

}  // namespace node_torch
