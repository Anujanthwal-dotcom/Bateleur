#pragma once

#include <napi.h>
#include <torch/torch.h>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace node_torch {

struct AddonData {
  Napi::FunctionReference tensorConstructor;
  Napi::FunctionReference scriptModuleConstructor;
};

template <typename Fn>
Napi::Value RunTorch(Napi::Env env, Fn&& fn) {
  try {
    return fn();
  } catch (const c10::Error& e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Null();
  } catch (const Napi::Error& e) {
    e.ThrowAsJavaScriptException();
    return env.Null();
  } catch (const std::exception& e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Null();
  }
}

torch::ScalarType ParseDtype(Napi::Env env, Napi::Value val);
std::string DtypeToString(torch::ScalarType dtype);

torch::Device ParseDevice(Napi::Env env, Napi::Value val);
std::string DeviceToString(const torch::Device& device);

torch::TensorOptions ParseTensorOptions(Napi::Env env, Napi::Value val,
                                        torch::TensorOptions defaults = torch::TensorOptions());

std::vector<int64_t> ParseIntVector(Napi::Env env, Napi::Value val, const char* name = "shape");

torch::Tensor TensorFromJS(Napi::Env env, Napi::Value data, const torch::TensorOptions& opts,
                           bool hasExplicitDtype);

Napi::Value TensorToScalarJS(Napi::Env env, const torch::Tensor& tensor);
Napi::Value TensorToTypedArray(Napi::Env env, const torch::Tensor& tensor);
Napi::Value TensorToNestedJSArray(Napi::Env env, const torch::Tensor& tensor);

using LossReduction = std::variant<torch::enumtype::kNone, torch::enumtype::kMean, torch::enumtype::kSum>;
LossReduction ParseLossReduction(Napi::Env env, Napi::Value val);

std::vector<torch::indexing::TensorIndex> ParseTensorIndexList(Napi::Env env, Napi::Value val);

at::Scalar JSNumberToScalar(Napi::Value val);

}  // namespace node_torch
