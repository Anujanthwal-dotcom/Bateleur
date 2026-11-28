#include "ops_nn_extra.hpp"
#include "tensor_wrap.hpp"
#include "utils.hpp"

#include <optional>
#include <vector>

namespace node_torch {

namespace {

torch::Tensor UnwrapT(Napi::Env env, Napi::Value val) {
  return TensorWrap::FromJS(env, val)->tensor();
}

torch::Tensor OptT(Napi::Env env, Napi::Value val) {
  if (val.IsUndefined() || val.IsNull()) return torch::Tensor();
  return UnwrapT(env, val);
}

std::vector<int64_t> ParseIntOrArray(Napi::Env env, Napi::Value val, int64_t dims, int64_t defVal,
                                     const char* name) {
  if (val.IsUndefined() || val.IsNull()) {
    return std::vector<int64_t>(static_cast<size_t>(dims), defVal);
  }
  if (val.IsNumber()) {
    return std::vector<int64_t>(static_cast<size_t>(dims), val.As<Napi::Number>().Int64Value());
  }
  return ParseIntVector(env, val, name);
}

std::vector<torch::Tensor> ParseTensorList(Napi::Env env, Napi::Value val) {
  Napi::Array arr = val.As<Napi::Array>();
  std::vector<torch::Tensor> out;
  out.reserve(arr.Length());
  for (uint32_t i = 0; i < arr.Length(); ++i) {
    out.push_back(UnwrapT(env, arr.Get(i)));
  }
  return out;
}

Napi::Value Conv1d(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto weight = UnwrapT(env, info[1]);
    auto bias = info.Length() > 2 ? OptT(env, info[2]) : torch::Tensor();
    auto stride = ParseIntOrArray(env, info.Length() > 3 ? info[3] : env.Undefined(), 1, 1, "stride");
    auto padding =
        ParseIntOrArray(env, info.Length() > 4 ? info[4] : env.Undefined(), 1, 0, "padding");
    auto dilation =
        ParseIntOrArray(env, info.Length() > 5 ? info[5] : env.Undefined(), 1, 1, "dilation");
    const int64_t groups =
        (info.Length() > 6 && info[6].IsNumber()) ? info[6].As<Napi::Number>().Int64Value() : 1;
    return TensorWrap::Wrap(
        env, torch::conv1d(input, weight, bias, stride, padding, dilation, groups));
  });
}

Napi::Value Conv2d(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto weight = UnwrapT(env, info[1]);
    auto bias = info.Length() > 2 ? OptT(env, info[2]) : torch::Tensor();
    auto stride = ParseIntOrArray(env, info.Length() > 3 ? info[3] : env.Undefined(), 2, 1, "stride");
    auto padding =
        ParseIntOrArray(env, info.Length() > 4 ? info[4] : env.Undefined(), 2, 0, "padding");
    auto dilation =
        ParseIntOrArray(env, info.Length() > 5 ? info[5] : env.Undefined(), 2, 1, "dilation");
    const int64_t groups =
        (info.Length() > 6 && info[6].IsNumber()) ? info[6].As<Napi::Number>().Int64Value() : 1;
    return TensorWrap::Wrap(
        env, torch::conv2d(input, weight, bias, stride, padding, dilation, groups));
  });
}

Napi::Value Conv3d(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto weight = UnwrapT(env, info[1]);
    auto bias = info.Length() > 2 ? OptT(env, info[2]) : torch::Tensor();
    auto stride = ParseIntOrArray(env, info.Length() > 3 ? info[3] : env.Undefined(), 3, 1, "stride");
    auto padding =
        ParseIntOrArray(env, info.Length() > 4 ? info[4] : env.Undefined(), 3, 0, "padding");
    auto dilation =
        ParseIntOrArray(env, info.Length() > 5 ? info[5] : env.Undefined(), 3, 1, "dilation");
    const int64_t groups =
        (info.Length() > 6 && info[6].IsNumber()) ? info[6].As<Napi::Number>().Int64Value() : 1;
    return TensorWrap::Wrap(
        env, torch::conv3d(input, weight, bias, stride, padding, dilation, groups));
  });
}

Napi::Value MaxPool1d(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto kernel = ParseIntOrArray(env, info[1], 1, 1, "kernelSize");
    auto stride =
        (info.Length() > 2 && !info[2].IsUndefined() && !info[2].IsNull())
            ? ParseIntOrArray(env, info[2], 1, 1, "stride")
            : kernel;
    auto padding =
        ParseIntOrArray(env, info.Length() > 3 ? info[3] : env.Undefined(), 1, 0, "padding");
    auto dilation =
        ParseIntOrArray(env, info.Length() > 4 ? info[4] : env.Undefined(), 1, 1, "dilation");
    const bool ceilMode =
        info.Length() > 5 && info[5].IsBoolean() && info[5].As<Napi::Boolean>().Value();
    return TensorWrap::Wrap(
        env, torch::max_pool1d(input, kernel, stride, padding, dilation, ceilMode));
  });
}

Napi::Value MaxPool2d(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto kernel = ParseIntOrArray(env, info[1], 2, 1, "kernelSize");
    auto stride =
        (info.Length() > 2 && !info[2].IsUndefined() && !info[2].IsNull())
            ? ParseIntOrArray(env, info[2], 2, 1, "stride")
            : kernel;
    auto padding =
        ParseIntOrArray(env, info.Length() > 3 ? info[3] : env.Undefined(), 2, 0, "padding");
    auto dilation =
        ParseIntOrArray(env, info.Length() > 4 ? info[4] : env.Undefined(), 2, 1, "dilation");
    const bool ceilMode =
        info.Length() > 5 && info[5].IsBoolean() && info[5].As<Napi::Boolean>().Value();
    return TensorWrap::Wrap(
        env, torch::max_pool2d(input, kernel, stride, padding, dilation, ceilMode));
  });
}

Napi::Value AvgPool1d(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto kernel = ParseIntOrArray(env, info[1], 1, 1, "kernelSize");
    auto stride =
        (info.Length() > 2 && !info[2].IsUndefined() && !info[2].IsNull())
            ? ParseIntOrArray(env, info[2], 1, 1, "stride")
            : kernel;
    auto padding =
        ParseIntOrArray(env, info.Length() > 3 ? info[3] : env.Undefined(), 1, 0, "padding");
    const bool ceilMode =
        info.Length() > 4 && info[4].IsBoolean() && info[4].As<Napi::Boolean>().Value();
    const bool countIncludePad =
        !(info.Length() > 5 && info[5].IsBoolean() && !info[5].As<Napi::Boolean>().Value());
    return TensorWrap::Wrap(
        env, torch::avg_pool1d(input, kernel, stride, padding, ceilMode, countIncludePad));
  });
}

Napi::Value AvgPool2d(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto kernel = ParseIntOrArray(env, info[1], 2, 1, "kernelSize");
    auto stride =
        (info.Length() > 2 && !info[2].IsUndefined() && !info[2].IsNull())
            ? ParseIntOrArray(env, info[2], 2, 1, "stride")
            : kernel;
    auto padding =
        ParseIntOrArray(env, info.Length() > 3 ? info[3] : env.Undefined(), 2, 0, "padding");
    const bool ceilMode =
        info.Length() > 4 && info[4].IsBoolean() && info[4].As<Napi::Boolean>().Value();
    const bool countIncludePad =
        !(info.Length() > 5 && info[5].IsBoolean() && !info[5].As<Napi::Boolean>().Value());
    return TensorWrap::Wrap(
        env, torch::avg_pool2d(input, kernel, stride, padding, ceilMode, countIncludePad));
  });
}

Napi::Value AdaptiveAvgPool2d(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto outputSize = ParseIntOrArray(env, info[1], 2, 1, "outputSize");
    return TensorWrap::Wrap(env, torch::adaptive_avg_pool2d(input, outputSize));
  });
}

Napi::Value AdaptiveMaxPool2d(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto outputSize = ParseIntOrArray(env, info[1], 2, 1, "outputSize");
    auto res = torch::adaptive_max_pool2d(input, outputSize);
    Napi::Object out = Napi::Object::New(env);
    out.Set("values", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("indices", TensorWrap::Wrap(env, std::get<1>(res)));
    return out;
  });
}

Napi::Value BatchNorm(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto runningMean = OptT(env, info[1]);
    auto runningVar = OptT(env, info[2]);
    auto weight = OptT(env, info[3]);
    auto bias = OptT(env, info[4]);
    const bool training =
        info.Length() > 5 && info[5].IsBoolean() && info[5].As<Napi::Boolean>().Value();
    const double momentum =
        (info.Length() > 6 && info[6].IsNumber()) ? info[6].As<Napi::Number>().DoubleValue() : 0.1;
    const double eps =
        (info.Length() > 7 && info[7].IsNumber()) ? info[7].As<Napi::Number>().DoubleValue() : 1e-5;
    return TensorWrap::Wrap(
        env, torch::batch_norm(input, weight, bias, runningMean, runningVar, training, momentum,
                               eps, true));
  });
}

Napi::Value GroupNorm(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    const int64_t numGroups = info[1].As<Napi::Number>().Int64Value();
    auto weight = info.Length() > 2 ? OptT(env, info[2]) : torch::Tensor();
    auto bias = info.Length() > 3 ? OptT(env, info[3]) : torch::Tensor();
    const double eps =
        (info.Length() > 4 && info[4].IsNumber()) ? info[4].As<Napi::Number>().DoubleValue() : 1e-5;
    return TensorWrap::Wrap(env, torch::group_norm(input, numGroups, weight, bias, eps, true));
  });
}

Napi::Value ScaledDotProductAttention(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto query = UnwrapT(env, info[0]);
    auto key = UnwrapT(env, info[1]);
    auto value = UnwrapT(env, info[2]);
    auto attnMask = info.Length() > 3 ? OptT(env, info[3]) : torch::Tensor();
    const double dropoutP =
        (info.Length() > 4 && info[4].IsNumber()) ? info[4].As<Napi::Number>().DoubleValue() : 0.0;
    const bool isCausal =
        info.Length() > 5 && info[5].IsBoolean() && info[5].As<Napi::Boolean>().Value();
    c10::optional<double> scale =
        (info.Length() > 6 && info[6].IsNumber())
            ? c10::optional<double>(info[6].As<Napi::Number>().DoubleValue())
            : c10::nullopt;
    c10::optional<torch::Tensor> optMask =
        attnMask.defined() ? c10::optional<torch::Tensor>(attnMask) : c10::nullopt;
    return TensorWrap::Wrap(
        env, torch::scaled_dot_product_attention(query, key, value, optMask, dropoutP, isCausal,
                                                 scale));
  });
}

Napi::Value Lstm(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto hx = ParseTensorList(env, info[1]);
    auto params = ParseTensorList(env, info[2]);
    const bool hasBiases = info[3].As<Napi::Boolean>().Value();
    const int64_t numLayers = info[4].As<Napi::Number>().Int64Value();
    const double dropout = info[5].As<Napi::Number>().DoubleValue();
    const bool train = info[6].As<Napi::Boolean>().Value();
    const bool bidirectional = info[7].As<Napi::Boolean>().Value();
    const bool batchFirst = info[8].As<Napi::Boolean>().Value();

    auto res = torch::lstm(input, hx, params, hasBiases, numLayers, dropout, train, bidirectional,
                           batchFirst);
    Napi::Object out = Napi::Object::New(env);
    out.Set("output", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("hn", TensorWrap::Wrap(env, std::get<1>(res)));
    out.Set("cn", TensorWrap::Wrap(env, std::get<2>(res)));
    return out;
  });
}

Napi::Value Gru(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto hx = UnwrapT(env, info[1]);
    auto params = ParseTensorList(env, info[2]);
    const bool hasBiases = info[3].As<Napi::Boolean>().Value();
    const int64_t numLayers = info[4].As<Napi::Number>().Int64Value();
    const double dropout = info[5].As<Napi::Number>().DoubleValue();
    const bool train = info[6].As<Napi::Boolean>().Value();
    const bool bidirectional = info[7].As<Napi::Boolean>().Value();
    const bool batchFirst = info[8].As<Napi::Boolean>().Value();

    auto res = torch::gru(input, hx, params, hasBiases, numLayers, dropout, train, bidirectional,
                          batchFirst);
    Napi::Object out = Napi::Object::New(env);
    out.Set("output", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("hn", TensorWrap::Wrap(env, std::get<1>(res)));
    return out;
  });
}

Napi::Value LstmCell(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto hx = ParseTensorList(env, info[1]);
    auto wIh = UnwrapT(env, info[2]);
    auto wHh = UnwrapT(env, info[3]);
    auto bIh = info.Length() > 4 ? OptT(env, info[4]) : torch::Tensor();
    auto bHh = info.Length() > 5 ? OptT(env, info[5]) : torch::Tensor();
    auto res = torch::lstm_cell(input, hx, wIh, wHh, bIh, bHh);
    Napi::Array out = Napi::Array::New(env, 2);
    out.Set(uint32_t(0), TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set(uint32_t(1), TensorWrap::Wrap(env, std::get<1>(res)));
    return out;
  });
}

Napi::Value GruCell(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapT(env, info[0]);
    auto hx = UnwrapT(env, info[1]);
    auto wIh = UnwrapT(env, info[2]);
    auto wHh = UnwrapT(env, info[3]);
    auto bIh = info.Length() > 4 ? OptT(env, info[4]) : torch::Tensor();
    auto bHh = info.Length() > 5 ? OptT(env, info[5]) : torch::Tensor();
    return TensorWrap::Wrap(env, torch::gru_cell(input, hx, wIh, wHh, bIh, bHh));
  });
}

}  // namespace

void RegisterOpsNNExtra(Napi::Env env, Napi::Object exports) {
  auto reg = [&](const char* name, Napi::Function::Callback fn) {
    exports.Set(name, Napi::Function::New(env, fn, name));
  };

  reg("conv1d", Conv1d);
  reg("conv2d", Conv2d);
  reg("conv3d", Conv3d);
  reg("maxPool1d", MaxPool1d);
  reg("maxPool2d", MaxPool2d);
  reg("avgPool1d", AvgPool1d);
  reg("avgPool2d", AvgPool2d);
  reg("adaptiveAvgPool2d", AdaptiveAvgPool2d);
  reg("adaptiveMaxPool2d", AdaptiveMaxPool2d);
  reg("batchNorm", BatchNorm);
  reg("groupNorm", GroupNorm);
  reg("scaledDotProductAttention", ScaledDotProductAttention);
  reg("lstm", Lstm);
  reg("gru", Gru);
  reg("lstmCell", LstmCell);
  reg("gruCell", GruCell);
}

}  // namespace node_torch
