#include "ops.hpp"
#include "tensor_wrap.hpp"
#include "utils.hpp"

#include <optional>
#include <vector>

namespace node_torch {

namespace F = torch::nn::functional;

namespace {

bool HasExplicitDtype(Napi::Value optsVal) {
  if (!optsVal.IsObject() || optsVal.IsNull()) return false;
  Napi::Object obj = optsVal.As<Napi::Object>();
  return obj.Has("dtype") && !obj.Get("dtype").IsUndefined() && !obj.Get("dtype").IsNull();
}

torch::Tensor UnwrapTensor(Napi::Env env, Napi::Value val) {
  return TensorWrap::FromJS(env, val)->tensor();
}

torch::Tensor OptionalTensor(Napi::Env env, Napi::Value val) {
  if (val.IsUndefined() || val.IsNull()) return torch::Tensor();
  return UnwrapTensor(env, val);
}

// --- Factories ---

Napi::Value TensorFactory(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    Napi::Value optsVal = info.Length() > 1 ? info[1] : env.Undefined();
    const auto opts = ParseTensorOptions(env, optsVal, torch::TensorOptions().dtype(torch::kFloat32));
    return TensorWrap::Wrap(env, TensorFromJS(env, info[0], opts, HasExplicitDtype(optsVal)));
  });
}

Napi::Value Zeros(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const auto shape = ParseIntVector(env, info[0]);
    const auto opts = ParseTensorOptions(env, info.Length() > 1 ? info[1] : env.Undefined(),
                                         torch::TensorOptions().dtype(torch::kFloat32));
    return TensorWrap::Wrap(env, torch::zeros(shape, opts));
  });
}

Napi::Value Ones(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const auto shape = ParseIntVector(env, info[0]);
    const auto opts = ParseTensorOptions(env, info.Length() > 1 ? info[1] : env.Undefined(),
                                         torch::TensorOptions().dtype(torch::kFloat32));
    return TensorWrap::Wrap(env, torch::ones(shape, opts));
  });
}

Napi::Value Empty(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const auto shape = ParseIntVector(env, info[0]);
    const auto opts = ParseTensorOptions(env, info.Length() > 1 ? info[1] : env.Undefined(),
                                         torch::TensorOptions().dtype(torch::kFloat32));
    return TensorWrap::Wrap(env, torch::empty(shape, opts));
  });
}

Napi::Value Full(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const auto shape = ParseIntVector(env, info[0]);
    const double fillVal = info[1].As<Napi::Number>().DoubleValue();
    const auto opts = ParseTensorOptions(env, info.Length() > 2 ? info[2] : env.Undefined(),
                                         torch::TensorOptions().dtype(torch::kFloat32));
    return TensorWrap::Wrap(env, torch::full(shape, fillVal, opts));
  });
}

Napi::Value Arange(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const double start = info[0].As<Napi::Number>().DoubleValue();
    const double end = info[1].As<Napi::Number>().DoubleValue();
    const double step = (info.Length() > 2 && info[2].IsNumber())
                            ? info[2].As<Napi::Number>().DoubleValue()
                            : 1.0;
    Napi::Value optsVal = info.Length() > 3 ? info[3] : env.Undefined();
    const bool allInt = (std::trunc(start) == start) && (std::trunc(end) == end) && (std::trunc(step) == step);
    const auto defaults = torch::TensorOptions().dtype(allInt ? torch::kInt64 : torch::kFloat32);
    const auto opts = ParseTensorOptions(env, optsVal, defaults);
    return TensorWrap::Wrap(env, torch::arange(start, end, step, opts));
  });
}

Napi::Value Linspace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const double start = info[0].As<Napi::Number>().DoubleValue();
    const double end = info[1].As<Napi::Number>().DoubleValue();
    const int64_t steps = info[2].As<Napi::Number>().Int64Value();
    const auto opts = ParseTensorOptions(env, info.Length() > 3 ? info[3] : env.Undefined(),
                                         torch::TensorOptions().dtype(torch::kFloat32));
    return TensorWrap::Wrap(env, torch::linspace(start, end, steps, opts));
  });
}

Napi::Value Eye(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const int64_t n = info[0].As<Napi::Number>().Int64Value();
    const int64_t m = (info.Length() > 1 && info[1].IsNumber())
                          ? info[1].As<Napi::Number>().Int64Value()
                          : n;
    const auto opts = ParseTensorOptions(env, info.Length() > 2 ? info[2] : env.Undefined(),
                                         torch::TensorOptions().dtype(torch::kFloat32));
    return TensorWrap::Wrap(env, torch::eye(n, m, opts));
  });
}

Napi::Value Rand(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const auto shape = ParseIntVector(env, info[0]);
    const auto opts = ParseTensorOptions(env, info.Length() > 1 ? info[1] : env.Undefined(),
                                         torch::TensorOptions().dtype(torch::kFloat32));
    return TensorWrap::Wrap(env, torch::rand(shape, opts));
  });
}

Napi::Value Randn(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const auto shape = ParseIntVector(env, info[0]);
    const auto opts = ParseTensorOptions(env, info.Length() > 1 ? info[1] : env.Undefined(),
                                         torch::TensorOptions().dtype(torch::kFloat32));
    return TensorWrap::Wrap(env, torch::randn(shape, opts));
  });
}

Napi::Value Randint(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const int64_t low = info[0].As<Napi::Number>().Int64Value();
    const int64_t high = info[1].As<Napi::Number>().Int64Value();
    const auto shape = ParseIntVector(env, info[2]);
    const auto opts = ParseTensorOptions(env, info.Length() > 3 ? info[3] : env.Undefined(),
                                         torch::TensorOptions().dtype(torch::kInt64));
    return TensorWrap::Wrap(env, torch::randint(low, high, shape, opts));
  });
}

Napi::Value ZerosLike(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::zeros_like(UnwrapTensor(env, info[0])));
  });
}

Napi::Value OnesLike(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::ones_like(UnwrapTensor(env, info[0])));
  });
}

Napi::Value RandnLike(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::randn_like(UnwrapTensor(env, info[0])));
  });
}

// --- Shape & Indexing ---

Napi::Value Reshape(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::reshape(UnwrapTensor(env, info[0]), ParseIntVector(env, info[1])));
  });
}

Napi::Value View(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, UnwrapTensor(env, info[0]).view(ParseIntVector(env, info[1])));
  });
}

Napi::Value Transpose(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const int64_t d0 = info[1].As<Napi::Number>().Int64Value();
    const int64_t d1 = info[2].As<Napi::Number>().Int64Value();
    return TensorWrap::Wrap(env, torch::transpose(UnwrapTensor(env, info[0]), d0, d1));
  });
}

Napi::Value Permute(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, UnwrapTensor(env, info[0]).permute(ParseIntVector(env, info[1], "dims")));
  });
}

Napi::Value Squeeze(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    if (info.Length() > 1 && info[1].IsNumber()) {
      return TensorWrap::Wrap(env, torch::squeeze(t, info[1].As<Napi::Number>().Int64Value()));
    }
    return TensorWrap::Wrap(env, torch::squeeze(t));
  });
}

Napi::Value Unsqueeze(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::unsqueeze(UnwrapTensor(env, info[0]), info[1].As<Napi::Number>().Int64Value()));
  });
}

Napi::Value Flatten(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const int64_t startDim = (info.Length() > 1 && info[1].IsNumber())
                                 ? info[1].As<Napi::Number>().Int64Value()
                                 : 0;
    const int64_t endDim = (info.Length() > 2 && info[2].IsNumber())
                               ? info[2].As<Napi::Number>().Int64Value()
                               : -1;
    return TensorWrap::Wrap(env, torch::flatten(UnwrapTensor(env, info[0]), startDim, endDim));
  });
}

Napi::Value Cat(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    Napi::Array arr = info[0].As<Napi::Array>();
    std::vector<torch::Tensor> tensors;
    tensors.reserve(arr.Length());
    for (uint32_t i = 0; i < arr.Length(); ++i) {
      tensors.push_back(UnwrapTensor(env, arr.Get(i)));
    }
    const int64_t dim = (info.Length() > 1 && info[1].IsNumber())
                            ? info[1].As<Napi::Number>().Int64Value()
                            : 0;
    return TensorWrap::Wrap(env, torch::cat(tensors, dim));
  });
}

Napi::Value Stack(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    Napi::Array arr = info[0].As<Napi::Array>();
    std::vector<torch::Tensor> tensors;
    tensors.reserve(arr.Length());
    for (uint32_t i = 0; i < arr.Length(); ++i) {
      tensors.push_back(UnwrapTensor(env, arr.Get(i)));
    }
    const int64_t dim = (info.Length() > 1 && info[1].IsNumber())
                            ? info[1].As<Napi::Number>().Int64Value()
                            : 0;
    return TensorWrap::Wrap(env, torch::stack(tensors, dim));
  });
}

Napi::Value Split(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    const int64_t dim = (info.Length() > 2 && info[2].IsNumber())
                            ? info[2].As<Napi::Number>().Int64Value()
                            : 0;
    std::vector<torch::Tensor> parts;
    if (info[1].IsArray()) {
      parts = torch::split_with_sizes(t, ParseIntVector(env, info[1], "splitSizes"), dim);
    } else {
      parts = torch::split(t, info[1].As<Napi::Number>().Int64Value(), dim);
    }
    Napi::Array out = Napi::Array::New(env, parts.size());
    for (size_t i = 0; i < parts.size(); ++i) {
      out.Set(static_cast<uint32_t>(i), TensorWrap::Wrap(env, parts[i]));
    }
    return out;
  });
}

Napi::Value Chunk(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    const int64_t chunks = info[1].As<Napi::Number>().Int64Value();
    const int64_t dim = (info.Length() > 2 && info[2].IsNumber())
                            ? info[2].As<Napi::Number>().Int64Value()
                            : 0;
    auto parts = torch::chunk(t, chunks, dim);
    Napi::Array out = Napi::Array::New(env, parts.size());
    for (size_t i = 0; i < parts.size(); ++i) {
      out.Set(static_cast<uint32_t>(i), TensorWrap::Wrap(env, parts[i]));
    }
    return out;
  });
}

Napi::Value Slice(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    const int64_t dim = info[1].As<Napi::Number>().Int64Value();
    c10::optional<int64_t> start =
        (info.Length() > 2 && info[2].IsNumber()) ? c10::optional<int64_t>(info[2].As<Napi::Number>().Int64Value())
                                                  : c10::nullopt;
    c10::optional<int64_t> end =
        (info.Length() > 3 && info[3].IsNumber()) ? c10::optional<int64_t>(info[3].As<Napi::Number>().Int64Value())
                                                  : c10::nullopt;
    const int64_t step = (info.Length() > 4 && info[4].IsNumber())
                             ? info[4].As<Napi::Number>().Int64Value()
                             : 1;
    return TensorWrap::Wrap(env, t.slice(dim, start, end, step));
  });
}

Napi::Value Select(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, UnwrapTensor(env, info[0]).select(info[1].As<Napi::Number>().Int64Value(),
                                               info[2].As<Napi::Number>().Int64Value()));
  });
}

Napi::Value IndexSelect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::index_select(UnwrapTensor(env, info[0]),
                                 info[1].As<Napi::Number>().Int64Value(),
                                 UnwrapTensor(env, info[2])));
  });
}

Napi::Value Gather(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::gather(UnwrapTensor(env, info[0]),
                           info[1].As<Napi::Number>().Int64Value(),
                           UnwrapTensor(env, info[2])));
  });
}

Napi::Value Narrow(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::narrow(UnwrapTensor(env, info[0]),
                           info[1].As<Napi::Number>().Int64Value(),
                           info[2].As<Napi::Number>().Int64Value(),
                           info[3].As<Napi::Number>().Int64Value()));
  });
}

Napi::Value Expand(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, UnwrapTensor(env, info[0]).expand(ParseIntVector(env, info[1], "sizes")));
  });
}

Napi::Value Repeat(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, UnwrapTensor(env, info[0]).repeat(ParseIntVector(env, info[1], "repeats")));
  });
}

Napi::Value Where(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::where(UnwrapTensor(env, info[0]),
                          UnwrapTensor(env, info[1]),
                          UnwrapTensor(env, info[2])));
  });
}

Napi::Value MaskedFill(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, UnwrapTensor(env, info[0]).masked_fill(
                 UnwrapTensor(env, info[1]),
                 at::Scalar(info[2].As<Napi::Number>().DoubleValue())));
  });
}

Napi::Value Transpose2D(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, UnwrapTensor(env, info[0]).t());
  });
}

// --- Math & Linalg ---

Napi::Value Add(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapTensor(env, info[0]);
    const double alpha = (info.Length() > 2 && info[2].IsNumber())
                             ? info[2].As<Napi::Number>().DoubleValue()
                             : 1.0;
    if (info[1].IsNumber()) {
      return TensorWrap::Wrap(env, torch::add(a, info[1].As<Napi::Number>().DoubleValue(), alpha));
    }
    return TensorWrap::Wrap(env, torch::add(a, UnwrapTensor(env, info[1]), alpha));
  });
}

Napi::Value Sub(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapTensor(env, info[0]);
    const double alpha = (info.Length() > 2 && info[2].IsNumber())
                             ? info[2].As<Napi::Number>().DoubleValue()
                             : 1.0;
    if (info[1].IsNumber()) {
      return TensorWrap::Wrap(env, torch::sub(a, info[1].As<Napi::Number>().DoubleValue(), alpha));
    }
    return TensorWrap::Wrap(env, torch::sub(a, UnwrapTensor(env, info[1]), alpha));
  });
}

Napi::Value Mul(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapTensor(env, info[0]);
    if (info[1].IsNumber()) {
      return TensorWrap::Wrap(env, torch::mul(a, info[1].As<Napi::Number>().DoubleValue()));
    }
    return TensorWrap::Wrap(env, torch::mul(a, UnwrapTensor(env, info[1])));
  });
}

Napi::Value Div(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapTensor(env, info[0]);
    if (info[1].IsNumber()) {
      return TensorWrap::Wrap(env, torch::div(a, info[1].As<Napi::Number>().DoubleValue()));
    }
    return TensorWrap::Wrap(env, torch::div(a, UnwrapTensor(env, info[1])));
  });
}

Napi::Value Pow(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapTensor(env, info[0]);
    if (info[1].IsNumber()) {
      return TensorWrap::Wrap(env, torch::pow(a, info[1].As<Napi::Number>().DoubleValue()));
    }
    return TensorWrap::Wrap(env, torch::pow(a, UnwrapTensor(env, info[1])));
  });
}

Napi::Value Neg(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::neg(UnwrapTensor(env, info[0])));
  });
}

Napi::Value Abs(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::abs(UnwrapTensor(env, info[0])));
  });
}

Napi::Value Exp(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::exp(UnwrapTensor(env, info[0])));
  });
}

Napi::Value Log(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::log(UnwrapTensor(env, info[0])));
  });
}

Napi::Value Sqrt(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::sqrt(UnwrapTensor(env, info[0])));
  });
}

Napi::Value Clamp(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    c10::optional<at::Scalar> minVal = c10::nullopt;
    c10::optional<at::Scalar> maxVal = c10::nullopt;
    if (info.Length() > 1 && info[1].IsNumber()) {
      minVal = at::Scalar(info[1].As<Napi::Number>().DoubleValue());
    }
    if (info.Length() > 2 && info[2].IsNumber()) {
      maxVal = at::Scalar(info[2].As<Napi::Number>().DoubleValue());
    }
    return TensorWrap::Wrap(env, torch::clamp(UnwrapTensor(env, info[0]), minVal, maxVal));
  });
}

#define DEFINE_CMP_OP(Name, TorchFn)                                                 \
  Napi::Value Name(const Napi::CallbackInfo& info) {                                 \
    Napi::Env env = info.Env();                                                      \
    return RunTorch(env, [&]() {                                                     \
      auto a = UnwrapTensor(env, info[0]);                                           \
      if (info[1].IsNumber()) {                                                      \
        return TensorWrap::Wrap(                                                     \
            env, torch::TorchFn(a, info[1].As<Napi::Number>().DoubleValue()));       \
      }                                                                              \
      return TensorWrap::Wrap(env, torch::TorchFn(a, UnwrapTensor(env, info[1])));   \
    });                                                                              \
  }

DEFINE_CMP_OP(Eq, eq)
DEFINE_CMP_OP(Ne, ne)
DEFINE_CMP_OP(Lt, lt)
DEFINE_CMP_OP(Le, le)
DEFINE_CMP_OP(Gt, gt)
DEFINE_CMP_OP(Ge, ge)

#undef DEFINE_CMP_OP

Napi::Value Matmul(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::matmul(UnwrapTensor(env, info[0]), UnwrapTensor(env, info[1])));
  });
}

Napi::Value Mm(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::mm(UnwrapTensor(env, info[0]), UnwrapTensor(env, info[1])));
  });
}

Napi::Value Bmm(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::bmm(UnwrapTensor(env, info[0]), UnwrapTensor(env, info[1])));
  });
}

Napi::Value Dot(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::dot(UnwrapTensor(env, info[0]), UnwrapTensor(env, info[1])));
  });
}

// --- Reductions ---

Napi::Value Sum(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    if (info.Length() <= 1 || info[1].IsUndefined() || info[1].IsNull()) {
      return TensorWrap::Wrap(env, torch::sum(t));
    }
    const bool keepdim = info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
    if (info[1].IsArray()) {
      return TensorWrap::Wrap(env, torch::sum(t, ParseIntVector(env, info[1], "dim"), keepdim));
    }
    return TensorWrap::Wrap(env, torch::sum(t, info[1].As<Napi::Number>().Int64Value(), keepdim));
  });
}

Napi::Value Mean(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    if (info.Length() <= 1 || info[1].IsUndefined() || info[1].IsNull()) {
      return TensorWrap::Wrap(env, torch::mean(t));
    }
    const bool keepdim = info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
    if (info[1].IsArray()) {
      return TensorWrap::Wrap(env, torch::mean(t, ParseIntVector(env, info[1], "dim"), keepdim));
    }
    return TensorWrap::Wrap(env, torch::mean(t, info[1].As<Napi::Number>().Int64Value(), keepdim));
  });
}

Napi::Value Prod(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    if (info.Length() <= 1 || info[1].IsUndefined() || info[1].IsNull()) {
      return TensorWrap::Wrap(env, torch::prod(t));
    }
    const bool keepdim = info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
    return TensorWrap::Wrap(env, torch::prod(t, info[1].As<Napi::Number>().Int64Value(), keepdim));
  });
}

Napi::Value Max(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() -> Napi::Value {
    auto t = UnwrapTensor(env, info[0]);
    if (info.Length() <= 1 || info[1].IsUndefined() || info[1].IsNull()) {
      return TensorWrap::Wrap(env, torch::max(t));
    }
    const int64_t dim = info[1].As<Napi::Number>().Int64Value();
    const bool keepdim = info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
    auto res = torch::max(t, dim, keepdim);
    Napi::Object out = Napi::Object::New(env);
    out.Set("values", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("indices", TensorWrap::Wrap(env, std::get<1>(res)));
    return out;
  });
}

Napi::Value Min(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() -> Napi::Value {
    auto t = UnwrapTensor(env, info[0]);
    if (info.Length() <= 1 || info[1].IsUndefined() || info[1].IsNull()) {
      return TensorWrap::Wrap(env, torch::min(t));
    }
    const int64_t dim = info[1].As<Napi::Number>().Int64Value();
    const bool keepdim = info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
    auto res = torch::min(t, dim, keepdim);
    Napi::Object out = Napi::Object::New(env);
    out.Set("values", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("indices", TensorWrap::Wrap(env, std::get<1>(res)));
    return out;
  });
}

Napi::Value Argmax(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    if (info.Length() <= 1 || info[1].IsUndefined() || info[1].IsNull()) {
      return TensorWrap::Wrap(env, torch::argmax(t));
    }
    const int64_t dim = info[1].As<Napi::Number>().Int64Value();
    const bool keepdim = info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
    return TensorWrap::Wrap(env, torch::argmax(t, dim, keepdim));
  });
}

Napi::Value Argmin(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    if (info.Length() <= 1 || info[1].IsUndefined() || info[1].IsNull()) {
      return TensorWrap::Wrap(env, torch::argmin(t));
    }
    const int64_t dim = info[1].As<Napi::Number>().Int64Value();
    const bool keepdim = info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
    return TensorWrap::Wrap(env, torch::argmin(t, dim, keepdim));
  });
}

Napi::Value Std(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    const bool unbiased = !(info.Length() > 2 && info[2].IsBoolean() && !info[2].As<Napi::Boolean>().Value());
    if (info.Length() <= 1 || info[1].IsUndefined() || info[1].IsNull()) {
      return TensorWrap::Wrap(env, t.std(unbiased));
    }
    const bool keepdim = info.Length() > 3 && info[3].IsBoolean() && info[3].As<Napi::Boolean>().Value();
    const std::vector<int64_t> dims = info[1].IsArray()
                                          ? ParseIntVector(env, info[1], "dim")
                                          : std::vector<int64_t>{info[1].As<Napi::Number>().Int64Value()};
    return TensorWrap::Wrap(env, t.std(dims, at::Scalar(unbiased ? 1 : 0), keepdim));
  });
}

Napi::Value Var(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapTensor(env, info[0]);
    const bool unbiased = !(info.Length() > 2 && info[2].IsBoolean() && !info[2].As<Napi::Boolean>().Value());
    if (info.Length() <= 1 || info[1].IsUndefined() || info[1].IsNull()) {
      return TensorWrap::Wrap(env, t.var(unbiased));
    }
    const bool keepdim = info.Length() > 3 && info[3].IsBoolean() && info[3].As<Napi::Boolean>().Value();
    const std::vector<int64_t> dims = info[1].IsArray()
                                          ? ParseIntVector(env, info[1], "dim")
                                          : std::vector<int64_t>{info[1].As<Napi::Number>().Int64Value()};
    return TensorWrap::Wrap(env, t.var(dims, at::Scalar(unbiased ? 1 : 0), keepdim));
  });
}

// --- NN Functional Kernels ---

Napi::Value Linear(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapTensor(env, info[0]);
    auto weight = UnwrapTensor(env, info[1]);
    auto bias = info.Length() > 2 ? OptionalTensor(env, info[2]) : torch::Tensor();
    return TensorWrap::Wrap(env, F::linear(input, weight, bias));
  });
}

Napi::Value Embedding(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapTensor(env, info[0]);
    auto weight = UnwrapTensor(env, info[1]);
    int64_t paddingIdx = -1;
    if (info.Length() > 2 && info[2].IsNumber()) {
      paddingIdx = info[2].As<Napi::Number>().Int64Value();
    }
    return TensorWrap::Wrap(env, torch::embedding(weight, input, paddingIdx, false, false));
  });
}

Napi::Value LayerNorm(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapTensor(env, info[0]);
    auto normalizedShape = ParseIntVector(env, info[1], "normalizedShape");
    auto weight = info.Length() > 2 ? OptionalTensor(env, info[2]) : torch::Tensor();
    auto bias = info.Length() > 3 ? OptionalTensor(env, info[3]) : torch::Tensor();
    const double eps = (info.Length() > 4 && info[4].IsNumber())
                           ? info[4].As<Napi::Number>().DoubleValue()
                           : 1e-5;
    auto opts = F::LayerNormFuncOptions(normalizedShape).weight(weight).bias(bias).eps(eps);
    return TensorWrap::Wrap(env, F::layer_norm(input, opts));
  });
}

Napi::Value Dropout(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapTensor(env, info[0]);
    const double p = (info.Length() > 1 && info[1].IsNumber())
                         ? info[1].As<Napi::Number>().DoubleValue()
                         : 0.5;
    const bool training = (info.Length() > 2 && info[2].IsBoolean())
                              ? info[2].As<Napi::Boolean>().Value()
                              : true;
    return TensorWrap::Wrap(
        env, F::dropout(input, F::DropoutFuncOptions().p(p).training(training)));
  });
}

Napi::Value Relu(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::relu(UnwrapTensor(env, info[0])));
  });
}

Napi::Value LeakyRelu(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const double slope = (info.Length() > 1 && info[1].IsNumber())
                             ? info[1].As<Napi::Number>().DoubleValue()
                             : 0.01;
    return TensorWrap::Wrap(
        env, F::leaky_relu(UnwrapTensor(env, info[0]),
                           F::LeakyReLUFuncOptions().negative_slope(slope)));
  });
}

Napi::Value Gelu(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const std::string approx = (info.Length() > 1 && info[1].IsString())
                                   ? info[1].As<Napi::String>().Utf8Value()
                                   : "none";
    return TensorWrap::Wrap(env, torch::gelu(UnwrapTensor(env, info[0]), approx));
  });
}

Napi::Value Silu(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::silu(UnwrapTensor(env, info[0])));
  });
}

Napi::Value Sigmoid(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::sigmoid(UnwrapTensor(env, info[0])));
  });
}

Napi::Value Tanh(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::tanh(UnwrapTensor(env, info[0])));
  });
}

Napi::Value Softmax(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const int64_t dim = info[1].As<Napi::Number>().Int64Value();
    return TensorWrap::Wrap(
        env, F::softmax(UnwrapTensor(env, info[0]), F::SoftmaxFuncOptions(dim)));
  });
}

Napi::Value LogSoftmax(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const int64_t dim = info[1].As<Napi::Number>().Int64Value();
    return TensorWrap::Wrap(
        env, F::log_softmax(UnwrapTensor(env, info[0]), F::LogSoftmaxFuncOptions(dim)));
  });
}

Napi::Value MseLoss(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapTensor(env, info[0]);
    auto target = UnwrapTensor(env, info[1]);
    const auto red = ParseLossReduction(env, info.Length() > 2 ? info[2] : env.Undefined());
    return TensorWrap::Wrap(
        env, F::mse_loss(input, target, F::MSELossFuncOptions().reduction(red)));
  });
}

Napi::Value CrossEntropyLoss(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapTensor(env, info[0]);
    auto target = UnwrapTensor(env, info[1]);
    auto opts = F::CrossEntropyFuncOptions();
    if (info.Length() > 2 && info[2].IsObject() && !info[2].IsNull()) {
      Napi::Object o = info[2].As<Napi::Object>();
      if (o.Has("weight") && !o.Get("weight").IsUndefined() && !o.Get("weight").IsNull()) {
        opts.weight(UnwrapTensor(env, o.Get("weight")));
      }
      if (o.Has("ignoreIndex") && o.Get("ignoreIndex").IsNumber()) {
        opts.ignore_index(o.Get("ignoreIndex").As<Napi::Number>().Int64Value());
      }
      if (o.Has("reduction") && !o.Get("reduction").IsUndefined()) {
        opts.reduction(ParseLossReduction(env, o.Get("reduction")));
      }
      if (o.Has("labelSmoothing") && o.Get("labelSmoothing").IsNumber()) {
        opts.label_smoothing(o.Get("labelSmoothing").As<Napi::Number>().DoubleValue());
      }
    }
    return TensorWrap::Wrap(env, F::cross_entropy(input, target, opts));
  });
}

Napi::Value NllLoss(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapTensor(env, info[0]);
    auto target = UnwrapTensor(env, info[1]);
    auto opts = F::NLLLossFuncOptions();
    if (info.Length() > 2 && info[2].IsObject() && !info[2].IsNull()) {
      Napi::Object o = info[2].As<Napi::Object>();
      if (o.Has("weight") && !o.Get("weight").IsUndefined() && !o.Get("weight").IsNull()) {
        opts.weight(UnwrapTensor(env, o.Get("weight")));
      }
      if (o.Has("ignoreIndex") && o.Get("ignoreIndex").IsNumber()) {
        opts.ignore_index(o.Get("ignoreIndex").As<Napi::Number>().Int64Value());
      }
      if (o.Has("reduction") && !o.Get("reduction").IsUndefined()) {
        opts.reduction(ParseLossReduction(env, o.Get("reduction")));
      }
    }
    return TensorWrap::Wrap(env, F::nll_loss(input, target, opts));
  });
}

Napi::Value BceWithLogitsLoss(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto input = UnwrapTensor(env, info[0]);
    auto target = UnwrapTensor(env, info[1]);
    auto opts = F::BinaryCrossEntropyWithLogitsFuncOptions();
    if (info.Length() > 2 && info[2].IsObject() && !info[2].IsNull()) {
      Napi::Object o = info[2].As<Napi::Object>();
      if (o.Has("weight") && !o.Get("weight").IsUndefined() && !o.Get("weight").IsNull()) {
        opts.weight(UnwrapTensor(env, o.Get("weight")));
      }
      if (o.Has("posWeight") && !o.Get("posWeight").IsUndefined() && !o.Get("posWeight").IsNull()) {
        opts.pos_weight(UnwrapTensor(env, o.Get("posWeight")));
      }
      if (o.Has("reduction") && !o.Get("reduction").IsUndefined()) {
        opts.reduction(ParseLossReduction(env, o.Get("reduction")));
      }
    }
    return TensorWrap::Wrap(env, F::binary_cross_entropy_with_logits(input, target, opts));
  });
}

// --- Autograd & Global ---

Napi::Value IsGradEnabled(const Napi::CallbackInfo& info) {
  return Napi::Boolean::New(info.Env(), torch::GradMode::is_enabled());
}

Napi::Value SetGradEnabled(const Napi::CallbackInfo& info) {
  const bool prev = torch::GradMode::is_enabled();
  const bool mode = info[0].As<Napi::Boolean>().Value();
  torch::GradMode::set_enabled(mode);
  return Napi::Boolean::New(info.Env(), prev);
}

Napi::Value ManualSeed(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const uint64_t seed = static_cast<uint64_t>(info[0].As<Napi::Number>().Int64Value());
    torch::manual_seed(seed);
    return env.Undefined();
  });
}

Napi::Value CudaIsAvailable(const Napi::CallbackInfo& info) {
  return Napi::Boolean::New(info.Env(), torch::cuda::is_available());
}

Napi::Value CudaDeviceCount(const Napi::CallbackInfo& info) {
  return Napi::Number::New(info.Env(), static_cast<double>(torch::cuda::device_count()));
}

}  // namespace

void RegisterOps(Napi::Env env, Napi::Object exports) {
  auto reg = [&](const char* name, Napi::Function::Callback fn) {
    exports.Set(name, Napi::Function::New(env, fn, name));
  };

  // Factories
  reg("tensor", TensorFactory);
  reg("zeros", Zeros);
  reg("ones", Ones);
  reg("empty", Empty);
  reg("full", Full);
  reg("arange", Arange);
  reg("linspace", Linspace);
  reg("eye", Eye);
  reg("rand", Rand);
  reg("randn", Randn);
  reg("randint", Randint);
  reg("zerosLike", ZerosLike);
  reg("onesLike", OnesLike);
  reg("randnLike", RandnLike);

  // Shape & Indexing
  reg("reshape", Reshape);
  reg("view", View);
  reg("transpose", Transpose);
  reg("permute", Permute);
  reg("squeeze", Squeeze);
  reg("unsqueeze", Unsqueeze);
  reg("flatten", Flatten);
  reg("cat", Cat);
  reg("stack", Stack);
  reg("split", Split);
  reg("chunk", Chunk);
  reg("slice", Slice);
  reg("select", Select);
  reg("indexSelect", IndexSelect);
  reg("gather", Gather);
  reg("narrow", Narrow);
  reg("expand", Expand);
  reg("repeat", Repeat);
  reg("where", Where);
  reg("maskedFill", MaskedFill);
  reg("t", Transpose2D);

  // Math & Linalg
  reg("add", Add);
  reg("sub", Sub);
  reg("mul", Mul);
  reg("div", Div);
  reg("pow", Pow);
  reg("neg", Neg);
  reg("abs", Abs);
  reg("exp", Exp);
  reg("log", Log);
  reg("sqrt", Sqrt);
  reg("clamp", Clamp);
  reg("eq", Eq);
  reg("ne", Ne);
  reg("lt", Lt);
  reg("le", Le);
  reg("gt", Gt);
  reg("ge", Ge);
  reg("matmul", Matmul);
  reg("mm", Mm);
  reg("bmm", Bmm);
  reg("dot", Dot);

  // Reductions
  reg("sum", Sum);
  reg("mean", Mean);
  reg("prod", Prod);
  reg("max", Max);
  reg("min", Min);
  reg("argmax", Argmax);
  reg("argmin", Argmin);
  reg("std", Std);
  reg("var", Var);

  // NN Functional
  reg("linear", Linear);
  reg("embedding", Embedding);
  reg("layerNorm", LayerNorm);
  reg("dropout", Dropout);
  reg("relu", Relu);
  reg("leakyRelu", LeakyRelu);
  reg("gelu", Gelu);
  reg("silu", Silu);
  reg("sigmoid", Sigmoid);
  reg("tanh", Tanh);
  reg("softmax", Softmax);
  reg("logSoftmax", LogSoftmax);
  reg("mseLoss", MseLoss);
  reg("crossEntropyLoss", CrossEntropyLoss);
  reg("nllLoss", NllLoss);
  reg("bceWithLogitsLoss", BceWithLogitsLoss);

  // Autograd & Global
  reg("isGradEnabled", IsGradEnabled);
  reg("setGradEnabled", SetGradEnabled);
  reg("manualSeed", ManualSeed);
  reg("cudaIsAvailable", CudaIsAvailable);
  reg("cudaDeviceCount", CudaDeviceCount);
}

}  // namespace node_torch
