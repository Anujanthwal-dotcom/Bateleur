#include "tensor_wrap.hpp"
#include "utils.hpp"

#include <algorithm>
#include <optional>

namespace node_torch {

namespace {

int64_t ComputeTensorBytes(const torch::Tensor& t) {
  if (!t.defined()) return 0;
  return static_cast<int64_t>(t.numel()) * static_cast<int64_t>(t.element_size());
}

}  // namespace

Napi::Function TensorWrap::Init(Napi::Env env) {
  Napi::Function func = DefineClass(
      env, "NativeTensor",
      {
          InstanceMethod("shape", &TensorWrap::Shape),
          InstanceMethod("ndim", &TensorWrap::Ndim),
          InstanceMethod("numel", &TensorWrap::Numel),
          InstanceMethod("dtype", &TensorWrap::Dtype),
          InstanceMethod("device", &TensorWrap::Device),
          InstanceMethod("requiresGrad", &TensorWrap::RequiresGrad),
          InstanceMethod("setRequiresGrad", &TensorWrap::SetRequiresGrad),
          InstanceMethod("isLeaf", &TensorWrap::IsLeaf),
          InstanceMethod("hasGradFn", &TensorWrap::HasGradFn),
          InstanceMethod("grad", &TensorWrap::Grad),
          InstanceMethod("isDisposed", &TensorWrap::IsDisposed),
          InstanceMethod("dispose", &TensorWrap::Dispose),
          InstanceMethod("backward", &TensorWrap::Backward),
          InstanceMethod("retainGrad", &TensorWrap::RetainGrad),
          InstanceMethod("zeroGrad", &TensorWrap::ZeroGrad),
          InstanceMethod("detach", &TensorWrap::Detach),
          InstanceMethod("clone", &TensorWrap::Clone),
          InstanceMethod("contiguous", &TensorWrap::Contiguous),
          InstanceMethod("to", &TensorWrap::To),
          InstanceMethod("item", &TensorWrap::Item),
          InstanceMethod("toTypedArray", &TensorWrap::ToTypedArray),
          InstanceMethod("toArray", &TensorWrap::ToArray),
          InstanceMethod("add_", &TensorWrap::AddInplace),
          InstanceMethod("sub_", &TensorWrap::SubInplace),
          InstanceMethod("mul_", &TensorWrap::MulInplace),
          InstanceMethod("div_", &TensorWrap::DivInplace),
          InstanceMethod("addcmul_", &TensorWrap::AddcmulInplace),
          InstanceMethod("addcdiv_", &TensorWrap::AddcdivInplace),
          InstanceMethod("zero_", &TensorWrap::ZeroInplace),
          InstanceMethod("fill_", &TensorWrap::FillInplace),
          InstanceMethod("copy_", &TensorWrap::CopyInplace),
          InstanceMethod("uniform_", &TensorWrap::UniformInplace),
          InstanceMethod("normal_", &TensorWrap::NormalInplace),
          InstanceMethod("clamp_", &TensorWrap::ClampInplace),
      });

  return func;
}

Napi::Object TensorWrap::Wrap(Napi::Env env, torch::Tensor tensor) {
  auto* data = env.GetInstanceData<AddonData>();
  if (!data) {
    throw Napi::Error::New(env, "AddonData not initialized");
  }
  Napi::Object obj = data->tensorConstructor.New({});
  TensorWrap* wrap = Napi::ObjectWrap<TensorWrap>::Unwrap(obj);
  wrap->tensor_ = std::move(tensor);
  wrap->disposed_ = false;
  wrap->UpdateExternalMemory(env);
  return obj;
}

bool TensorWrap::IsInstance(Napi::Env env, Napi::Value val) {
  if (!val.IsObject()) return false;
  auto* data = env.GetInstanceData<AddonData>();
  if (!data) return false;
  return val.As<Napi::Object>().InstanceOf(data->tensorConstructor.Value());
}

TensorWrap* TensorWrap::FromJS(Napi::Env env, Napi::Value val) {
  if (!IsInstance(env, val)) {
    throw Napi::TypeError::New(env, "Expected a NativeTensor instance");
  }
  TensorWrap* wrap = Napi::ObjectWrap<TensorWrap>::Unwrap(val.As<Napi::Object>());
  wrap->EnsureAlive(env);
  return wrap;
}

TensorWrap::TensorWrap(const Napi::CallbackInfo& info)
    : Napi::ObjectWrap<TensorWrap>(info), env_(info.Env()) {}

TensorWrap::~TensorWrap() {
  if (!disposed_) {
    tensor_.reset();
    disposed_ = true;
  }
  if (reported_bytes_ != 0) {
    Napi::MemoryManagement::AdjustExternalMemory(env_, -reported_bytes_);
    reported_bytes_ = 0;
  }
}

void TensorWrap::UpdateExternalMemory(Napi::Env env) {
  const int64_t nextBytes = disposed_ ? 0 : ComputeTensorBytes(tensor_);
  const int64_t delta = nextBytes - reported_bytes_;
  if (delta != 0) {
    Napi::MemoryManagement::AdjustExternalMemory(env, delta);
    reported_bytes_ = nextBytes;
  }
}

void TensorWrap::EnsureAlive(Napi::Env env) const {
  if (disposed_ || !tensor_.defined()) {
    throw Napi::Error::New(env, "Tensor has already been disposed");
  }
}

const torch::Tensor& TensorWrap::tensor() const {
  EnsureAlive(env_);
  return tensor_;
}

torch::Tensor& TensorWrap::mutable_tensor() {
  EnsureAlive(env_);
  return tensor_;
}

Napi::Value TensorWrap::Shape(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    const auto sizes = tensor_.sizes();
    Napi::Array out = Napi::Array::New(env, sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i) {
      out.Set(static_cast<uint32_t>(i), Napi::Number::New(env, static_cast<double>(sizes[i])));
    }
    return out;
  });
}

Napi::Value TensorWrap::Ndim(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return Napi::Number::New(env, static_cast<double>(tensor_.dim()));
  });
}

Napi::Value TensorWrap::Numel(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return Napi::Number::New(env, static_cast<double>(tensor_.numel()));
  });
}

Napi::Value TensorWrap::Dtype(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return Napi::String::New(env, DtypeToString(tensor_.scalar_type()));
  });
}

Napi::Value TensorWrap::Device(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return Napi::String::New(env, DeviceToString(tensor_.device()));
  });
}

Napi::Value TensorWrap::RequiresGrad(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return Napi::Boolean::New(env, tensor_.requires_grad());
  });
}

Napi::Value TensorWrap::SetRequiresGrad(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    const bool req = info.Length() > 0 ? info[0].As<Napi::Boolean>().Value() : true;
    tensor_.set_requires_grad(req);
    return info.This();
  });
}

Napi::Value TensorWrap::IsLeaf(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return Napi::Boolean::New(env, tensor_.is_leaf());
  });
}

Napi::Value TensorWrap::HasGradFn(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return Napi::Boolean::New(env, tensor_.grad_fn() != nullptr);
  });
}

Napi::Value TensorWrap::Grad(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() -> Napi::Value {
    EnsureAlive(env);
    const torch::Tensor& g = tensor_.grad();
    if (!g.defined()) return env.Null();
    return Wrap(env, g);
  });
}

Napi::Value TensorWrap::IsDisposed(const Napi::CallbackInfo& info) {
  return Napi::Boolean::New(info.Env(), disposed_);
}

Napi::Value TensorWrap::Dispose(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (!disposed_) {
    tensor_.reset();
    disposed_ = true;
    UpdateExternalMemory(env);
  }
  return env.Undefined();
}

Napi::Value TensorWrap::Backward(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    torch::Tensor gradTensor;
    if (info.Length() > 0 && !info[0].IsUndefined() && !info[0].IsNull()) {
      gradTensor = FromJS(env, info[0])->tensor();
    }
    c10::optional<bool> retainGraph = c10::nullopt;
    if (info.Length() > 1 && !info[1].IsUndefined() && !info[1].IsNull()) {
      retainGraph = info[1].As<Napi::Boolean>().Value();
    }
    bool createGraph = false;
    if (info.Length() > 2 && !info[2].IsUndefined() && !info[2].IsNull()) {
      createGraph = info[2].As<Napi::Boolean>().Value();
    }
    tensor_.backward(gradTensor, retainGraph, createGraph);
    return env.Undefined();
  });
}

Napi::Value TensorWrap::RetainGrad(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    tensor_.retain_grad();
    return env.Undefined();
  });
}

Napi::Value TensorWrap::ZeroGrad(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    if (tensor_.mutable_grad().defined()) {
      tensor_.mutable_grad().zero_();
    }
    return env.Undefined();
  });
}

Napi::Value TensorWrap::Detach(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return Wrap(env, tensor_.detach());
  });
}

Napi::Value TensorWrap::Clone(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return Wrap(env, tensor_.clone());
  });
}

Napi::Value TensorWrap::Contiguous(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return Wrap(env, tensor_.contiguous());
  });
}

Napi::Value TensorWrap::To(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    torch::TensorOptions opts = tensor_.options();
    if (info.Length() > 0 && info[0].IsString()) {
      const std::string s = info[0].As<Napi::String>().Utf8Value();
      if (s == "cpu" || s == "mps" || s.rfind("cuda", 0) == 0) {
        opts = opts.device(torch::Device(s));
      } else {
        opts = opts.dtype(ParseDtype(env, info[0]));
      }
    } else if (info.Length() > 0 && info[0].IsObject()) {
      Napi::Object obj = info[0].As<Napi::Object>();
      if (obj.Has("dtype") && !obj.Get("dtype").IsUndefined() && !obj.Get("dtype").IsNull()) {
        opts = opts.dtype(ParseDtype(env, obj.Get("dtype")));
      }
      if (obj.Has("device") && !obj.Get("device").IsUndefined() && !obj.Get("device").IsNull()) {
        opts = opts.device(ParseDevice(env, obj.Get("device")));
      }
    }
    return Wrap(env, tensor_.to(opts));
  });
}

Napi::Value TensorWrap::Item(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return TensorToScalarJS(env, tensor_);
  });
}

Napi::Value TensorWrap::ToTypedArray(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return TensorToTypedArray(env, tensor_);
  });
}

Napi::Value TensorWrap::ToArray(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    return TensorToNestedJSArray(env, tensor_);
  });
}

Napi::Value TensorWrap::AddInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    const at::Scalar alpha =
        (info.Length() > 1 && info[1].IsNumber()) ? JSNumberToScalar(info[1]) : at::Scalar(1);
    if (info[0].IsNumber() || info[0].IsBoolean() || info[0].IsBigInt()) {
      tensor_.add_(JSNumberToScalar(info[0]), alpha);
    } else {
      tensor_.add_(FromJS(env, info[0])->tensor(), alpha);
    }
    return info.This();
  });
}

Napi::Value TensorWrap::SubInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    const at::Scalar alpha =
        (info.Length() > 1 && info[1].IsNumber()) ? JSNumberToScalar(info[1]) : at::Scalar(1);
    if (info[0].IsNumber() || info[0].IsBoolean() || info[0].IsBigInt()) {
      tensor_.sub_(JSNumberToScalar(info[0]), alpha);
    } else {
      tensor_.sub_(FromJS(env, info[0])->tensor(), alpha);
    }
    return info.This();
  });
}

Napi::Value TensorWrap::MulInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    if (info[0].IsNumber() || info[0].IsBoolean() || info[0].IsBigInt()) {
      tensor_.mul_(JSNumberToScalar(info[0]));
    } else {
      tensor_.mul_(FromJS(env, info[0])->tensor());
    }
    return info.This();
  });
}

Napi::Value TensorWrap::DivInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    if (info[0].IsNumber() || info[0].IsBoolean() || info[0].IsBigInt()) {
      tensor_.div_(JSNumberToScalar(info[0]));
    } else {
      tensor_.div_(FromJS(env, info[0])->tensor());
    }
    return info.This();
  });
}

Napi::Value TensorWrap::AddcmulInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    const double value = (info.Length() > 2 && info[2].IsNumber())
                             ? info[2].As<Napi::Number>().DoubleValue()
                             : 1.0;
    tensor_.addcmul_(FromJS(env, info[0])->tensor(), FromJS(env, info[1])->tensor(), value);
    return info.This();
  });
}

Napi::Value TensorWrap::AddcdivInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    const double value = (info.Length() > 2 && info[2].IsNumber())
                             ? info[2].As<Napi::Number>().DoubleValue()
                             : 1.0;
    tensor_.addcdiv_(FromJS(env, info[0])->tensor(), FromJS(env, info[1])->tensor(), value);
    return info.This();
  });
}

Napi::Value TensorWrap::ZeroInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    tensor_.zero_();
    return info.This();
  });
}

Napi::Value TensorWrap::FillInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    if (info[0].IsBoolean()) {
      tensor_.fill_(info[0].As<Napi::Boolean>().Value());
    } else {
      tensor_.fill_(info[0].As<Napi::Number>().DoubleValue());
    }
    return info.This();
  });
}

Napi::Value TensorWrap::CopyInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    const bool nonBlocking =
        info.Length() > 1 && info[1].IsBoolean() && info[1].As<Napi::Boolean>().Value();
    tensor_.copy_(FromJS(env, info[0])->tensor(), nonBlocking);
    return info.This();
  });
}

Napi::Value TensorWrap::UniformInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    const double low = info.Length() > 0 ? info[0].As<Napi::Number>().DoubleValue() : 0.0;
    const double high = info.Length() > 1 ? info[1].As<Napi::Number>().DoubleValue() : 1.0;
    tensor_.uniform_(low, high);
    return info.This();
  });
}

Napi::Value TensorWrap::NormalInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    const double mean = info.Length() > 0 ? info[0].As<Napi::Number>().DoubleValue() : 0.0;
    const double std = info.Length() > 1 ? info[1].As<Napi::Number>().DoubleValue() : 1.0;
    tensor_.normal_(mean, std);
    return info.This();
  });
}

Napi::Value TensorWrap::ClampInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    EnsureAlive(env);
    c10::optional<at::Scalar> minVal = c10::nullopt;
    c10::optional<at::Scalar> maxVal = c10::nullopt;
    if (info.Length() > 0 && info[0].IsNumber()) {
      minVal = at::Scalar(info[0].As<Napi::Number>().DoubleValue());
    }
    if (info.Length() > 1 && info[1].IsNumber()) {
      maxVal = at::Scalar(info[1].As<Napi::Number>().DoubleValue());
    }
    tensor_.clamp_(minVal, maxVal);
    return info.This();
  });
}

}  // namespace node_torch
