#include "utils.hpp"
#include "tensor_wrap.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace node_torch {

torch::ScalarType ParseDtype(Napi::Env env, Napi::Value val) {
  if (!val.IsString()) {
    throw Napi::TypeError::New(env, "Expected dtype to be a string");
  }
  const std::string s = val.As<Napi::String>().Utf8Value();
  if (s == "float32" || s == "float") return torch::kFloat32;
  if (s == "float64" || s == "double") return torch::kFloat64;
  if (s == "float16" || s == "half") return torch::kFloat16;
  if (s == "bfloat16") return torch::kBFloat16;
  if (s == "int32" || s == "int") return torch::kInt32;
  if (s == "int64" || s == "long") return torch::kInt64;
  if (s == "int16" || s == "short") return torch::kInt16;
  if (s == "int8") return torch::kInt8;
  if (s == "uint8" || s == "byte") return torch::kUInt8;
  if (s == "bool") return torch::kBool;
  if (s == "complex64") return torch::kComplexFloat;
  if (s == "complex128") return torch::kComplexDouble;
  throw Napi::TypeError::New(env, "Unsupported dtype: " + s);
}

std::string DtypeToString(torch::ScalarType dtype) {
  switch (dtype) {
    case torch::kFloat32: return "float32";
    case torch::kFloat64: return "float64";
    case torch::kFloat16: return "float16";
    case torch::kBFloat16: return "bfloat16";
    case torch::kInt32: return "int32";
    case torch::kInt64: return "int64";
    case torch::kInt16: return "int16";
    case torch::kInt8: return "int8";
    case torch::kUInt8: return "uint8";
    case torch::kBool: return "bool";
    case torch::kComplexFloat: return "complex64";
    case torch::kComplexDouble: return "complex128";
    default: return std::string(c10::toString(dtype));
  }
}

torch::Device ParseDevice(Napi::Env env, Napi::Value val) {
  if (!val.IsString()) {
    throw Napi::TypeError::New(env, "Expected device to be a string");
  }
  const std::string s = val.As<Napi::String>().Utf8Value();
  return torch::Device(s);
}

std::string DeviceToString(const torch::Device& device) {
  return device.str();
}

torch::TensorOptions ParseTensorOptions(Napi::Env env, Napi::Value val,
                                        torch::TensorOptions defaults) {
  if (val.IsUndefined() || val.IsNull()) {
    return defaults;
  }
  if (!val.IsObject()) {
    throw Napi::TypeError::New(env, "Expected options to be an object");
  }
  Napi::Object obj = val.As<Napi::Object>();
  torch::TensorOptions opts = defaults;
  if (obj.Has("dtype") && !obj.Get("dtype").IsUndefined() && !obj.Get("dtype").IsNull()) {
    opts = opts.dtype(ParseDtype(env, obj.Get("dtype")));
  }
  if (obj.Has("device") && !obj.Get("device").IsUndefined() && !obj.Get("device").IsNull()) {
    opts = opts.device(ParseDevice(env, obj.Get("device")));
  }
  if (obj.Has("requiresGrad") && !obj.Get("requiresGrad").IsUndefined() && !obj.Get("requiresGrad").IsNull()) {
    opts = opts.requires_grad(obj.Get("requiresGrad").As<Napi::Boolean>().Value());
  }
  return opts;
}

std::vector<int64_t> ParseIntVector(Napi::Env env, Napi::Value val, const char* name) {
  if (!val.IsArray()) {
    throw Napi::TypeError::New(env, std::string("Expected ") + name + " to be an array of integers");
  }
  Napi::Array arr = val.As<Napi::Array>();
  std::vector<int64_t> out;
  out.reserve(arr.Length());
  for (uint32_t i = 0; i < arr.Length(); ++i) {
    Napi::Value item = arr.Get(i);
    if (item.IsBigInt()) {
      bool lossless = false;
      out.push_back(item.As<Napi::BigInt>().Int64Value(&lossless));
    } else if (item.IsNumber()) {
      out.push_back(item.As<Napi::Number>().Int64Value());
    } else {
      throw Napi::TypeError::New(env, std::string("Expected integer elements in ") + name);
    }
  }
  return out;
}

namespace {

enum class InferredKind { Unknown, Bool, Int64, Float32 };

void InspectNestedArray(Napi::Env env, Napi::Value val, size_t depth,
                        std::vector<int64_t>& shape, InferredKind& kind,
                        std::vector<double>& numBuffer, std::vector<uint8_t>& boolBuffer) {
  if (val.IsArray()) {
    Napi::Array arr = val.As<Napi::Array>();
    const int64_t len = static_cast<int64_t>(arr.Length());
    if (shape.size() <= depth) {
      shape.push_back(len);
    } else if (shape[depth] != len) {
      throw Napi::RangeError::New(env, "Ragged nested arrays are not supported in torch.tensor()");
    }
    for (uint32_t i = 0; i < arr.Length(); ++i) {
      InspectNestedArray(env, arr.Get(i), depth + 1, shape, kind, numBuffer, boolBuffer);
    }
    return;
  }

  if (shape.size() != depth) {
    throw Napi::RangeError::New(env, "Inconsistent nesting depth in torch.tensor()");
  }

  if (val.IsBoolean()) {
    if (kind == InferredKind::Unknown) {
      kind = InferredKind::Bool;
    } else if (kind != InferredKind::Bool) {
      kind = InferredKind::Float32;
    }
    const bool b = val.As<Napi::Boolean>().Value();
    boolBuffer.push_back(b ? 1 : 0);
    numBuffer.push_back(b ? 1.0 : 0.0);
    return;
  }

  if (val.IsNumber()) {
    const double d = val.As<Napi::Number>().DoubleValue();
    if (kind == InferredKind::Unknown) {
      kind = (std::isfinite(d) && std::trunc(d) == d) ? InferredKind::Int64 : InferredKind::Float32;
    } else if (kind == InferredKind::Int64 && !(std::isfinite(d) && std::trunc(d) == d)) {
      kind = InferredKind::Float32;
    } else if (kind == InferredKind::Bool) {
      kind = InferredKind::Float32;
    }
    numBuffer.push_back(d);
    boolBuffer.push_back(d != 0.0 ? 1 : 0);
    return;
  }

  if (val.IsBigInt()) {
    bool lossless = false;
    const int64_t v = val.As<Napi::BigInt>().Int64Value(&lossless);
    if (kind == InferredKind::Unknown) {
      kind = InferredKind::Int64;
    } else if (kind == InferredKind::Bool) {
      kind = InferredKind::Float32;
    }
    numBuffer.push_back(static_cast<double>(v));
    boolBuffer.push_back(v != 0 ? 1 : 0);
    return;
  }

  throw Napi::TypeError::New(env, "Tensor data must contain numbers, booleans, or bigints");
}

template <typename T>
torch::Tensor CopyTypedVectorToTensor(const std::vector<double>& nums,
                                      const std::vector<int64_t>& shape,
                                      torch::ScalarType dtype) {
  auto t = torch::empty(shape, torch::TensorOptions().dtype(dtype));
  if (!nums.empty()) {
    T* ptr = t.data_ptr<T>();
    for (size_t i = 0; i < nums.size(); ++i) {
      ptr[i] = static_cast<T>(nums[i]);
    }
  }
  return t;
}

}  // namespace

torch::Tensor TensorFromJS(Napi::Env env, Napi::Value data, const torch::TensorOptions& opts,
                           bool hasExplicitDtype) {
  const torch::Device targetDevice = opts.device();
  const bool reqGrad = opts.requires_grad();

  auto finalize = [&](torch::Tensor cpuTensor) -> torch::Tensor {
    torch::ScalarType finalDtype =
        hasExplicitDtype ? c10::typeMetaToScalarType(opts.dtype()) : cpuTensor.scalar_type();
    if (cpuTensor.scalar_type() != finalDtype) {
      cpuTensor = cpuTensor.to(finalDtype);
    }
    if (targetDevice != torch::kCPU) {
      cpuTensor = cpuTensor.to(targetDevice);
    }
    if (reqGrad) {
      cpuTensor.set_requires_grad(true);
    }
    return cpuTensor;
  };

  if (data.IsTypedArray()) {
    Napi::TypedArray ta = data.As<Napi::TypedArray>();
    const int64_t len = static_cast<int64_t>(ta.ElementLength());
    const void* src = static_cast<const uint8_t*>(ta.ArrayBuffer().Data()) + ta.ByteOffset();
    torch::ScalarType taDtype = torch::kFloat32;
    switch (ta.TypedArrayType()) {
      case napi_float32_array: taDtype = torch::kFloat32; break;
      case napi_float64_array: taDtype = torch::kFloat64; break;
      case napi_int32_array: taDtype = torch::kInt32; break;
      case napi_bigint64_array: taDtype = torch::kInt64; break;
      case napi_int16_array: taDtype = torch::kInt16; break;
      case napi_int8_array: taDtype = torch::kInt8; break;
      case napi_uint8_array:
      case napi_uint8_clamped_array: taDtype = torch::kUInt8; break;
      default:
        throw Napi::TypeError::New(env, "Unsupported TypedArray type for torch.tensor()");
    }
    auto t = torch::empty({len}, torch::TensorOptions().dtype(taDtype));
    if (len > 0) {
      std::memcpy(t.data_ptr(), src, static_cast<size_t>(len) * c10::elementSize(taDtype));
    }
    return finalize(t);
  }

  std::vector<int64_t> shape;
  InferredKind kind = InferredKind::Unknown;
  std::vector<double> numBuffer;
  std::vector<uint8_t> boolBuffer;
  InspectNestedArray(env, data, 0, shape, kind, numBuffer, boolBuffer);

  torch::ScalarType targetDtype = torch::kFloat32;
  if (hasExplicitDtype) {
    targetDtype = c10::typeMetaToScalarType(opts.dtype());
  } else {
    switch (kind) {
      case InferredKind::Bool: targetDtype = torch::kBool; break;
      case InferredKind::Int64:
        targetDtype = reqGrad ? torch::kFloat32 : torch::kInt64;
        break;
      case InferredKind::Float32:
      case InferredKind::Unknown:
      default: targetDtype = torch::kFloat32; break;
    }
  }

  torch::Tensor t;
  if (targetDtype == torch::kBool) {
    t = torch::empty(shape, torch::TensorOptions().dtype(torch::kBool));
    if (!boolBuffer.empty()) {
      bool* ptr = t.data_ptr<bool>();
      for (size_t i = 0; i < boolBuffer.size(); ++i) {
        ptr[i] = boolBuffer[i] != 0;
      }
    }
  } else if (targetDtype == torch::kInt64) {
    t = CopyTypedVectorToTensor<int64_t>(numBuffer, shape, torch::kInt64);
  } else if (targetDtype == torch::kInt32) {
    t = CopyTypedVectorToTensor<int32_t>(numBuffer, shape, torch::kInt32);
  } else if (targetDtype == torch::kFloat64) {
    t = CopyTypedVectorToTensor<double>(numBuffer, shape, torch::kFloat64);
  } else if (targetDtype == torch::kUInt8) {
    t = CopyTypedVectorToTensor<uint8_t>(numBuffer, shape, torch::kUInt8);
  } else {
    t = CopyTypedVectorToTensor<float>(numBuffer, shape, torch::kFloat32);
    if (targetDtype != torch::kFloat32) {
      t = t.to(targetDtype);
    }
  }

  if (targetDevice != torch::kCPU) {
    t = t.to(targetDevice);
  }
  if (reqGrad) {
    t.set_requires_grad(true);
  }
  return t;
}

Napi::Value TensorToScalarJS(Napi::Env env, const torch::Tensor& tensor) {
  if (tensor.numel() != 1) {
    throw Napi::RangeError::New(env, "a Tensor with " + std::to_string(tensor.numel()) +
                                        " elements cannot be converted to Scalar");
  }
  torch::Tensor cpu = tensor.detach().to(torch::kCPU);
  switch (cpu.scalar_type()) {
    case torch::kBool: return Napi::Boolean::New(env, cpu.item<bool>());
    case torch::kInt8:
    case torch::kUInt8:
    case torch::kInt16:
    case torch::kInt32: return Napi::Number::New(env, cpu.item<int32_t>());
    case torch::kInt64: return Napi::Number::New(env, static_cast<double>(cpu.item<int64_t>()));
    case torch::kFloat16:
    case torch::kBFloat16:
    case torch::kFloat32: return Napi::Number::New(env, static_cast<double>(cpu.item<float>()));
    case torch::kFloat64: return Napi::Number::New(env, cpu.item<double>());
    default:
      return Napi::Number::New(env, cpu.to(torch::kFloat64).item<double>());
  }
}

Napi::Value TensorToTypedArray(Napi::Env env, const torch::Tensor& tensor) {
  torch::Tensor cpu = tensor.detach().to(torch::kCPU).contiguous();
  const size_t n = static_cast<size_t>(cpu.numel());
  switch (cpu.scalar_type()) {
    case torch::kFloat32: {
      auto arr = Napi::Float32Array::New(env, n);
      if (n > 0) std::memcpy(arr.Data(), cpu.data_ptr<float>(), n * sizeof(float));
      return arr;
    }
    case torch::kFloat64: {
      auto arr = Napi::Float64Array::New(env, n);
      if (n > 0) std::memcpy(arr.Data(), cpu.data_ptr<double>(), n * sizeof(double));
      return arr;
    }
    case torch::kInt32: {
      auto arr = Napi::Int32Array::New(env, n);
      if (n > 0) std::memcpy(arr.Data(), cpu.data_ptr<int32_t>(), n * sizeof(int32_t));
      return arr;
    }
    case torch::kInt64: {
      auto arr = Napi::BigInt64Array::New(env, n);
      if (n > 0) std::memcpy(arr.Data(), cpu.data_ptr<int64_t>(), n * sizeof(int64_t));
      return arr;
    }
    case torch::kUInt8:
    case torch::kBool: {
      auto arr = Napi::Uint8Array::New(env, n);
      if (n > 0) std::memcpy(arr.Data(), cpu.data_ptr(), n);
      return arr;
    }
    default: {
      torch::Tensor f32 = cpu.to(torch::kFloat32).contiguous();
      auto arr = Napi::Float32Array::New(env, n);
      if (n > 0) std::memcpy(arr.Data(), f32.data_ptr<float>(), n * sizeof(float));
      return arr;
    }
  }
}

namespace {

template <typename ReadFn>
Napi::Value BuildNestedJS(Napi::Env env, const std::vector<int64_t>& sizes, size_t dim,
                          int64_t& offset, ReadFn&& readFn) {
  if (dim == sizes.size()) {
    return readFn(offset++);
  }
  const int64_t len = sizes[dim];
  Napi::Array arr = Napi::Array::New(env, static_cast<size_t>(len));
  for (int64_t i = 0; i < len; ++i) {
    arr.Set(static_cast<uint32_t>(i), BuildNestedJS(env, sizes, dim + 1, offset, readFn));
  }
  return arr;
}

}  // namespace

Napi::Value TensorToNestedJSArray(Napi::Env env, const torch::Tensor& tensor) {
  torch::Tensor cpu = tensor.detach().to(torch::kCPU).contiguous();
  const auto sizes = cpu.sizes().vec();
  int64_t offset = 0;

  switch (cpu.scalar_type()) {
    case torch::kBool: {
      const bool* ptr = cpu.data_ptr<bool>();
      return BuildNestedJS(env, sizes, 0, offset,
                           [&](int64_t idx) { return Napi::Boolean::New(env, ptr[idx]); });
    }
    case torch::kInt64: {
      const int64_t* ptr = cpu.data_ptr<int64_t>();
      return BuildNestedJS(env, sizes, 0, offset, [&](int64_t idx) {
        return Napi::Number::New(env, static_cast<double>(ptr[idx]));
      });
    }
    case torch::kInt32: {
      const int32_t* ptr = cpu.data_ptr<int32_t>();
      return BuildNestedJS(env, sizes, 0, offset,
                           [&](int64_t idx) { return Napi::Number::New(env, ptr[idx]); });
    }
    case torch::kUInt8: {
      const uint8_t* ptr = cpu.data_ptr<uint8_t>();
      return BuildNestedJS(env, sizes, 0, offset,
                           [&](int64_t idx) { return Napi::Number::New(env, ptr[idx]); });
    }
    case torch::kFloat64: {
      const double* ptr = cpu.data_ptr<double>();
      return BuildNestedJS(env, sizes, 0, offset,
                           [&](int64_t idx) { return Napi::Number::New(env, ptr[idx]); });
    }
    case torch::kComplexFloat: {
      const auto* ptr = cpu.data_ptr<c10::complex<float>>();
      return BuildNestedJS(env, sizes, 0, offset, [&](int64_t idx) {
        Napi::Object c = Napi::Object::New(env);
        c.Set("re", Napi::Number::New(env, static_cast<double>(ptr[idx].real())));
        c.Set("im", Napi::Number::New(env, static_cast<double>(ptr[idx].imag())));
        return c;
      });
    }
    case torch::kComplexDouble: {
      const auto* ptr = cpu.data_ptr<c10::complex<double>>();
      return BuildNestedJS(env, sizes, 0, offset, [&](int64_t idx) {
        Napi::Object c = Napi::Object::New(env);
        c.Set("re", Napi::Number::New(env, ptr[idx].real()));
        c.Set("im", Napi::Number::New(env, ptr[idx].imag()));
        return c;
      });
    }
    default: {
      torch::Tensor f32 = cpu.scalar_type() == torch::kFloat32 ? cpu : cpu.to(torch::kFloat32);
      const float* ptr = f32.data_ptr<float>();
      return BuildNestedJS(env, sizes, 0, offset, [&](int64_t idx) {
        return Napi::Number::New(env, static_cast<double>(ptr[idx]));
      });
    }
  }
}

LossReduction ParseLossReduction(Napi::Env env, Napi::Value val) {
  if (val.IsUndefined() || val.IsNull()) return torch::kMean;
  if (!val.IsString()) {
    throw Napi::TypeError::New(env, "Expected reduction to be 'none', 'mean', or 'sum'");
  }
  const std::string s = val.As<Napi::String>().Utf8Value();
  if (s == "none") return torch::kNone;
  if (s == "mean") return torch::kMean;
  if (s == "sum") return torch::kSum;
  throw Napi::TypeError::New(env, "Invalid reduction: " + s);
}

std::vector<torch::indexing::TensorIndex> ParseTensorIndexList(Napi::Env env, Napi::Value val) {
  using namespace torch::indexing;
  if (!val.IsArray()) {
    throw Napi::TypeError::New(env, "Expected index specification array");
  }
  Napi::Array arr = val.As<Napi::Array>();
  std::vector<TensorIndex> out;
  out.reserve(arr.Length());

  for (uint32_t i = 0; i < arr.Length(); ++i) {
    Napi::Value item = arr.Get(i);
    if (item.IsNull() || item.IsUndefined()) {
      out.emplace_back(Slice());
    } else if (item.IsNumber()) {
      out.emplace_back(item.As<Napi::Number>().Int64Value());
    } else if (item.IsBoolean()) {
      out.emplace_back(item.As<Napi::Boolean>().Value());
    } else if (item.IsString()) {
      const std::string s = item.As<Napi::String>().Utf8Value();
      if (s == "..." || s == "ellipsis") {
        out.emplace_back(Ellipsis);
      } else if (s == "none" || s == "None") {
        out.emplace_back(None);
      } else if (s == ":") {
        out.emplace_back(Slice());
      } else {
        throw Napi::TypeError::New(env, "Unsupported string index token: " + s);
      }
    } else if (TensorWrap::IsInstance(env, item)) {
      out.emplace_back(TensorWrap::FromJS(env, item)->tensor());
    } else if (item.IsObject()) {
      Napi::Object obj = item.As<Napi::Object>();
      c10::optional<int64_t> start = c10::nullopt;
      c10::optional<int64_t> stop = c10::nullopt;
      c10::optional<int64_t> step = c10::nullopt;
      if (obj.Has("start") && obj.Get("start").IsNumber()) {
        start = obj.Get("start").As<Napi::Number>().Int64Value();
      }
      if (obj.Has("end") && obj.Get("end").IsNumber()) {
        stop = obj.Get("end").As<Napi::Number>().Int64Value();
      } else if (obj.Has("stop") && obj.Get("stop").IsNumber()) {
        stop = obj.Get("stop").As<Napi::Number>().Int64Value();
      }
      if (obj.Has("step") && obj.Get("step").IsNumber()) {
        step = obj.Get("step").As<Napi::Number>().Int64Value();
      }
      out.emplace_back(Slice(start, stop, step));
    } else {
      throw Napi::TypeError::New(env, "Unsupported index specification element");
    }
  }
  return out;
}

at::Scalar JSNumberToScalar(Napi::Value val) {
  if (val.IsBoolean()) {
    return at::Scalar(val.As<Napi::Boolean>().Value());
  }
  if (val.IsBigInt()) {
    bool lossless = false;
    return at::Scalar(val.As<Napi::BigInt>().Int64Value(&lossless));
  }
  const double d = val.As<Napi::Number>().DoubleValue();
  if (std::isfinite(d) && std::trunc(d) == d && d >= -9007199254740991.0 &&
      d <= 9007199254740991.0) {
    return at::Scalar(static_cast<int64_t>(d));
  }
  return at::Scalar(d);
}

}  // namespace node_torch
