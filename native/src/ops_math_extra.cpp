#include "ops_math_extra.hpp"
#include "tensor_wrap.hpp"
#include "utils.hpp"

#include <optional>
#include <vector>

namespace node_torch {

namespace {

torch::Tensor UnwrapT(Napi::Env env, Napi::Value val) {
  return TensorWrap::FromJS(env, val)->tensor();
}

#define DEFINE_UNARY_OP(Name, TorchFn)                                \
  Napi::Value Name(const Napi::CallbackInfo& info) {                  \
    Napi::Env env = info.Env();                                       \
    return RunTorch(env, [&]() {                                      \
      return TensorWrap::Wrap(env, torch::TorchFn(UnwrapT(env, info[0]))); \
    });                                                               \
  }

DEFINE_UNARY_OP(Sin, sin)
DEFINE_UNARY_OP(Cos, cos)
DEFINE_UNARY_OP(Tan, tan)
DEFINE_UNARY_OP(Rsqrt, rsqrt)
DEFINE_UNARY_OP(Erf, erf)
DEFINE_UNARY_OP(Floor, floor)
DEFINE_UNARY_OP(Ceil, ceil)
DEFINE_UNARY_OP(Round, round)
DEFINE_UNARY_OP(Sign, sign)
DEFINE_UNARY_OP(IsNan, isnan)
DEFINE_UNARY_OP(IsInf, isinf)
DEFINE_UNARY_OP(IsFinite, isfinite)
DEFINE_UNARY_OP(LogicalNot, logical_not)
DEFINE_UNARY_OP(Real, real)
DEFINE_UNARY_OP(Imag, imag)
DEFINE_UNARY_OP(Nonzero, nonzero)

#undef DEFINE_UNARY_OP

Napi::Value LogicalAnd(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::logical_and(UnwrapT(env, info[0]), UnwrapT(env, info[1])));
  });
}

Napi::Value LogicalOr(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::logical_or(UnwrapT(env, info[0]), UnwrapT(env, info[1])));
  });
}

Napi::Value Cumsum(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::cumsum(UnwrapT(env, info[0]), info[1].As<Napi::Number>().Int64Value()));
  });
}

Napi::Value Cumprod(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::cumprod(UnwrapT(env, info[0]), info[1].As<Napi::Number>().Int64Value()));
  });
}

Napi::Value All(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapT(env, info[0]);
    if (info.Length() > 1 && info[1].IsNumber()) {
      const int64_t dim = info[1].As<Napi::Number>().Int64Value();
      const bool keepdim =
          info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
      return TensorWrap::Wrap(env, torch::all(t, dim, keepdim));
    }
    return TensorWrap::Wrap(env, torch::all(t));
  });
}

Napi::Value Any(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapT(env, info[0]);
    if (info.Length() > 1 && info[1].IsNumber()) {
      const int64_t dim = info[1].As<Napi::Number>().Int64Value();
      const bool keepdim =
          info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
      return TensorWrap::Wrap(env, torch::any(t, dim, keepdim));
    }
    return TensorWrap::Wrap(env, torch::any(t));
  });
}

Napi::Value Tril(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const int64_t diag =
        (info.Length() > 1 && info[1].IsNumber()) ? info[1].As<Napi::Number>().Int64Value() : 0;
    return TensorWrap::Wrap(env, torch::tril(UnwrapT(env, info[0]), diag));
  });
}

Napi::Value Triu(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const int64_t diag =
        (info.Length() > 1 && info[1].IsNumber()) ? info[1].As<Napi::Number>().Int64Value() : 0;
    return TensorWrap::Wrap(env, torch::triu(UnwrapT(env, info[0]), diag));
  });
}

Napi::Value Diag(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    const int64_t diag =
        (info.Length() > 1 && info[1].IsNumber()) ? info[1].As<Napi::Number>().Int64Value() : 0;
    return TensorWrap::Wrap(env, torch::diag(UnwrapT(env, info[0]), diag));
  });
}

Napi::Value Complex(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::complex(UnwrapT(env, info[0]), UnwrapT(env, info[1])));
  });
}

// --- Indexing & Selection ---

Napi::Value MaskedSelect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(
        env, torch::masked_select(UnwrapT(env, info[0]), UnwrapT(env, info[1])));
  });
}

Napi::Value Topk(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapT(env, info[0]);
    const int64_t k = info[1].As<Napi::Number>().Int64Value();
    const int64_t dim =
        (info.Length() > 2 && info[2].IsNumber()) ? info[2].As<Napi::Number>().Int64Value() : -1;
    const bool largest =
        !(info.Length() > 3 && info[3].IsBoolean() && !info[3].As<Napi::Boolean>().Value());
    const bool sorted =
        !(info.Length() > 4 && info[4].IsBoolean() && !info[4].As<Napi::Boolean>().Value());
    auto res = torch::topk(t, k, dim, largest, sorted);
    Napi::Object out = Napi::Object::New(env);
    out.Set("values", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("indices", TensorWrap::Wrap(env, std::get<1>(res)));
    return out;
  });
}

Napi::Value Sort(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapT(env, info[0]);
    const int64_t dim =
        (info.Length() > 1 && info[1].IsNumber()) ? info[1].As<Napi::Number>().Int64Value() : -1;
    const bool descending =
        info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
    auto res = torch::sort(t, dim, descending);
    Napi::Object out = Napi::Object::New(env);
    out.Set("values", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("indices", TensorWrap::Wrap(env, std::get<1>(res)));
    return out;
  });
}

Napi::Value Argsort(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapT(env, info[0]);
    const int64_t dim =
        (info.Length() > 1 && info[1].IsNumber()) ? info[1].As<Napi::Number>().Int64Value() : -1;
    const bool descending =
        info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
    return TensorWrap::Wrap(env, torch::argsort(t, dim, descending));
  });
}

Napi::Value IndexGet(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto t = UnwrapT(env, info[0]);
    auto indices = ParseTensorIndexList(env, info[1]);
    return TensorWrap::Wrap(env, t.index(indices));
  });
}

Napi::Value IndexPutInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto& t = TensorWrap::FromJS(env, info[0])->mutable_tensor();
    auto indices = ParseTensorIndexList(env, info[1]);
    if (info[2].IsNumber()) {
      t.index_put_(indices, at::Scalar(info[2].As<Napi::Number>().DoubleValue()));
    } else if (info[2].IsBoolean()) {
      t.index_put_(indices, at::Scalar(info[2].As<Napi::Boolean>().Value()));
    } else {
      t.index_put_(indices, UnwrapT(env, info[2]));
    }
    return info[0];
  });
}

// --- torch.linalg ---

Napi::Value LinalgSvd(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapT(env, info[0]);
    const bool fullMatrices =
        !(info.Length() > 1 && info[1].IsBoolean() && !info[1].As<Napi::Boolean>().Value());
    auto res = torch::linalg_svd(a, fullMatrices);
    Napi::Object out = Napi::Object::New(env);
    out.Set("U", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("S", TensorWrap::Wrap(env, std::get<1>(res)));
    out.Set("Vh", TensorWrap::Wrap(env, std::get<2>(res)));
    return out;
  });
}

Napi::Value LinalgQr(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapT(env, info[0]);
    const std::string mode = (info.Length() > 1 && info[1].IsString())
                                 ? info[1].As<Napi::String>().Utf8Value()
                                 : "reduced";
    auto res = torch::linalg_qr(a, mode);
    Napi::Object out = Napi::Object::New(env);
    out.Set("Q", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("R", TensorWrap::Wrap(env, std::get<1>(res)));
    return out;
  });
}

Napi::Value LinalgEigh(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapT(env, info[0]);
    const std::string uplo = (info.Length() > 1 && info[1].IsString())
                                 ? info[1].As<Napi::String>().Utf8Value()
                                 : "L";
    auto res = torch::linalg_eigh(a, uplo);
    Napi::Object out = Napi::Object::New(env);
    out.Set("eigenvalues", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("eigenvectors", TensorWrap::Wrap(env, std::get<1>(res)));
    return out;
  });
}

Napi::Value LinalgCholesky(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapT(env, info[0]);
    const bool upper =
        info.Length() > 1 && info[1].IsBoolean() && info[1].As<Napi::Boolean>().Value();
    return TensorWrap::Wrap(env, torch::linalg_cholesky(a, upper));
  });
}

Napi::Value LinalgInv(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::linalg_inv(UnwrapT(env, info[0])));
  });
}

Napi::Value LinalgPinv(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapT(env, info[0]);
    const double rcond = (info.Length() > 1 && info[1].IsNumber())
                             ? info[1].As<Napi::Number>().DoubleValue()
                             : 1e-15;
    const bool hermitian =
        info.Length() > 2 && info[2].IsBoolean() && info[2].As<Napi::Boolean>().Value();
    return TensorWrap::Wrap(env, torch::linalg_pinv(a, rcond, hermitian));
  });
}

Napi::Value LinalgSolve(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapT(env, info[0]);
    auto b = UnwrapT(env, info[1]);
    const bool left =
        !(info.Length() > 2 && info[2].IsBoolean() && !info[2].As<Napi::Boolean>().Value());
    return TensorWrap::Wrap(env, torch::linalg_solve(a, b, left));
  });
}

Napi::Value LinalgDet(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    return TensorWrap::Wrap(env, torch::linalg_det(UnwrapT(env, info[0])));
  });
}

Napi::Value LinalgSlogdet(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto res = torch::linalg_slogdet(UnwrapT(env, info[0]));
    Napi::Object out = Napi::Object::New(env);
    out.Set("sign", TensorWrap::Wrap(env, std::get<0>(res)));
    out.Set("logabsdet", TensorWrap::Wrap(env, std::get<1>(res)));
    return out;
  });
}

Napi::Value LinalgNorm(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapT(env, info[0]);
    c10::optional<std::vector<int64_t>> dimStorage = c10::nullopt;
    at::OptionalIntArrayRef dimRef = c10::nullopt;
    if (info.Length() > 2 && !info[2].IsUndefined() && !info[2].IsNull()) {
      if (info[2].IsArray()) {
        dimStorage = ParseIntVector(env, info[2], "dim");
      } else {
        dimStorage = std::vector<int64_t>{info[2].As<Napi::Number>().Int64Value()};
      }
      dimRef = *dimStorage;
    }
    const bool keepdim =
        info.Length() > 3 && info[3].IsBoolean() && info[3].As<Napi::Boolean>().Value();
    if (info.Length() > 1 && info[1].IsString()) {
      return TensorWrap::Wrap(
          env, torch::linalg_norm(a, info[1].As<Napi::String>().Utf8Value(), dimRef, keepdim));
    }
    c10::optional<at::Scalar> ord = c10::nullopt;
    if (info.Length() > 1 && info[1].IsNumber()) {
      ord = at::Scalar(info[1].As<Napi::Number>().DoubleValue());
    }
    return TensorWrap::Wrap(env, torch::linalg_norm(a, ord, dimRef, keepdim));
  });
}

Napi::Value LinalgMatrixRank(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return RunTorch(env, [&]() {
    auto a = UnwrapT(env, info[0]);
    const bool hermitian =
        info.Length() > 1 && info[1].IsBoolean() && info[1].As<Napi::Boolean>().Value();
    return TensorWrap::Wrap(
        env, torch::linalg_matrix_rank(a, std::optional<double>(std::nullopt),
                                       std::optional<double>(std::nullopt), hermitian));
  });
}

// --- torch.fft ---

c10::optional<int64_t> OptInt(Napi::Value v) {
  return v.IsNumber() ? c10::optional<int64_t>(v.As<Napi::Number>().Int64Value()) : c10::nullopt;
}

c10::optional<c10::string_view> OptStr(Napi::Value v, std::string& storage) {
  if (!v.IsString()) return c10::nullopt;
  storage = v.As<Napi::String>().Utf8Value();
  return c10::string_view(storage);
}

#define DEFINE_FFT_1D(Name, TorchFn)                                                       \
  Napi::Value Name(const Napi::CallbackInfo& info) {                                       \
    Napi::Env env = info.Env();                                                            \
    return RunTorch(env, [&]() {                                                           \
      auto t = UnwrapT(env, info[0]);                                                      \
      auto n = info.Length() > 1 ? OptInt(info[1]) : c10::nullopt;                         \
      const int64_t dim =                                                                  \
          (info.Length() > 2 && info[2].IsNumber()) ? info[2].As<Napi::Number>().Int64Value() : -1; \
      std::string normStorage;                                                             \
      auto norm = info.Length() > 3 ? OptStr(info[3], normStorage) : c10::nullopt;         \
      return TensorWrap::Wrap(env, torch::TorchFn(t, n, dim, norm));                       \
    });                                                                                    \
  }

DEFINE_FFT_1D(FftFft, fft_fft)
DEFINE_FFT_1D(FftIfft, fft_ifft)
DEFINE_FFT_1D(FftRfft, fft_rfft)
DEFINE_FFT_1D(FftIrfft, fft_irfft)

#undef DEFINE_FFT_1D

#define DEFINE_FFT_2D(Name, TorchFn)                                                       \
  Napi::Value Name(const Napi::CallbackInfo& info) {                                       \
    Napi::Env env = info.Env();                                                            \
    return RunTorch(env, [&]() {                                                           \
      auto t = UnwrapT(env, info[0]);                                                      \
      c10::optional<std::vector<int64_t>> sStorage = c10::nullopt;                         \
      at::OptionalIntArrayRef sRef = c10::nullopt;                                         \
      if (info.Length() > 1 && info[1].IsArray()) {                                        \
        sStorage = ParseIntVector(env, info[1], "s");                                      \
        sRef = *sStorage;                                                                  \
      }                                                                                    \
      std::vector<int64_t> dims = {-2, -1};                                                \
      if (info.Length() > 2 && info[2].IsArray()) {                                        \
        dims = ParseIntVector(env, info[2], "dim");                                        \
      }                                                                                    \
      std::string normStorage;                                                             \
      auto norm = info.Length() > 3 ? OptStr(info[3], normStorage) : c10::nullopt;         \
      return TensorWrap::Wrap(env, torch::TorchFn(t, sRef, dims, norm));                   \
    });                                                                                    \
  }

DEFINE_FFT_2D(FftFft2, fft_fft2)
DEFINE_FFT_2D(FftIfft2, fft_ifft2)
DEFINE_FFT_2D(FftRfft2, fft_rfft2)
DEFINE_FFT_2D(FftIrfft2, fft_irfft2)

#undef DEFINE_FFT_2D

}  // namespace

void RegisterOpsMathExtra(Napi::Env env, Napi::Object exports) {
  auto reg = [&](const char* name, Napi::Function::Callback fn) {
    exports.Set(name, Napi::Function::New(env, fn, name));
  };

  reg("sin", Sin);
  reg("cos", Cos);
  reg("tan", Tan);
  reg("rsqrt", Rsqrt);
  reg("erf", Erf);
  reg("floor", Floor);
  reg("ceil", Ceil);
  reg("round", Round);
  reg("sign", Sign);
  reg("isnan", IsNan);
  reg("isinf", IsInf);
  reg("isfinite", IsFinite);
  reg("logicalAnd", LogicalAnd);
  reg("logicalOr", LogicalOr);
  reg("logicalNot", LogicalNot);
  reg("cumsum", Cumsum);
  reg("cumprod", Cumprod);
  reg("all", All);
  reg("any", Any);
  reg("tril", Tril);
  reg("triu", Triu);
  reg("diag", Diag);
  reg("real", Real);
  reg("imag", Imag);
  reg("complex", Complex);

  reg("maskedSelect", MaskedSelect);
  reg("nonzero", Nonzero);
  reg("topk", Topk);
  reg("sort", Sort);
  reg("argsort", Argsort);
  reg("indexGet", IndexGet);
  reg("indexPut_", IndexPutInplace);

  reg("linalgSvd", LinalgSvd);
  reg("linalgQr", LinalgQr);
  reg("linalgEigh", LinalgEigh);
  reg("linalgCholesky", LinalgCholesky);
  reg("linalgInv", LinalgInv);
  reg("linalgPinv", LinalgPinv);
  reg("linalgSolve", LinalgSolve);
  reg("linalgDet", LinalgDet);
  reg("linalgSlogdet", LinalgSlogdet);
  reg("linalgNorm", LinalgNorm);
  reg("linalgMatrixRank", LinalgMatrixRank);

  reg("fftFft", FftFft);
  reg("fftIfft", FftIfft);
  reg("fftRfft", FftRfft);
  reg("fftIrfft", FftIrfft);
  reg("fftFft2", FftFft2);
  reg("fftIfft2", FftIfft2);
  reg("fftRfft2", FftRfft2);
  reg("fftIrfft2", FftIrfft2);
}

}  // namespace node_torch
