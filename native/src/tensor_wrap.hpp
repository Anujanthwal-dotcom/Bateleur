#pragma once

#include <napi.h>
#include <torch/torch.h>
#include <cstdint>

namespace node_torch {

class TensorWrap : public Napi::ObjectWrap<TensorWrap> {
 public:
  static Napi::Function Init(Napi::Env env);
  static Napi::Object Wrap(Napi::Env env, torch::Tensor tensor);
  static bool IsInstance(Napi::Env env, Napi::Value val);
  static TensorWrap* FromJS(Napi::Env env, Napi::Value val);

  explicit TensorWrap(const Napi::CallbackInfo& info);
  ~TensorWrap() override;

  const torch::Tensor& tensor() const;
  torch::Tensor& mutable_tensor();

 private:
  void UpdateExternalMemory(Napi::Env env);
  void EnsureAlive(Napi::Env env) const;

  // Metadata & lifecycle
  Napi::Value Shape(const Napi::CallbackInfo& info);
  Napi::Value Ndim(const Napi::CallbackInfo& info);
  Napi::Value Numel(const Napi::CallbackInfo& info);
  Napi::Value Dtype(const Napi::CallbackInfo& info);
  Napi::Value Device(const Napi::CallbackInfo& info);
  Napi::Value RequiresGrad(const Napi::CallbackInfo& info);
  Napi::Value SetRequiresGrad(const Napi::CallbackInfo& info);
  Napi::Value IsLeaf(const Napi::CallbackInfo& info);
  Napi::Value HasGradFn(const Napi::CallbackInfo& info);
  Napi::Value Grad(const Napi::CallbackInfo& info);
  Napi::Value IsDisposed(const Napi::CallbackInfo& info);
  Napi::Value Dispose(const Napi::CallbackInfo& info);

  // Autograd & copies
  Napi::Value Backward(const Napi::CallbackInfo& info);
  Napi::Value RetainGrad(const Napi::CallbackInfo& info);
  Napi::Value ZeroGrad(const Napi::CallbackInfo& info);
  Napi::Value Detach(const Napi::CallbackInfo& info);
  Napi::Value Clone(const Napi::CallbackInfo& info);
  Napi::Value Contiguous(const Napi::CallbackInfo& info);
  Napi::Value To(const Napi::CallbackInfo& info);

  // Data extraction
  Napi::Value Item(const Napi::CallbackInfo& info);
  Napi::Value ToTypedArray(const Napi::CallbackInfo& info);
  Napi::Value ToArray(const Napi::CallbackInfo& info);

  // In-place operations (for optim, init, and mutating ops)
  Napi::Value AddInplace(const Napi::CallbackInfo& info);
  Napi::Value SubInplace(const Napi::CallbackInfo& info);
  Napi::Value MulInplace(const Napi::CallbackInfo& info);
  Napi::Value DivInplace(const Napi::CallbackInfo& info);
  Napi::Value AddcmulInplace(const Napi::CallbackInfo& info);
  Napi::Value AddcdivInplace(const Napi::CallbackInfo& info);
  Napi::Value ZeroInplace(const Napi::CallbackInfo& info);
  Napi::Value FillInplace(const Napi::CallbackInfo& info);
  Napi::Value CopyInplace(const Napi::CallbackInfo& info);
  Napi::Value UniformInplace(const Napi::CallbackInfo& info);
  Napi::Value NormalInplace(const Napi::CallbackInfo& info);
  Napi::Value ClampInplace(const Napi::CallbackInfo& info);

  torch::Tensor tensor_;
  bool disposed_ = false;
  int64_t reported_bytes_ = 0;
  Napi::Env env_;
};

}  // namespace node_torch
