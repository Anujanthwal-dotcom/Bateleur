import { getNative } from './native.js';
import { Tensor } from './tensor.js';
import type { DType, DeviceType, NativeScriptModule, NativeTensor } from './types.js';

function wrapJitOutput(val: unknown): unknown {
  if (val && typeof (val as NativeTensor).shape === 'function') {
    return new Tensor(val as NativeTensor);
  }
  if (Array.isArray(val)) {
    return val.map(wrapJitOutput);
  }
  return val;
}

export interface ScriptModule {
  (...inputs: Array<Tensor | number | boolean | string>): any;
}

export class ScriptModule {
  private readonly _raw: NativeScriptModule;

  constructor(raw: NativeScriptModule) {
    this._raw = raw;
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const self = this;
    const callable = (...args: Array<Tensor | number | boolean | string>) => self.forward(...args);
    delete (callable as unknown as Record<string, unknown>).length;
    delete (callable as unknown as Record<string, unknown>).name;
    Object.setPrototypeOf(callable, Object.getPrototypeOf(self));
    const proxy: ScriptModule = new Proxy(callable as unknown as ScriptModule, {
      apply(_target, _thisArg, args) {
        return self.forward(...(args as Array<Tensor | number | boolean | string>));
      },
      get(_target, prop) {
        const val = Reflect.get(self, prop, proxy);
        return typeof val === 'function' ? val.bind(proxy) : val;
      },
      getPrototypeOf() {
        return Reflect.getPrototypeOf(self);
      },
    });
    return proxy;
  }

  define(src: string): this {
    this._raw.define(src);
    return this;
  }

  forward(...inputs: Array<Tensor | number | boolean | string>): any {
    const rawInputs = inputs.map((x) => (x instanceof Tensor ? x._raw : x));
    return wrapJitOutput(this._raw.forward(...rawInputs));
  }

  save(filePath: string): void {
    this._raw.save(filePath);
  }

  eval(): this {
    this._raw.eval();
    return this;
  }

  train(mode = true): this {
    this._raw.train(mode);
    return this;
  }

  to(target: DType | DeviceType): this {
    this._raw.to(target);
    return this;
  }
}

export function load(filePath: string, device?: DeviceType): ScriptModule {
  return new ScriptModule(getNative().jitLoad(filePath, device));
}

export function create(name = 'ScriptModule'): ScriptModule {
  return new ScriptModule(getNative().jitCreate(name));
}

export function script(torchScriptSource: string, name = 'ScriptModule'): ScriptModule {
  return create(name).define(torchScriptSource);
}
