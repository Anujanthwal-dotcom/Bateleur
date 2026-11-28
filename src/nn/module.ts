import { noGrad } from '../autograd.js';
import { Tensor } from '../tensor.js';
import type { DType, DeviceType } from '../types.js';
import { Parameter } from './parameter.js';

interface BufferEntry {
  tensor: Tensor | null;
  persistent: boolean;
}

export interface LoadStateDictResult {
  missingKeys: string[];
  unexpectedKeys: string[];
}

export interface Module {
  (...args: any[]): any;
}

export abstract class Module {
  protected readonly _parameters = new Map<string, Parameter | null>();
  protected readonly _modules = new Map<string, Module | null>();
  protected readonly _buffers = new Map<string, BufferEntry>();
  public training = true;

  constructor() {
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const self = this;
    const callableTarget = (...args: unknown[]): unknown => proxy.__call__(...args);
    delete (callableTarget as unknown as Record<string, unknown>).length;
    delete (callableTarget as unknown as Record<string, unknown>).name;
    Object.setPrototypeOf(callableTarget, Object.getPrototypeOf(self));

    const handleAssign = (prop: string | symbol, value: unknown) => {
      if (typeof prop === 'string' && !prop.startsWith('_') && prop !== 'training') {
        if (value instanceof Parameter) {
          self._modules.delete(prop);
          self._buffers.delete(prop);
          self._parameters.set(prop, value);
        } else if (value instanceof Module) {
          self._parameters.delete(prop);
          self._buffers.delete(prop);
          self._modules.set(prop, value);
        } else {
          if (self._parameters.has(prop) && value === null) {
            self._parameters.set(prop, null);
          } else if (self._modules.has(prop) && value === null) {
            self._modules.set(prop, null);
          }
        }
      }
    };

    const proxy: Module = new Proxy(callableTarget as unknown as Module, {
      apply(_target, _thisArg, args) {
        return proxy.__call__(...args);
      },
      get(_target, prop) {
        const val = Reflect.get(self, prop, proxy);
        if (typeof val === 'function' && !(val instanceof Module)) {
          return val.bind(proxy);
        }
        return val;
      },
      set(_target, prop, value) {
        handleAssign(prop, value);
        return Reflect.set(self, prop, value);
      },
      defineProperty(_target, prop, descriptor) {
        if ('value' in descriptor) {
          handleAssign(prop, descriptor.value);
        }
        return Reflect.defineProperty(self, prop, descriptor);
      },
      deleteProperty(_target, prop) {
        if (typeof prop === 'string') {
          self._parameters.delete(prop);
          self._modules.delete(prop);
          self._buffers.delete(prop);
        }
        return Reflect.deleteProperty(self, prop);
      },
      has(_target, prop) {
        return Reflect.has(self, prop);
      },
      ownKeys() {
        return Reflect.ownKeys(self);
      },
      getOwnPropertyDescriptor(_target, prop) {
        return Reflect.getOwnPropertyDescriptor(self, prop);
      },
      getPrototypeOf() {
        return Reflect.getPrototypeOf(self);
      },
    });

    return proxy;
  }

  __call__(...args: any[]): any {
    return this.forward(...args);
  }

  abstract forward(...args: any[]): any;

  registerParameter(name: string, param: Parameter | null): void {
    if (!name || name.includes('.')) {
      throw new Error(`Invalid parameter name: "${name}"`);
    }
    this._modules.delete(name);
    this._buffers.delete(name);
    this._parameters.set(name, param);
    Reflect.set(this, name, param);
  }

  registerBuffer(name: string, tensor: Tensor | null, persistent = true): void {
    if (!name || name.includes('.')) {
      throw new Error(`Invalid buffer name: "${name}"`);
    }
    this._parameters.delete(name);
    this._modules.delete(name);
    this._buffers.set(name, { tensor, persistent });
    Reflect.set(this, name, tensor);
  }

  addModule(name: string, module: Module | null): void {
    if (!name || name.includes('.')) {
      throw new Error(`Invalid module name: "${name}"`);
    }
    this._parameters.delete(name);
    this._buffers.delete(name);
    this._modules.set(name, module);
    Reflect.set(this, name, module);
  }

  *namedParameters(prefix = '', recurse = true): Generator<[string, Parameter]> {
    const seen = new Set<Parameter>();
    for (const [name, param] of this._parameters.entries()) {
      if (param && !seen.has(param)) {
        seen.add(param);
        yield [prefix ? `${prefix}.${name}` : name, param];
      }
    }
    if (recurse) {
      for (const [modName, mod] of this._modules.entries()) {
        if (!mod) continue;
        const subPrefix = prefix ? `${prefix}.${modName}` : modName;
        for (const [name, param] of mod.namedParameters(subPrefix, true)) {
          if (!seen.has(param)) {
            seen.add(param);
            yield [name, param];
          }
        }
      }
    }
  }

  parameters(recurse = true): Parameter[] {
    const out: Parameter[] = [];
    for (const [, p] of this.namedParameters('', recurse)) {
      out.push(p);
    }
    return out;
  }

  *namedBuffers(prefix = '', recurse = true): Generator<[string, Tensor]> {
    const seen = new Set<Tensor>();
    for (const [name, entry] of this._buffers.entries()) {
      if (entry.tensor && !seen.has(entry.tensor)) {
        seen.add(entry.tensor);
        yield [prefix ? `${prefix}.${name}` : name, entry.tensor];
      }
    }
    if (recurse) {
      for (const [modName, mod] of this._modules.entries()) {
        if (!mod) continue;
        const subPrefix = prefix ? `${prefix}.${modName}` : modName;
        for (const [name, buf] of mod.namedBuffers(subPrefix, true)) {
          if (!seen.has(buf)) {
            seen.add(buf);
            yield [name, buf];
          }
        }
      }
    }
  }

  buffers(recurse = true): Tensor[] {
    const out: Tensor[] = [];
    for (const [, b] of this.namedBuffers('', recurse)) {
      out.push(b);
    }
    return out;
  }

  *namedModules(prefix = ''): Generator<[string, Module]> {
    yield [prefix, this];
    for (const [name, mod] of this._modules.entries()) {
      if (!mod) continue;
      const subPrefix = prefix ? `${prefix}.${name}` : name;
      yield* mod.namedModules(subPrefix);
    }
  }

  modules(): Module[] {
    const out: Module[] = [];
    for (const [, m] of this.namedModules()) {
      out.push(m);
    }
    return out;
  }

  train(mode = true): this {
    this.training = mode;
    for (const mod of this._modules.values()) {
      mod?.train(mode);
    }
    return this;
  }

  eval(): this {
    return this.train(false);
  }

  zeroGrad(setToNone = true): void {
    for (const p of this.parameters()) {
      if (setToNone) {
        p.zeroGrad();
      } else if (p.grad) {
        p.grad.zero_();
      }
    }
  }

  to(target: DType | DeviceType | { dtype?: DType; device?: DeviceType }): this {
    noGrad(() => {
      for (const [name, param] of this._parameters.entries()) {
        if (param) {
          const moved = new Parameter(param.to(target), param.requiresGrad);
          this.registerParameter(name, moved);
        }
      }
      for (const [name, entry] of this._buffers.entries()) {
        if (entry.tensor) {
          this.registerBuffer(name, entry.tensor.to(target), entry.persistent);
        }
      }
      for (const mod of this._modules.values()) {
        mod?.to(target);
      }
    });
    return this;
  }

  stateDict(destination: Record<string, Tensor> = {}, prefix = ''): Record<string, Tensor> {
    for (const [name, param] of this._parameters.entries()) {
      if (param) {
        destination[`${prefix}${name}`] = param.detach();
      }
    }
    for (const [name, entry] of this._buffers.entries()) {
      if (entry.tensor && entry.persistent) {
        destination[`${prefix}${name}`] = entry.tensor.detach();
      }
    }
    for (const [name, mod] of this._modules.entries()) {
      if (mod) {
        mod.stateDict(destination, `${prefix}${name}.`);
      }
    }
    return destination;
  }

  loadStateDict(stateDict: Record<string, Tensor>, strict = true): LoadStateDictResult {
    const missingKeys: string[] = [];
    const unexpectedKeys: string[] = [];
    const expectedKeys = new Set<string>();

    noGrad(() => {
      const loadRecursive = (mod: Module, prefix: string) => {
        for (const [name, param] of mod._parameters.entries()) {
          const fullKey = `${prefix}${name}`;
          if (!param) continue;
          expectedKeys.add(fullKey);
          const incoming = stateDict[fullKey];
          if (!incoming) {
            missingKeys.push(fullKey);
          } else {
            if (JSON.stringify(incoming.shape) !== JSON.stringify(param.shape)) {
              throw new Error(
                `Size mismatch for "${fullKey}": expected ${JSON.stringify(param.shape)}, got ${JSON.stringify(incoming.shape)}`
              );
            }
            param.copy_(incoming);
          }
        }
        for (const [name, entry] of mod._buffers.entries()) {
          if (!entry.persistent || !entry.tensor) continue;
          const fullKey = `${prefix}${name}`;
          expectedKeys.add(fullKey);
          const incoming = stateDict[fullKey];
          if (!incoming) {
            missingKeys.push(fullKey);
          } else {
            if (JSON.stringify(incoming.shape) !== JSON.stringify(entry.tensor.shape)) {
              throw new Error(
                `Size mismatch for "${fullKey}": expected ${JSON.stringify(entry.tensor.shape)}, got ${JSON.stringify(incoming.shape)}`
              );
            }
            entry.tensor.copy_(incoming);
          }
        }
        for (const [name, subMod] of mod._modules.entries()) {
          if (subMod) {
            loadRecursive(subMod, `${prefix}${name}.`);
          }
        }
      };

      loadRecursive(this, '');
    });

    for (const key of Object.keys(stateDict)) {
      if (!expectedKeys.has(key)) {
        unexpectedKeys.push(key);
      }
    }

    if (strict && (missingKeys.length > 0 || unexpectedKeys.length > 0)) {
      const parts: string[] = [];
      if (missingKeys.length > 0)
        parts.push(`Missing key(s) in state_dict: ${missingKeys.join(', ')}`);
      if (unexpectedKeys.length > 0)
        parts.push(`Unexpected key(s) in state_dict: ${unexpectedKeys.join(', ')}`);
      throw new Error(`Error(s) in loading stateDict:\n  ${parts.join('\n  ')}`);
    }

    return { missingKeys, unexpectedKeys };
  }
}
