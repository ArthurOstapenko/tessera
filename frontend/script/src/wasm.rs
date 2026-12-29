//! QuickJS compiled to wasm, run in wasmi.

use crate::{Array, Error, Limits};
use flate2::read::GzDecoder;
use serde_json::Value;
use std::cell::RefCell;
use std::io::Read;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};
use wasmi::{
    Caller, Config, Engine, Instance, Linker, Memory, Module, Store, StoreLimits,
    StoreLimitsBuilder, Val,
};

/// Host functions a script calls as `host(name, args)`.
pub type Host = Rc<RefCell<dyn FnMut(&str, Value) -> Result<Value, String>>>;

/// Why a guest call stopped early.
enum Trap {
    Fuel,
    Memory,
    Other(String),
}

struct Inner {
    engine: Engine,
    module: Module,
}

/// The compiled QuickJS wasm guest. Cheap to clone and `Send`.
#[derive(Clone)]
pub struct Guest(Arc<Inner>);

impl Guest {
    /// Compiles a QuickJS guest wasm binary for wasmi.
    pub fn new(bytes: &[u8]) -> Result<Self, Error> {
        let mut config = Config::default();
        config.consume_fuel(true);
        // wasmi evaluates extended constants recursively: a deep one overflows.
        config.wasm_extended_const(false);
        let engine = Engine::new(&config);
        let module = Module::new(&engine, bytes).map_err(|e| guest("guest", e))?;
        Ok(Self(Arc::new(Inner { engine, module })))
    }

    /// Unpacks and compiles the bundled QuickJS wasm guest.
    pub fn bundled() -> Result<Self, Error> {
        let mut bytes = Vec::with_capacity(tessera_quickjs_wasm::WASM_LEN);
        GzDecoder::new(tessera_quickjs_wasm::WASM_GZ)
            .read_to_end(&mut bytes)
            .map_err(|e| guest("guest", e))?;
        Self::new(&bytes)
    }

    /// The bundled guest, compiled once per process.
    pub fn shared() -> Result<&'static Self, Error> {
        static SHARED: OnceLock<Guest> = OnceLock::new();
        if let Some(guest) = SHARED.get() {
            return Ok(guest);
        }
        let compiled = Self::bundled()?;
        Ok(SHARED.get_or_init(|| compiled))
    }

    fn start(&self, name: &str, limits: &Limits, host: Option<Host>) -> Result<Live, Trap> {
        let other = |e: &dyn std::fmt::Display| Trap::Other(e.to_string());
        let memory = StoreLimitsBuilder::new().memory_size(limits.memory);
        let data = Data {
            limits: memory.build(),
            name: name.into(),
            host,
            reply: Vec::new(),
        };
        let mut store = Store::new(&self.0.engine, data);
        store.limiter(|d| &mut d.limits);
        store.set_fuel(limits.fuel).map_err(|e| other(&e))?;
        let mut linker = Linker::<Data>::new(&self.0.engine);
        let log = |mut caller: Caller<Data>, at: u32, len: u32| {
            let memory = caller.get_export("memory").and_then(|e| e.into_memory());
            if let Some(memory) = memory {
                let (bytes, data) = memory.data_and_store_mut(&mut caller);
                eprintln!("{}: {}", data.name, text(bytes, at, len));
            }
        };
        linker
            .func_wrap("env", "tessera_log", log)
            .map_err(|e| other(&e))?;
        let call = |mut caller: Caller<Data>, np: u32, nl: u32, ap: u32, al: u32| {
            let memory = caller.get_export("memory").and_then(|e| e.into_memory());
            let Some(memory) = memory else { return 0 };
            let (bytes, data) = memory.data_and_store_mut(&mut caller);
            let (name, args) = (text(bytes, np, nl), text(bytes, ap, al));
            data.reply = reply(data.host.as_ref(), &name, &args);
            data.reply.len() as u32
        };
        linker
            .func_wrap("env", "tessera_host", call)
            .map_err(|e| other(&e))?;
        let copy = |mut caller: Caller<Data>, at: u32| {
            let memory = caller.get_export("memory").and_then(|e| e.into_memory());
            let Some(memory) = memory else { return };
            let (bytes, data) = memory.data_and_store_mut(&mut caller);
            let to = bytes.get_mut(at as usize..at as usize + data.reply.len());
            if let Some(to) = to {
                to.copy_from_slice(&data.reply);
            }
        };
        linker
            .func_wrap("env", "tessera_reply", copy)
            .map_err(|e| other(&e))?;
        // A fixed clock keeps runs repeatable.
        linker
            .func_wrap("env", "__rquickjs_host_now_us", || -> f64 { 0.0 })
            .map_err(|e| other(&e))?;
        let instance = linker
            .instantiate_and_start(&mut store, &self.0.module)
            .map_err(trap)?;
        let memory = instance
            .get_memory(&store, "memory")
            .ok_or_else(|| Trap::Other("no memory export".into()))?;
        Ok(Live {
            store,
            memory,
            instance,
        })
    }
}

struct Data {
    limits: StoreLimits,
    name: String,
    host: Option<Host>,
    /// The last host call's reply, until the guest copies it.
    reply: Vec<u8>,
}

struct Live {
    store: Store<Data>,
    memory: Memory,
    instance: Instance,
}

impl Live {
    fn call(&mut self, name: &str, args: &[u32]) -> Result<u32, Trap> {
        let f = self
            .instance
            .get_func(&self.store, name)
            .ok_or_else(|| Trap::Other(format!("no export {name}")))?;
        let args: Vec<Val> = args.iter().map(|&a| Val::I32(a as i32)).collect();
        let mut out = [Val::I32(0)];
        let n = f.ty(&self.store).results().len().min(1);
        f.call(&mut self.store, &args, &mut out[..n])
            .map_err(trap)?;
        Ok(out[0].i32().unwrap_or_default() as u32)
    }

    fn memory(&mut self) -> &mut [u8] {
        self.memory.data_mut(&mut self.store)
    }

    fn set_fuel(&mut self, fuel: u64) -> Result<(), String> {
        self.store.set_fuel(fuel).map_err(|e| e.to_string())
    }
}

fn trap(e: wasmi::Error) -> Trap {
    let text = e.to_string();
    match e.as_trap_code() {
        Some(wasmi::core::TrapCode::OutOfFuel) => Trap::Fuel,
        _ if text.contains("memory") || text.contains("unreachable") => Trap::Memory,
        _ => Trap::Other(text),
    }
}

/// A failure inside the guest machinery, not in the script.
fn guest(name: &str, e: impl std::fmt::Display) -> Error {
    Error::Thrown(name.into(), format!("wasm guest: {e}"))
}

/// Guest text at `at`, empty when out of bounds.
fn text(memory: &[u8], at: u32, len: u32) -> String {
    let bytes = memory.get(at as usize..(at as usize).saturating_add(len as usize));
    String::from_utf8_lossy(bytes.unwrap_or_default()).into_owned()
}

/// The reply JSON for one host call from the guest.
fn reply(host: Option<&Host>, name: &str, args: &str) -> Vec<u8> {
    let args = serde_json::from_str(args).unwrap_or(Value::Null);
    let out = match host {
        Some(host) => (host.borrow_mut())(name, args),
        None => Err(format!("no host function {name}")),
    };
    let out = match out {
        Ok(ok) => serde_json::json!({ "ok": ok }),
        Err(error) => serde_json::json!({ "error": error }),
    };
    out.to_string().into_bytes()
}

/// A script in its own guest instance.
pub(crate) struct Wasm {
    guest: Guest,
    name: String,
    source: String,
    limits: Limits,
    host: Option<Host>,
    /// `None` after a trap, so the next call starts fresh.
    live: Option<Live>,
}

impl Wasm {
    pub fn load(
        guest: &Guest,
        name: &str,
        source: &str,
        limits: Limits,
        host: Option<Host>,
    ) -> Result<Self, Error> {
        let mut wasm = Self {
            guest: guest.clone(),
            name: name.into(),
            source: source.into(),
            limits,
            host,
            live: None,
        };
        wasm.reset()?;
        Ok(wasm)
    }

    pub fn reset(&mut self) -> Result<(), Error> {
        self.live = None;
        self.live = Some(self.start()?);
        Ok(())
    }

    pub fn has(&mut self, function: &str) -> bool {
        let Some(mut live) = self.live.take() else {
            return false;
        };
        let found = self.run(&mut live, |live, put| {
            let n = put(live, function.as_bytes())?;
            self.call_vm(live, "has", &[n.0, n.1])
        });
        self.live = Some(live);
        found.is_ok_and(|f| f == 1)
    }

    pub fn call(
        &mut self,
        function: &str,
        context: &str,
        arrays: &mut [Array],
    ) -> Result<Value, Error> {
        let mut live = match self.live.take() {
            Some(live) => live,
            None => self.start()?,
        };
        let out = self.call_live(&mut live, function, context, arrays);
        // A trapped guest is in an unknown state.
        let trapped = matches!(&out, Err(Error::Fuel(..)) | Err(Error::Memory(..)));
        if !trapped {
            self.live = Some(live);
        }
        out
    }

    /// A new instance with the module loaded.
    fn start(&self) -> Result<Live, Error> {
        let mut live = self
            .guest
            .start(&self.name, &self.limits, self.host.clone())
            .map_err(|t| self.trapped(t))?;
        let budget = self.limits.memory as u32 / 4 * 3;
        let status = self.run(&mut live, |live, put| {
            let n = put(live, self.name.as_bytes())?;
            let s = put(live, self.source.as_bytes())?;
            self.call_vm(live, "load", &[n.0, n.1, s.0, s.1, budget])
        })?;
        self.status(&mut live, status)?;
        Ok(live)
    }

    fn call_vm(&self, live: &mut Live, name: &str, args: &[u32]) -> Result<u32, Error> {
        live.call(name, args).map_err(|t| self.trapped(t))
    }

    /// Runs `f` with `put`, then frees what `put` copied in.
    fn run<T>(
        &self,
        live: &mut Live,
        f: impl FnOnce(
            &mut Live,
            &mut dyn FnMut(&mut Live, &[u8]) -> Result<(u32, u32), Error>,
        ) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut held = Vec::new();
        let mut put = |live: &mut Live, bytes: &[u8]| -> Result<(u32, u32), Error> {
            let (at, len) = self.alloc(live, bytes.len())?;
            live.memory()[at as usize..][..bytes.len()].copy_from_slice(bytes);
            held.push((at, len));
            Ok((at, len))
        };
        let out = f(live, &mut put);
        for (at, len) in held {
            let _ = live.call("buf_free", &[at, len]);
        }
        out
    }

    /// Guest memory for `len` bytes, checked against the memory bounds.
    fn alloc(&self, live: &mut Live, len: usize) -> Result<(u32, u32), Error> {
        let at = self.call_vm(live, "buf_alloc", &[len as u32])?;
        if live.memory().len() < at as usize + len {
            return Err(guest(&self.name, "allocation out of bounds"));
        }
        Ok((at, len as u32))
    }

    /// The guest's output text after a call.
    fn output(&self, live: &mut Live) -> Result<String, Error> {
        let at = self.call_vm(live, "out_ptr", &[])? as usize;
        let len = self.call_vm(live, "out_len", &[])? as usize;
        let bytes = live.memory().get(at..at + len);
        let bytes = bytes.ok_or_else(|| guest(&self.name, "output out of bounds"))?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    /// The result for a guest status and its output text.
    fn status(&self, live: &mut Live, status: u32) -> Result<String, Error> {
        let out = self.output(live)?;
        let name = self.name.clone();
        match status {
            0 => Ok(out),
            2 => Err(Error::Memory(name, self.limits.memory)),
            3 => Err(Error::Missing(name, out)),
            _ => Err(Error::Thrown(name, out)),
        }
    }

    /// The error for a trap. The instance is then unusable.
    fn trapped(&self, trap: Trap) -> Error {
        let name = self.name.clone();
        match trap {
            Trap::Fuel => Error::Fuel(name, self.limits.fuel),
            Trap::Memory => Error::Memory(name, self.limits.memory),
            Trap::Other(text) => guest(&name, text),
        }
    }

    fn call_live(
        &self,
        live: &mut Live,
        function: &str,
        context: &str,
        arrays: &mut [Array],
    ) -> Result<Value, Error> {
        live.set_fuel(self.limits.fuel)
            .map_err(|e| guest(&self.name, e))?;
        let status = self.run(live, |live, put| {
            let f = put(live, function.as_bytes())?;
            let c = put(live, context.as_bytes())?;
            let mut desc = Vec::new();
            for (name, data) in arrays.iter() {
                let n = put(live, name.as_bytes())?;
                // The guest takes ownership of this buffer.
                let (at, len) = self.alloc(live, data.len() * 4)?;
                let to = &mut live.memory()[at as usize..][..len as usize];
                for (to, v) in to.as_chunks_mut::<4>().0.iter_mut().zip(data.iter()) {
                    *to = v.to_ne_bytes();
                }
                desc.extend([n.0, n.1, at, data.len() as u32]);
            }
            let bytes: Vec<u8> = desc.iter().flat_map(|v| v.to_le_bytes()).collect();
            let d = put(live, &bytes)?;
            let args = [f.0, f.1, c.0, c.1, d.0, arrays.len() as u32];
            let status = self.call_vm(live, "call", &args)?;
            if status == 0 {
                let memory = live.memory();
                for (i, (_, data)) in arrays.iter_mut().enumerate() {
                    let field = d.0 as usize + i * 16 + 8;
                    let at = memory.get(field..field + 4).and_then(|b| b.try_into().ok());
                    let at = at.ok_or_else(|| guest(&self.name, "bad descriptor"))?;
                    let at = u32::from_le_bytes(at) as usize;
                    let from = memory.get(at..at + data.len() * 4);
                    let from = from.ok_or_else(|| guest(&self.name, "array out of bounds"))?;
                    for (to, b) in data.iter_mut().zip(from.as_chunks::<4>().0) {
                        *to = f32::from_ne_bytes(*b);
                    }
                }
            }
            Ok(status)
        })?;
        let out = self.status(live, status)?;
        serde_json::from_str(&out).map_err(|_| Error::Return(self.name.clone(), function.into()))
    }
}
