//! A thread reads a shared memory's size anew when it synchronizes with a
//! thread that grew it.
//!
//! An engine may keep the size of a shared memory once per thread and bring a
//! thread's copy up to date only when that thread next reaches an interrupt
//! check. V8 does: a growth asks every other isolate for an interrupt, and an
//! isolate that has not taken it yet still holds the size from before. Bulk
//! and atomic instructions are compared with that copy on every platform, and
//! so is every store wider than a byte on 64-bit ARM outside macOS, whose
//! partly out-of-bounds stores the engine may not leave to the page protection
//! that bounds the other accesses. A thread handed an address in pages another
//! thread has just grown, through a lock or a queue, therefore traps with
//! "memory access out of bounds" on an access that is in bounds.
//!
//! What one thread hands another passes through an atomic instruction the
//! second one reads with. So this pass
//!
//! * sends every `memory.grow` through a function that writes the size the
//!   memory has reached, in pages, to a word of the memory itself before it
//!   returns, and
//! * has every atomic instruction that reads (a load, a read-modify-write, a
//!   compare-and-exchange, a wait, a fence) followed by a call that compares
//!   that word with a global of the thread's own, the size its copy is known to
//!   have reached. Once the word has passed it, the call runs `memory.grow` by
//!   zero pages while `memory.size`, which reads the copy, is behind the word,
//!   and keeps the size it then reads in the global. Growing, by any amount,
//!   brings the calling thread's copy up to date.
//!
//! The global keeps the check to two reads and a comparison wherever it runs:
//! in Firefox `memory.size` is a call out of the module, several times the cost
//! of the atomic instruction it would follow.
//!
//! An address a thread learns without one, such as from a message a worker is
//! posted, reaches the module through a call from JavaScript, which is an
//! interrupt check.

use super::threads::ThreadCount;
use crate::wasm_conventions;
use anyhow::Error;
use walrus::ir::*;
use walrus::{
    ConstExpr, FunctionBuilder, FunctionId, FunctionKind, LocalFunction, MemoryId, Module, ValType,
};

/// Run the pass over every function of `module`, whose threading transform
/// answered `threads`. It leaves a memory that cannot grow as it is.
pub fn run(module: &mut Module, threads: ThreadCount) -> Result<(), Error> {
    let memory = wasm_conventions::get_memory(module)?;
    let of = module.memories.get(memory);
    if of.maximum != Some(of.initial) {
        rewrite(module, memory, threads.pages_reached_addr())?;
    }
    Ok(())
}

fn rewrite(module: &mut Module, memory: MemoryId, reached: i32) -> Result<(), Error> {
    let read: Vec<_> = module
        .funcs
        .iter_local()
        .filter(|(_, func)| {
            func.kept_body()
                .is_some_and(|body| body.grows_memory() || body.reads_atomically())
        })
        .map(|(id, _)| id)
        .collect();
    for id in read {
        module.read_function_body(id)?;
    }

    let mut rewrites = Vec::new();
    for (id, func) in module.funcs.iter_local() {
        if func.kept_body().is_some() {
            continue;
        }
        let sites = sites(func, memory);
        if !sites.is_empty() {
            rewrites.push((id, sites));
        }
    }
    let grow = grow(module, memory, reached);
    let see = see(module, memory, reached);
    for (id, sites) in rewrites {
        let FunctionKind::Local(func) = &mut module.funcs.get_mut(id).kind else {
            unreachable!("a function with instructions is local");
        };
        // From the end of each sequence on, so that a site's index holds while
        // the ones after it are rewritten.
        for (seq, index, site) in sites.into_iter().rev() {
            let instrs = &mut func.block_mut(seq).instrs;
            let at = instrs[index].1;
            match site {
                Site::Grows => instrs[index].0 = Call { func: grow }.into(),
                Site::Reads => instrs.insert(index + 1, (Call { func: see }.into(), at)),
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Site {
    Grows,
    Reads,
}

impl Site {
    fn of(instr: &Instr, grown: MemoryId) -> Option<Site> {
        match instr {
            Instr::MemoryGrow(MemoryGrow { memory }) if *memory == grown => Some(Site::Grows),
            Instr::Load(Load { kind, .. }) if kind.atomic() => Some(Site::Reads),
            Instr::AtomicRmw(_)
            | Instr::Cmpxchg(_)
            | Instr::AtomicWait(_)
            | Instr::AtomicFence(_) => Some(Site::Reads),
            _ => None,
        }
    }
}

/// The instructions of `func` to rewrite, in the order of their sequences and
/// of their places in each.
fn sites(func: &LocalFunction, memory: MemoryId) -> Vec<(InstrSeqId, usize, Site)> {
    struct Sites(MemoryId, Vec<(InstrSeqId, usize, Site)>);
    impl<'a> Visitor<'a> for Sites {
        fn start_instr_seq(&mut self, seq: &'a InstrSeq) {
            for (index, (instr, _)) in seq.instrs.iter().enumerate() {
                if let Some(site) = Site::of(instr, self.0) {
                    self.1.push((seq.id(), index, site));
                }
            }
        }
    }
    let mut sites = Sites(memory, Vec::new());
    dfs_in_order(&mut sites, func, func.entry_block());
    sites.1
}

const WORD: MemArg = MemArg {
    align: 4,
    offset: 0,
};

/// `memory.grow`, with the size the memory has reached written to the word at
/// `reached` before the pages are the caller's to hand out.
fn grow(module: &mut Module, memory: MemoryId, reached: i32) -> FunctionId {
    let [pages, before, size, seen, was] = [(); 5].map(|()| module.locals.add(ValType::I32));
    let mut builder = FunctionBuilder::new(&mut module.types, &[ValType::I32], &[ValType::I32]);
    builder.name("__wbindgen_memory_grow".into());
    let mut body = builder.func_body();
    body.local_get(pages)
        .memory_grow(memory)
        .local_tee(before)
        .i32_const(-1)
        .binop(BinaryOp::I32Ne)
        .if_else(
            None,
            |grown| {
                grown
                    .local_get(before)
                    .local_get(pages)
                    .binop(BinaryOp::I32Add)
                    .local_set(size)
                    .i32_const(reached)
                    .load(memory, LoadKind::I32 { atomic: true }, WORD)
                    .local_set(seen);
                // Two threads may grow at once and come here in either order:
                // the word only ever rises.
                grown.block(None, |written| {
                    let done = written.id();
                    written.loop_(None, |again| {
                        let next = again.id();
                        again
                            .local_get(seen)
                            .local_get(size)
                            .binop(BinaryOp::I32GeU)
                            .br_if(done)
                            .i32_const(reached)
                            .local_get(seen)
                            .local_tee(was)
                            .local_get(size)
                            .cmpxchg(memory, AtomicWidth::I32, WORD)
                            .local_tee(seen)
                            .local_get(was)
                            .binop(BinaryOp::I32Ne)
                            .br_if(next);
                    });
                });
            },
            |_| {},
        )
        .local_get(before);
    builder.finish(vec![pages], &mut module.funcs)
}

/// Bring this thread's copy of the memory's size up to date once the word at
/// `reached` has passed the size the copy is known to have reached.
fn see(module: &mut Module, memory: MemoryId, reached: i32) -> FunctionId {
    // Each thread has an instance, and so a global, of its own. It never holds
    // more than `memory.size` answers on the thread, whose size only rises.
    let known =
        module
            .globals
            .add_local(ValType::I32, true, false, ConstExpr::Value(Value::I32(0)));
    module.globals.get_mut(known).name = Some("__wbindgen_memory_known".into());

    let mut builder = FunctionBuilder::new(&mut module.types, &[], &[]);
    builder.name("__wbindgen_memory_seen".into());
    builder
        .func_body()
        .i32_const(reached)
        .load(memory, LoadKind::I32 { atomic: false }, WORD)
        .global_get(known)
        .binop(BinaryOp::I32GtU)
        .if_else(
            None,
            |passed| {
                passed.block(None, |current| {
                    let done = current.id();
                    // Until it is up to date: the head of a loop is an
                    // interrupt check as well.
                    current.loop_(None, |again| {
                        let next = again.id();
                        again
                            .i32_const(reached)
                            .load(memory, LoadKind::I32 { atomic: false }, WORD)
                            .memory_size(memory)
                            .binop(BinaryOp::I32LeU)
                            .br_if(done)
                            .i32_const(0)
                            .memory_grow(memory)
                            .drop()
                            .br(next);
                    });
                });
                passed.memory_size(memory).global_set(known);
            },
            |_| {},
        );
    builder.finish(vec![], &mut module.funcs)
}

#[cfg(test)]
mod tests {
    use crate::transforms::parse_wat;

    /// The module after the pass, printed, once it validates.
    fn transformed(body: &str) -> String {
        let mut module = parse_wat(&format!(
            r#"(module
                (import "env" "memory" (memory 1 9 shared))
                (func $f (export "f") (param i32) {body}))"#
        ));
        let memory = module.get_memory_id().unwrap();
        super::rewrite(&mut module, memory, 64).unwrap();
        walrus::passes::gc::run(&mut module);
        let wasm = module.emit_wasm();
        let features = wasmparser::WasmFeatures::default() | wasmparser::WasmFeatures::THREADS;
        wasmparser::Validator::new_with_features(features)
            .validate_all(&wasm)
            .unwrap();
        wasmprinter::print_bytes(&wasm).unwrap()
    }

    /// The instructions of the function named `name`, one a line.
    fn instructions<'a>(printed: &'a str, name: &str) -> Vec<&'a str> {
        let start = printed.find(&format!("(func ${name} ")).unwrap();
        let func = &printed[start..];
        let func = &func[..func.find("\n  )").unwrap()];
        func.lines().skip(1).map(str::trim).collect()
    }

    const SEEN: &str = "call $__wbindgen_memory_seen";

    #[test]
    fn a_thread_looks_at_the_size_after_each_atomic_it_reads_with() {
        for read in [
            "(i32.atomic.load (local.get 0))",
            "(i64.atomic.load32_u (local.get 0))",
            "(i32.atomic.rmw8.xchg_u (local.get 0) (i32.const 1))",
            "(i64.atomic.rmw.cmpxchg (local.get 0) (i64.const 1) (i64.const 2))",
            "(memory.atomic.wait32 (local.get 0) (i32.const 1) (i64.const 2))",
        ] {
            // Twice, once in a nested sequence.
            let printed = transformed(&format!(
                "(drop {read}) (if (local.get 0) (then (drop {read})))"
            ));
            let op = read[1..].split(' ').next().unwrap();
            let f = instructions(&printed, "f");
            let after: Vec<&str> = f
                .iter()
                .zip(&f[1..])
                .filter(|(instr, _)| instr.starts_with(op))
                .map(|(_, next)| *next)
                .collect();
            assert_eq!(after, [SEEN, SEEN], "{printed}");
        }
        let printed = transformed("(atomic.fence)");
        assert_eq!(instructions(&printed, "f"), ["atomic.fence", SEEN]);
    }

    #[test]
    fn an_instruction_that_reads_nothing_of_another_thread_stays() {
        let printed = transformed(
            "(i32.store (local.get 0) (i32.load (local.get 0)))
             (i32.atomic.store (local.get 0) (i32.const 1))
             (memory.copy (local.get 0) (local.get 0) (i32.const 9))
             (drop (memory.atomic.notify (local.get 0) (i32.const 1)))",
        );
        assert!(!printed.contains("__wbindgen_memory_"), "{printed}");
    }

    #[test]
    fn a_growth_states_the_size_it_reached_before_it_returns() {
        let printed = transformed(
            "(drop (memory.grow (i32.const 2))) (drop (i32.atomic.load (local.get 0)))",
        );
        let f = instructions(&printed, "f");
        assert!(!f.iter().any(|i| i.starts_with("memory.grow")), "{printed}");
        assert!(f.contains(&"call $__wbindgen_memory_grow"), "{printed}");

        let at = |instrs: &[&str], what: &str| {
            let found = instrs.iter().position(|i| i.starts_with(what));
            found.unwrap_or_else(|| panic!("no {what}: {printed}"))
        };
        let grow = instructions(&printed, "__wbindgen_memory_grow");
        assert!(at(&grow, "memory.grow") < at(&grow, "i32.atomic.rmw.cmpxchg"));
        assert!(grow.contains(&"i32.const 64"), "{printed}");

        let seen = instructions(&printed, "__wbindgen_memory_seen");
        assert_eq!(
            seen,
            [
                "i32.const 64",
                "i32.load",
                "global.get $__wbindgen_memory_known",
                "i32.gt_u",
                "if ;; label = @1",
                "block ;; label = @2",
                "loop ;; label = @3",
                "i32.const 64",
                "i32.load",
                "memory.size",
                "i32.le_u",
                "br_if 1 (;@2;)",
                "i32.const 0",
                "memory.grow",
                "drop",
                "br 0 (;@3;)",
                "end",
                "end",
                "memory.size",
                "global.set $__wbindgen_memory_known",
                "else",
                "end"
            ]
        );
    }
}
