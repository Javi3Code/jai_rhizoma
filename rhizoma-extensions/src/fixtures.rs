//! Small real WebAssembly component fixtures built in-test (no external downloads,
//! no prebuilt binary).
//!
//! Every fixture is a complete component that imports the `rhizoma:extension/host`
//! interface of the world declared in [`crate::sandbox`] and exports `run`. They
//! are plain WAT text, compiled by the Wasmtime `wat` parser at test time, so the
//! fixture is auditable line by line and nothing is fetched from the network.
//!
//! Layout of the fixture guest memory (byte offsets the guest program uses):
//!
//! | Offset | Content | Used by |
//! | --- | --- | --- |
//! | 0 | `key1` (4 bytes) | `read-page` key |
//! | 16 | `payload-body` (12 bytes) | `write-record` payload |
//! | 32 | `strategy-a` (10 bytes) | `register-strategy` id |
//! | 48 | `kind-a` (6 bytes) | `register-kind` id |
//! | 64 | `tool-a` (6 bytes) | `provide-tool` id |
//! | 80 | `done` (4 bytes) | `run` result |
//! | 96 | `grew` (4 bytes) | `run` result of the memory-grow fixture |
//! | 512 | return area of the exported `run` | canonical ABI |
//! | 1024.. | return areas of the lowered host calls | canonical ABI |

/// Key the `reader_writer` fixture reads through `read-page`.
pub const GUEST_READ_KEY: &str = "key1";
/// Offset the `reader_writer` fixture passes to `read-page`.
pub const GUEST_READ_OFFSET: u32 = 0;
/// Length the `reader_writer` fixture passes to `read-page`.
pub const GUEST_READ_LEN: u32 = 16;
/// Payload the `reader_writer` fixture writes through `write-record`.
pub const GUEST_WRITE_PAYLOAD: &str = "payload-body";
/// Strategy id the `registrars` fixture registers.
pub const GUEST_STRATEGY_ID: &str = "strategy-a";
/// Kind id the `registrars` fixture registers.
pub const GUEST_KIND_ID: &str = "kind-a";
/// Tool id the `registrars` fixture provides.
pub const GUEST_TOOL_ID: &str = "tool-a";
/// Result string the `reader_writer` and `registrars` fixtures return.
pub const GUEST_OK_RESULT: &str = "done";
/// Result string the `memory_grower` fixture returns when growth is denied.
pub const GUEST_GREW_RESULT: &str = "grew";

/// Builds a component whose guest module contains `run_function`.
fn component_with_run(run_function: &str) -> String {
    format!(
        r#"(component
  (import "rhizoma:extension/host" (instance $host
    (export "read-page" (func
      (param "key" string) (param "offset" u32) (param "len" u32)
      (result (result (list u8) (error string)))))
    (export "write-record" (func
      (param "payload" string) (result (result string (error string)))))
    (export "register-strategy" (func
      (param "id" string) (result (result bool (error string)))))
    (export "register-kind" (func
      (param "kind" string) (result (result bool (error string)))))
    (export "provide-tool" (func
      (param "tool" string) (result (result bool (error string)))))
  ))
  (alias export $host "read-page" (func $read_page))
  (alias export $host "write-record" (func $write_record))
  (alias export $host "register-strategy" (func $register_strategy))
  (alias export $host "register-kind" (func $register_kind))
  (alias export $host "provide-tool" (func $provide_tool))
  (core module $memories
    (memory (export "memory") 1)
    (global $heap (mut i32) (i32.const 8192))
    (func (export "realloc") (param i32 i32 i32 i32) (result i32)
      (local $ptr i32)
      (local.set $ptr
        (i32.and
          (i32.add (global.get $heap) (i32.sub (local.get 2) (i32.const 1)))
          (i32.sub (i32.const 0) (local.get 2))))
      (global.set $heap (i32.add (local.get $ptr) (local.get 3)))
      (local.get $ptr))
  )
  (core instance $memories_inst (instantiate $memories))
  (alias core export $memories_inst "memory" (core memory $mem))
  (alias core export $memories_inst "realloc" (core func $realloc_fn))
  (core func $read_page_lower (canon lower (func $read_page)
    (memory $mem) (realloc $realloc_fn) string-encoding=utf8))
  (core func $write_record_lower (canon lower (func $write_record)
    (memory $mem) (realloc $realloc_fn) string-encoding=utf8))
  (core func $register_strategy_lower (canon lower (func $register_strategy)
    (memory $mem) (realloc $realloc_fn) string-encoding=utf8))
  (core func $register_kind_lower (canon lower (func $register_kind)
    (memory $mem) (realloc $realloc_fn) string-encoding=utf8))
  (core func $provide_tool_lower (canon lower (func $provide_tool)
    (memory $mem) (realloc $realloc_fn) string-encoding=utf8))
  (core instance $imports
    (export "memory" (memory $mem))
    (export "read-page" (func $read_page_lower))
    (export "write-record" (func $write_record_lower))
    (export "register-strategy" (func $register_strategy_lower))
    (export "register-kind" (func $register_kind_lower))
    (export "provide-tool" (func $provide_tool_lower))
  )
  (core module $guest
    (import "env" "memory" (memory 1))
    (import "env" "read-page" (func $read_page (param i32 i32 i32 i32 i32)))
    (import "env" "write-record" (func $write_record (param i32 i32 i32)))
    (import "env" "register-strategy" (func $register_strategy (param i32 i32 i32)))
    (import "env" "register-kind" (func $register_kind (param i32 i32 i32)))
    (import "env" "provide-tool" (func $provide_tool (param i32 i32 i32)))
    (data (i32.const 0) "key1")
    (data (i32.const 16) "payload-body")
    (data (i32.const 32) "strategy-a")
    (data (i32.const 48) "kind-a")
    (data (i32.const 64) "tool-a")
    (data (i32.const 80) "done")
    (data (i32.const 96) "grew")
    {run_function}
  )
  (core instance $guest_inst (instantiate $guest (with "env" (instance $imports))))
  (alias core export $guest_inst "run" (core func $run_core))
  (func (export "run") (result (result string (error string)))
    (canon lift (core func $run_core) (memory $mem) (realloc $realloc_fn) string-encoding=utf8))
)
"#
    )
}

/// Guest that attempts one paged read and one scoped write, then reports `done`
/// regardless of the host answers (so a denial is observed in the host audit log
/// and the probe state, never hidden by a guest error).
pub fn reader_writer() -> String {
    component_with_run(
        r#"(func (export "run") (result i32)
      (call $read_page (i32.const 0) (i32.const 4) (i32.const 0) (i32.const 16) (i32.const 1024))
      (call $write_record (i32.const 16) (i32.const 12) (i32.const 2048))
      (i32.store (i32.const 512) (i32.const 0))
      (i32.store (i32.const 516) (i32.const 80))
      (i32.store (i32.const 520) (i32.const 4))
      (i32.const 512))"#,
    )
}

/// Guest that attempts to register a strategy, a memory kind and a tool.
pub fn registrars() -> String {
    component_with_run(
        r#"(func (export "run") (result i32)
      (call $register_strategy (i32.const 32) (i32.const 10) (i32.const 1024))
      (call $register_kind (i32.const 48) (i32.const 6) (i32.const 2048))
      (call $provide_tool (i32.const 64) (i32.const 6) (i32.const 3072))
      (i32.store (i32.const 512) (i32.const 0))
      (i32.store (i32.const 516) (i32.const 80))
      (i32.store (i32.const 520) (i32.const 4))
      (i32.const 512))"#,
    )
}

/// Guest that calls no host function and returns `done` (per-call overhead baseline).
pub fn ok_only() -> String {
    component_with_run(
        r#"(func (export "run") (result i32)
      (i32.store (i32.const 512) (i32.const 0))
      (i32.store (i32.const 516) (i32.const 80))
      (i32.store (i32.const 520) (i32.const 4))
      (i32.const 512))"#,
    )
}

/// Guest that traps with `unreachable`.
pub fn trapper() -> String {
    component_with_run(
        r#"(func (export "run") (result i32)
      unreachable)"#,
    )
}

/// Guest that loops forever (bounded only by fuel or the epoch deadline).
pub fn looper() -> String {
    component_with_run(
        r#"(func (export "run") (result i32)
      (loop $spin (br $spin))
      (i32.const 512))"#,
    )
}

/// Guest that tries to grow its linear memory by 8 pages (512 KiB) and reports
/// `grew` afterwards.
pub fn memory_grower() -> String {
    component_with_run(
        r#"(func (export "run") (result i32)
      (drop (memory.grow (i32.const 8)))
      (i32.store (i32.const 512) (i32.const 0))
      (i32.store (i32.const 516) (i32.const 96))
      (i32.store (i32.const 520) (i32.const 4))
      (i32.const 512))"#,
    )
}
