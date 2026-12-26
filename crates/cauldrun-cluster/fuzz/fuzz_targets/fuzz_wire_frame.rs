#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    cauldrun_cluster::fuzz_decode_wire_frame(data);
});
