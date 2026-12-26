#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    cauldrun_cluster::fuzz_parse_pairing_uri(data);
});
