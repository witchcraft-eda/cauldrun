# `cauldrun-cluster`

Domain-neutral, `#![forbid(unsafe_code)]` distributed task-offload transport, SHA-256 content-addressed blob cache, remote cancellation preemption (`< 50 ms`), and fault-tolerant deterministic replay for [`cauldrun`](https://crates.io/crates/cauldrun).

```rust,no_run
use cauldrun_cluster::{
    BlobStore, ChunkSpec, ClusterCancelToken, ClusterClient, ClusterJob, ClusterWorker,
    JobLimits, WorkerCapabilities,
};
use std::sync::Arc;

let worker = ClusterWorker::bind(
    "127.0.0.1:0".parse().unwrap(),
    WorkerCapabilities::detect_local("workstation-1"),
    Arc::new(BlobStore::in_memory()),
    |ctx, payload| Ok(payload.to_vec()),
)
.unwrap();

let client = ClusterClient::connect(&[worker.local_addr()]).unwrap();
let job = ClusterJob::new(42, vec![ChunkSpec::new(0, b"corner-0".to_vec())])
    .with_limits(JobLimits::default());
let report = client.submit_job(&job, &ClusterCancelToken::none()).unwrap();
assert_eq!(report.results.len(), 1);
```
