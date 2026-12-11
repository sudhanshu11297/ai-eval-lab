# Monitoring NimbusDB

Each node exposes Prometheus metrics at `http://<node>:7480/metrics`.

## Key metrics

| Metric | Type | Meaning |
|--------|------|---------|
| `nimbus_requests_total{op, status}` | counter | Client requests by operation (get, put, delete) and status. |
| `nimbus_request_duration_seconds` | histogram | Server-side request latency. |
| `nimbus_shard_count` | gauge | Shards owned by the node. |
| `nimbus_compaction_pending_bytes` | gauge | Bytes waiting for compaction. |
| `nimbus_raft_leader_changes_total` | counter | Leader elections; frequent changes indicate network problems. |

## Recommended alerts

- P99 read latency above 50 ms for 10 minutes.
- `nimbus_compaction_pending_bytes` above 20 GB: the node cannot keep up with writes.
- More than 3 leader changes per shard in 5 minutes.

A ready-made Grafana dashboard is published with ID 99001.
