# Configuration Reference

NimbusDB reads its configuration from `/etc/nimbus/nimbus.toml`. Every setting can also be set with an environment variable prefixed with `NIMBUS_`, which takes precedence over the file.

| Setting | Default | Description |
|---------|---------|-------------|
| `cluster.name` | `nimbus` | Name shared by all nodes of a cluster. |
| `storage.data_dir` | `/var/lib/nimbus` | Directory for segment files. |
| `storage.memtable_mb` | `64` | Size of the in-memory write buffer before a flush. |
| `storage.compaction` | `leveled` | Compaction strategy: `leveled` or `tiered`. |
| `network.max_connections` | `10000` | Maximum concurrent client connections per node. |
| `request.timeout_ms` | `2000` | Server-side request timeout in milliseconds. |
| `cache.size_mb` | `1024` | Size of the block cache. |

Changes to `storage.*` settings require a node restart. Changes to `request.timeout_ms` and `cache.size_mb` are applied live with `nimbus admin reload`.

Use `tiered` compaction for write-heavy workloads; it reduces write amplification at the cost of more disk space.
