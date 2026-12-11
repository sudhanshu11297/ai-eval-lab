# Troubleshooting

## "ERR_SHARD_UNAVAILABLE"

The shard has lost its majority of replicas (for example, two of three nodes are down). Restore the failed nodes; NimbusDB will not serve writes for that shard until a majority is back.

## High read latency

1. Check `nimbus_compaction_pending_bytes`. A large backlog means reads touch many segment files.
2. Check the block cache hit ratio with `nimbus admin stats cache`. A hit ratio below 80% suggests increasing `cache.size_mb`.
3. Strong-consistency reads are slower than eventual reads by design.

## "ERR_TIMEOUT"

The request exceeded `request.timeout_ms` (2,000 ms by default). Common causes are compaction backlog, a slow disk, or network partitions between replicas.

## Node will not start

Check that the data directory is writable and that ports 7400, 7401 and 7480 are free. Startup logs are in `/var/log/nimbus/nimbus.log`.
