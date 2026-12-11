# Replication and High Availability

Each shard is replicated to three nodes by default (`replication.factor = 3`). One replica is elected leader using the Raft consensus protocol; the others are followers.

- Writes are acknowledged after a majority of replicas (2 of 3) have persisted them.
- If the leader fails, followers elect a new leader within an election timeout of 1,500 milliseconds by default.
- A cluster with replication factor 3 tolerates the loss of one node per shard without losing availability.

## Cross-region replication

Cross-region replication is asynchronous and is configured per keyspace with `nimbus keyspace set-region-replica <keyspace> <region>`. Typical replication lag between regions is under 500 milliseconds but is not guaranteed.

## Rebalancing

When a node is added, shards are rebalanced automatically. Rebalancing is throttled to 50 MB/s per node by default to protect foreground traffic.
