# NimbusDB Overview

> NimbusDB is a FICTIONAL database invented for this lab. Because it does not exist, a model cannot answer questions about it from memory: every correct answer must come from these documents. That makes hallucinations easy to spot.

NimbusDB is a distributed key-value store designed for low-latency reads at the network edge. It was first released in version 1.0 in March 2022 and is currently at version 3.4.

## Core concepts

- **Keyspace**: a named collection of keys, similar to a table. Each cluster supports up to 4,096 keyspaces.
- **Shard**: a keyspace is split into shards. The default shard size limit is 512 MB; when a shard grows past the limit it splits automatically.
- **Node**: a single NimbusDB server process. A production cluster needs at least three nodes.
- **Coordinator**: the node that receives a client request and routes it to the shard owners.

## Consistency

NimbusDB offers two consistency levels per request: `eventual` (the default) and `strong`. Strong reads are served by the shard leader and add roughly one network round trip of latency.

## Storage engine

Data is stored in an LSM-tree engine called Driftwood. Writes go to an in-memory memtable of 64 MB and are flushed to immutable segment files on disk.
