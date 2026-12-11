# Installing NimbusDB

## Requirements

- Linux kernel 5.10 or newer, or macOS 13 or newer (development only; macOS is not supported in production).
- At least 4 GB of RAM per node; 16 GB is recommended for production.
- A filesystem that supports `fallocate`, such as ext4 or XFS.

## Install with the package manager

```
curl -fsSL https://get.nimbusdb.example/install.sh | sh
nimbus version
```

## Run a single development node

```
nimbus server --dev --data-dir ./nimbus-data
```

The `--dev` flag disables authentication and replication and must never be used in production.

## Default ports

| Port | Purpose |
|------|---------|
| 7400 | Client API (gRPC) |
| 7401 | Inter-node gossip |
| 7480 | HTTP admin API and Prometheus metrics at /metrics |
