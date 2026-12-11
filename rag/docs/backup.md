# Backup and Restore

NimbusDB supports online snapshots that do not block writes.

```
nimbus backup create --keyspace orders --dest s3://my-bucket/nimbus/
```

- Snapshots are incremental: only segment files created since the previous snapshot are uploaded.
- Supported destinations are Amazon S3, Google Cloud Storage and local filesystem paths.
- Snapshots are retained for 14 days by default; change this with `backup.retention_days`.

## Restore

```
nimbus backup restore --snapshot <snapshot-id> --keyspace orders
```

A restore replaces the keyspace's current data. The keyspace is read-only while the restore is running.

## Point-in-time recovery

Point-in-time recovery (PITR) is available only in the Enterprise edition and allows restoring to any second within the retention window.
