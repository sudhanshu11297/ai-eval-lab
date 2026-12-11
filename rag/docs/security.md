# Security

## Authentication

Production clusters require authentication. NimbusDB supports two methods:

1. **mTLS client certificates** (recommended).
2. **API tokens**, created with `nimbus auth token create --role <role>`. Tokens expire after 90 days by default.

## Authorization

Access is controlled with three built-in roles: `reader`, `writer` and `admin`. Custom roles are not supported in version 3.4.

## Encryption

- In transit: TLS 1.3 is required between nodes and between clients and nodes.
- At rest: AES-256-GCM encryption of segment files is available but disabled by default; enable it with `storage.encryption = true`.

## Audit logging

Audit logs record every admin API call and authentication failure. They are written to `/var/log/nimbus/audit.log`.
