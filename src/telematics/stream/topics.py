"""Create the Redpanda topics if they don't exist yet."""

from __future__ import annotations

from confluent_kafka.admin import AdminClient, NewTopic


def ensure_topics(bootstrap: str, names: list[str], partitions: int = 3) -> None:
    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=10).topics)
    new = [NewTopic(n, num_partitions=partitions, replication_factor=1)
           for n in names if n not in existing]
    if not new:
        return
    for name, future in admin.create_topics(new).items():
        try:
            future.result()
        except Exception as exc:  # another process may have created it at the same moment
            if "TOPIC_ALREADY_EXISTS" not in str(exc):
                raise RuntimeError(f"could not create topic {name}: {exc}") from exc
