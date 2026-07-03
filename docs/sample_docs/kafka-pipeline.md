# Kafka Event Streaming

Kafka is a distributed event streaming platform built around a simple idea:
an append-only, partitioned log that producers write to and consumers read
from independently.

## Topics and Partitions

Data in Kafka is organized into topics, and each topic is split into one or
more partitions. A partition is an ordered, immutable sequence of records,
each identified by an offset that's unique within that partition. Splitting
a topic into partitions is what lets Kafka scale - different partitions can
live on different brokers, and different consumers can read different
partitions in parallel without coordinating with each other.

## Producers

Producers publish records to a topic and, unless a specific partition is
requested, Kafka assigns each record to a partition based on a hash of its
key, so records with the same key always land on the same partition and
stay in order relative to each other. Producers can also choose how many
replicas need to acknowledge a write before it's considered successful,
trading latency for durability.

## Consumers and Offsets

Consumers read records from a partition in order and track their position
using an offset - the index of the last record they've successfully
processed. Kafka doesn't remove records after they're read, unlike a
traditional message queue; instead, records stick around until a
retention policy deletes them, and offsets are what let a consumer resume
exactly where it left off after a restart, or let multiple independent
consumer groups read the same topic at their own pace.

## Replication

Each partition is replicated across multiple brokers for fault tolerance.
One replica is the leader and handles all reads and writes for that
partition; the others passively replicate from it. If the leader broker
goes down, one of the in-sync replicas is promoted to take over, which is
what lets a Kafka cluster keep serving a partition's traffic through a
broker failure without losing committed records.
