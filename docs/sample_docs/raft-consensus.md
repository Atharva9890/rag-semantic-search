# Raft Consensus

Raft is a consensus algorithm for managing a replicated log across a
cluster of machines. It was designed as an easier-to-understand alternative
to Paxos, splitting the problem into three mostly-independent subproblems:
leader election, log replication, and safety.

## Leader Election

Every node starts as a follower. If a follower doesn't hear from a leader
within a randomized election timeout, it becomes a candidate, increments
its term number, and requests votes from the rest of the cluster. A
candidate that receives votes from a majority becomes the leader for that
term. The randomization on the timeout matters a lot in practice - if every
node used the same timeout, they'd all become candidates simultaneously and
split the vote every single time, and the cluster could go a long while
without electing anyone.

## Log Replication

Once elected, the leader accepts writes from clients and appends them to
its own log as new entries. It then replicates those entries to followers
via AppendEntries RPCs. An entry is considered committed once it's been
replicated to a majority of the cluster, at which point the leader applies
it to its state machine and responds to the client. Followers apply
committed entries to their own state machines in the same order, which is
what actually gives every node in the cluster the same view of the data.

## Safety

Raft guarantees that if two logs contain an entry with the same index and
term, they're identical up to that point, and that once an entry is
committed it's present in the logs of all future leaders. This is enforced
through the election restriction: a candidate can only win an election if
its log is at least as up to date as a majority of the cluster's logs,
which prevents a node with a stale log from ever becoming leader and
overwriting already-committed entries.

## Snapshots

Raft's log grows without bound as long as the cluster is running, so real
implementations periodically snapshot the state machine and discard log
entries older than the snapshot. A follower that's fallen too far behind to
catch up via normal log replication gets sent the leader's snapshot
directly instead, rather than replaying its entire history of writes one
entry at a time.
