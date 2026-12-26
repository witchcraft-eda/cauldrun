--------------------------- MODULE Sme2Governor ---------------------------
(*
 * Formal TLA+ specification of Cauldrun's `Sme2Governor` permit conservation,
 * TLS re-entrancy deadlock-freedom, interactive reservation enforcement, and
 * priority turnstile wakeup (`crates/cauldrun-scheduler/src/sme2.rs`).
 *)
EXTENDS Naturals, FiniteSets

CONSTANTS
    K,              \* Maximum concurrent SME2 streams (`K_sme2* >= 1`)
    InteractiveT,   \* Set of Interactive worker thread IDs
    BatchT,         \* Set of Batch worker thread IDs
    MaxDepth        \* Maximum nested TLS re-entrancy depth per thread

ASSUME K \in Nat \ {0}
ASSUME InteractiveT \cap BatchT = {}
ASSUME MaxDepth \in Nat \ {0}

Threads == InteractiveT \cup BatchT

Reserved(lease) ==
    IF lease /\ K >= 2 THEN
        LET r == K \div 3 IN
        IF r < 1 THEN 1 ELSE IF r >= K THEN K - 1 ELSE r
    ELSE 0

VARIABLES
    avail,          \* Currently unallocated SME2 permits in 0..K
    depth,          \* Per-thread TLS re-entrancy depth (depth[t] > 0 iff thread t holds 1 permit)
    waiting,        \* Set of threads parked in the priority turnstile waiting for a permit
    leaseActive     \* Whether HardwareArbiter currently holds an active InteractiveLease

vars == <<avail, depth, waiting, leaseActive>>

HeldCount == Cardinality({t \in Threads : depth[t] > 0})

TypeOK ==
    /\ avail \in 0..K
    /\ depth \in [Threads -> 0..MaxDepth]
    /\ waiting \subseteq Threads
    /\ leaseActive \in BOOLEAN
    /\ \A t \in waiting : depth[t] = 0

Init ==
    /\ avail = K
    /\ depth = [t \in Threads |-> 0]
    /\ waiting = {}
    /\ leaseActive = FALSE

\* Re-entrant acquire succeeds immediately with 0 extra permits (TLS depth increment).
AcquireReentrant(t) ==
    /\ t \in Threads
    /\ depth[t] > 0
    /\ depth[t] < MaxDepth
    /\ depth' = [depth EXCEPT ![t] = @ + 1]
    /\ UNCHANGED <<avail, waiting, leaseActive>>

\* Interactive thread acquires an available permit (may use reserved permits).
AcquireInteractive(t) ==
    /\ t \in InteractiveT
    /\ depth[t] = 0
    /\ avail > 0
    /\ avail' = avail - 1
    /\ depth' = [depth EXCEPT ![t] = 1]
    /\ waiting' = waiting \ {t}
    /\ UNCHANGED leaseActive

\* Batch thread acquires only when unreserved permits remain AND no Interactive thread waits.
AcquireBatch(t) ==
    /\ t \in BatchT
    /\ depth[t] = 0
    /\ (waiting \cap InteractiveT) = {}
    /\ avail > Reserved(leaseActive)
    /\ avail' = avail - 1
    /\ depth' = [depth EXCEPT ![t] = 1]
    /\ waiting' = waiting \ {t}
    /\ UNCHANGED leaseActive

\* Thread blocks in priority turnstile when unable to acquire immediately.
ParkWaiter(t) ==
    /\ t \in Threads
    /\ depth[t] = 0
    /\ t \notin waiting
    /\ IF t \in InteractiveT
       THEN avail = 0
       ELSE avail <= Reserved(leaseActive) \/ (waiting \cap InteractiveT) /= {}
    /\ waiting' = waiting \ {t}
    /\ UNCHANGED <<avail, depth, leaseActive>>

\* Release nested re-entrant guard (keeps permit until outermost guard drops).
ReleaseNested(t) ==
    /\ t \in Threads
    /\ depth[t] > 1
    /\ depth' = [depth EXCEPT ![t] = @ - 1]
    /\ UNCHANGED <<avail, waiting, leaseActive>>

\* Release outermost permit, returning 1 unit to `avail`.
ReleaseOutermost(t) ==
    /\ t \in Threads
    /\ depth[t] = 1
    /\ depth' = [depth EXCEPT ![t] = 0]
    /\ avail' = avail + 1
    /\ UNCHANGED <<waiting, leaseActive>>

\* HardwareArbiter pulses or releases/expires an InteractiveLease.
ToggleLease ==
    /\ leaseActive' = ~leaseActive
    /\ UNCHANGED <<avail, depth, waiting>>

Next ==
    \/ \E t \in Threads :
           AcquireReentrant(t)
        \/ ReleaseNested(t)
        \/ ReleaseOutermost(t)
        \/ ParkWaiter(t)
    \/ \E t \in InteractiveT : AcquireInteractive(t)
    \/ \E t \in BatchT : AcquireBatch(t)
    \/ ToggleLease

Spec ==
    /\ Init
    /\ [][Next]_vars
    /\ \A t \in Threads : WF_vars(ReleaseNested(t)) /\ WF_vars(ReleaseOutermost(t))
    /\ \A it \in InteractiveT : WF_vars(AcquireInteractive(it))

\* Safety Invariant 1: Exact permit conservation (`avail + HeldCount = K`).
PermitConservation ==
    avail + HeldCount = K

\* Safety Invariant 2: Active hardware SME2 streams never exceed K.
BoundedConcurrency ==
    HeldCount <= K

\* Safety Invariant 3: No deadlock — whenever a thread is parked, either a permit is
\* currently held (and will be released under fairness) or an interactive waiter can proceed.
NoDeadlock ==
    (waiting /= {}) =>
        (HeldCount > 0 \/ ((waiting \cap InteractiveT) /= {} /\ avail > 0) \/ (~leaseActive /\ avail > 0))

\* Temporal Liveness: Every parked Interactive thread eventually acquires a permit.
InteractiveStarvationFree ==
    \A t \in InteractiveT : (t \in waiting) ~> (depth[t] > 0)

=============================================================================
