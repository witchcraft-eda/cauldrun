------------------------- MODULE WorkStealingDeque -------------------------
(*
 * Formal TLA+ specification of Cauldrun's `JobSlot` packed-epoch lifecycle,
 * per-lane range splitting (`splitting` counter + `exhausted` fence), and
 * Dekker `driver_waiting` wakeup protocol (`crates/cauldrun-scheduler/src/scheduler/deque.rs`).
 *)
EXTENDS Naturals, FiniteSets

CONSTANTS
    Workers,        \* Finite set of worker IDs (e.g. {0, 1})
    NItems,         \* Number of items in one job (`0..NItems-1`)
    MaxEpoch        \* Bounded epoch count for finite TLC exploration

ASSUME NItems \in Nat \ {0}
ASSUME MaxEpoch \in Nat \ {0}

States == {"FREE", "RESERVED", "ACTIVE", "DRAINING"}

VARIABLES
    slotState,      \* Slot lifecycle state
    epoch,          \* Monotonic generation epoch (ABA protection)
    inFlight,       \* Set of worker IDs holding an active in_flight ref
    rangeCur,       \* Per-worker range start (`cur`)
    rangeEnd,       \* Per-worker range exclusive end (`end`)
    splitting,      \* Set of workers currently mid-split holding a stolen subrange
    stolenLo,       \* Stolen subrange start held by a splitting worker
    stolenHi,       \* Stolen subrange end held by a splitting worker
    executed,       \* Multiset count of executions per item `0..NItems-1`
    exhausted,      \* Slot `exhausted` flag
    driverWaiting,  \* Dekker `driver_waiting` flag
    driverNotified  \* Whether last exiting worker observed `driverWaiting` and woke driver

vars == <<slotState, epoch, inFlight, rangeCur, rangeEnd, splitting,
          stolenLo, stolenHi, executed, exhausted, driverWaiting, driverNotified>>

Items == 0..(NItems - 1)
AllRangesEmpty == \A w \in Workers : rangeCur[w] = rangeEnd[w]

TypeOK ==
    /\ slotState \in States
    /\ epoch \in 0..MaxEpoch
    /\ inFlight \subseteq Workers
    /\ rangeCur \in [Workers -> 0..NItems]
    /\ rangeEnd \in [Workers -> 0..NItems]
    /\ \A w \in Workers : rangeCur[w] <= rangeEnd[w]
    /\ splitting \subseteq inFlight
    /\ stolenLo \in [Workers -> 0..NItems]
    /\ stolenHi \in [Workers -> 0..NItems]
    /\ executed \in [Items -> 0..2]
    /\ exhausted \in BOOLEAN
    /\ driverWaiting \in BOOLEAN
    /\ driverNotified \in BOOLEAN

Init ==
    /\ slotState = "FREE"
    /\ epoch = 0
    /\ inFlight = {}
    /\ rangeCur = [w \in Workers |-> 0]
    /\ rangeEnd = [w \in Workers |-> 0]
    /\ splitting = {}
    /\ stolenLo = [w \in Workers |-> 0]
    /\ stolenHi = [w \in Workers |-> 0]
    /\ executed = [i \in Items |-> 0]
    /\ exhausted = FALSE
    /\ driverWaiting = FALSE
    /\ driverNotified = FALSE

\* Driver reserves a FREE slot, initializes lane 0 with `[0, NItems)`, increments epoch, and activates.
PublishJob ==
    /\ slotState = "FREE"
    /\ epoch < MaxEpoch
    /\ LET w0 == CHOOSE w \in Workers : TRUE IN
       /\ slotState' = "ACTIVE"
       /\ epoch' = epoch + 1
       /\ rangeCur' = [w \in Workers |-> 0]
       /\ rangeEnd' = [w \in Workers |-> IF w = w0 THEN NItems ELSE 0]
       /\ executed' = [i \in Items |-> 0]
       /\ exhausted' = FALSE
       /\ driverWaiting' = FALSE
       /\ driverNotified' = FALSE
       /\ UNCHANGED <<inFlight, splitting, stolenLo, stolenHi>>

\* Worker acquires an `in_flight` reference atomically only while `slotState = ACTIVE`.
EnterSlot(w) ==
    /\ w \in Workers
    /\ slotState = "ACTIVE"
    /\ w \notin inFlight
    /\ inFlight' = inFlight \cup {w}
    /\ UNCHANGED <<slotState, epoch, rangeCur, rangeEnd, splitting, stolenLo, stolenHi,
                   executed, exhausted, driverWaiting, driverNotified>>

\* Worker pops 1 item from its own range `[cur, end)`.
PopLocal(w) ==
    /\ w \in inFlight
    /\ w \notin splitting
    /\ rangeCur[w] < rangeEnd[w]
    /\ LET item == rangeCur[w] IN
       /\ rangeCur' = [rangeCur EXCEPT ![w] = @ + 1]
       /\ executed' = [executed EXCEPT ![item] = @ + 1]
       /\ UNCHANGED <<slotState, epoch, inFlight, rangeEnd, splitting, stolenLo, stolenHi,
                      exhausted, driverWaiting, driverNotified>>

\* Idle worker splits the upper half `[mid, end)` off victim `v` while incrementing `splitting`.
BeginHalfSteal(w, v) ==
    /\ w \in inFlight
    /\ v \in Workers
    /\ w /= v
    /\ w \notin splitting
    /\ rangeCur[w] = rangeEnd[w]
    /\ rangeEnd[v] - rangeCur[v] >= 2
    /\ LET mid == rangeCur[v] + ((rangeEnd[v] - rangeCur[v]) \div 2) IN
       /\ rangeEnd' = [rangeEnd EXCEPT ![v] = mid]
       /\ splitting' = splitting \cup {w}
       /\ stolenLo' = [stolenLo EXCEPT ![w] = mid]
       /\ stolenHi' = [stolenHi EXCEPT ![w] = rangeEnd[v]]
       /\ UNCHANGED <<slotState, epoch, inFlight, rangeCur, executed, exhausted,
                      driverWaiting, driverNotified>>

\* Splitting worker publishes its stolen subrange into its own lane range and clears `splitting`.
FinishHalfSteal(w) ==
    /\ w \in splitting
    /\ rangeCur' = [rangeCur EXCEPT ![w] = stolenLo[w]]
    /\ rangeEnd' = [rangeEnd EXCEPT ![w] = stolenHi[w]]
    /\ splitting' = splitting \ {w}
    /\ UNCHANGED <<slotState, epoch, inFlight, stolenLo, stolenHi, executed, exhausted,
                   driverWaiting, driverNotified>>

\* Idle worker steals 1 item directly from a victim with `>= 1` remaining item.
StealSingle(w, v) ==
    /\ w \in inFlight
    /\ v \in Workers
    /\ w /= v
    /\ w \notin splitting
    /\ rangeCur[w] = rangeEnd[w]
    /\ rangeCur[v] < rangeEnd[v]
    /\ LET item == rangeCur[v] IN
       /\ rangeCur' = [rangeCur EXCEPT ![v] = @ + 1]
       /\ executed' = [executed EXCEPT ![item] = @ + 1]
       /\ UNCHANGED <<slotState, epoch, inFlight, rangeEnd, splitting, stolenLo, stolenHi,
                      exhausted, driverWaiting, driverNotified>>

\* Worker confirms exhaustion only when `splitting = {}` AND all lane ranges are empty.
MarkExhausted(w) ==
    /\ w \in inFlight
    /\ ~exhausted
    /\ splitting = {}
    /\ AllRangesEmpty
    /\ exhausted' = TRUE
    /\ UNCHANGED <<slotState, epoch, inFlight, rangeCur, rangeEnd, splitting, stolenLo, stolenHi,
                   executed, driverWaiting, driverNotified>>

\* Worker drops `InFlight` guard; last exiting worker wakes parked driver via Dekker fence.
ExitSlot(w) ==
    /\ w \in inFlight
    /\ w \notin splitting
    /\ exhausted
    /\ inFlight' = inFlight \ {w}
    /\ driverNotified' = IF inFlight' = {} /\ driverWaiting THEN TRUE ELSE driverNotified
    /\ UNCHANGED <<slotState, epoch, rangeCur, rangeEnd, splitting, stolenLo, stolenHi,
                   executed, exhausted, driverWaiting>>

\* Driver transitions ACTIVE -> DRAINING once all ranges are exhausted.
BeginDrain ==
    /\ slotState = "ACTIVE"
    /\ exhausted
    /\ slotState' = "DRAINING"
    /\ UNCHANGED <<epoch, inFlight, rangeCur, rangeEnd, splitting, stolenLo, stolenHi,
                   executed, exhausted, driverWaiting, driverNotified>>

\* Driver sets `driverWaiting` before parking if `inFlight /= {}`.
DriverPark ==
    /\ slotState = "DRAINING"
    /\ ~driverWaiting
    /\ inFlight /= {}
    /\ driverWaiting' = TRUE
    /\ UNCHANGED <<slotState, epoch, inFlight, rangeCur, rangeEnd, splitting, stolenLo, stolenHi,
                   executed, exhausted, driverNotified>>

\* Driver completes drain once `inFlight = {}` and releases the slot to FREE.
FinishDrain ==
    /\ slotState = "DRAINING"
    /\ inFlight = {}
    /\ slotState' = "FREE"
    /\ driverWaiting' = FALSE
    /\ driverNotified' = FALSE
    /\ UNCHANGED <<epoch, inFlight, rangeCur, rangeEnd, splitting, stolenLo, stolenHi,
                   executed, exhausted>>

\* Bounded-horizon terminal stutter once all `MaxEpoch` epochs have drained cleanly.
Done ==
    /\ slotState = "FREE"
    /\ epoch = MaxEpoch
    /\ inFlight = {}
    /\ UNCHANGED vars

Next ==
    \/ PublishJob
    \/ BeginDrain
    \/ DriverPark
    \/ FinishDrain
    \/ Done
    \/ \E w \in Workers :
           EnterSlot(w)
        \/ PopLocal(w)
        \/ FinishHalfSteal(w)
        \/ MarkExhausted(w)
        \/ ExitSlot(w)
    \/ \E w \in Workers, v \in Workers :
           BeginHalfSteal(w, v)
        \/ StealSingle(w, v)

Spec == Init /\ [][Next]_vars

\* Safety Invariant 1: No item is EVER executed twice.
AtMostOnceExecution ==
    \A i \in Items : executed[i] <= 1

\* Safety Invariant 2: Exhaustion implies EVERY item `0..NItems-1` executed EXACTLY once.
ExhaustionImpliesExactCompletion ==
    exhausted => (\A i \in Items : executed[i] = 1) /\ AllRangesEmpty /\ splitting = {}

\* Safety Invariant 3: No lost driver wakeup — if driver parked and `inFlight = {}`, driver was notified.
NoLostDriverWakeup ==
    (slotState = "DRAINING" /\ driverWaiting /\ inFlight = {}) => driverNotified

\* Safety Invariant 4: Slot cannot return to FREE while any worker holds an `in_flight` reference.
NoUseAfterFree ==
    (slotState = "FREE") => (inFlight = {})

=============================================================================
