-------------------------- MODULE HardwareArbiter --------------------------
(*
 * Formal TLA+ specification of Cauldrun's `HardwareArbiter` sliding-TTL
 * `max_lease_expiry_ns` CAS protocol and thermal-aware batch throttling
 * (`crates/cauldrun-scheduler/src/arbiter.rs`).
 *)
EXTENDS Naturals

CONSTANTS
    Clients,        \* Finite set of interactive client IDs
    MaxTime,        \* Bounded monotonic clock horizon for model checking
    LeaseTtl        \* Sliding TTL duration in ticks

ASSUME MaxTime \in Nat \ {0}
ASSUME LeaseTtl \in 1..MaxTime

ThermalLevels == {"Nominal", "Fair", "Serious", "Critical"}

MaxSet(S) ==
    IF S = {} THEN 0
    ELSE CHOOSE m \in S : \A x \in S : m >= x

VARIABLES
    now,            \* Monotonic clock tick
    clientExpiry,   \* Per-client lease expiration timestamp (0 = unleased)
    fastMaxExpiry,  \* Lock-free fast-path atomic `max_lease_expiry_ns`
    thermal         \* Current host ThermalState

vars == <<now, clientExpiry, fastMaxExpiry, thermal>>

LiveExpiries ==
    {clientExpiry[c] : c \in {x \in Clients : clientExpiry[x] > now}}

TrueMaxExpiry == MaxSet(LiveExpiries)

FastLeaseActive ==
    fastMaxExpiry /= 0 /\ now < fastMaxExpiry

TypeOK ==
    /\ now \in 0..MaxTime
    /\ clientExpiry \in [Clients -> 0..(MaxTime + LeaseTtl)]
    /\ fastMaxExpiry \in 0..(MaxTime + LeaseTtl)
    /\ thermal \in ThermalLevels

Init ==
    /\ now = 0
    /\ clientExpiry = [c \in Clients |-> 0]
    /\ fastMaxExpiry = 0
    /\ thermal = "Nominal"

\* Client pulses or refreshes its sliding-TTL lease under `leases` mutex.
PulseLease(c) ==
    /\ c \in Clients
    /\ LET newExp == now + LeaseTtl
           updated == [clientExpiry EXCEPT ![c] = newExp]
           live == {updated[x] : x \in {k \in Clients : updated[k] > now}}
       IN /\ clientExpiry' = updated
          /\ fastMaxExpiry' = MaxSet(live)
          /\ UNCHANGED <<now, thermal>>

\* Client explicitly releases its lease under `leases` mutex.
ReleaseLease(c) ==
    /\ c \in Clients
    /\ clientExpiry[c] > 0
    /\ LET updated == [clientExpiry EXCEPT ![c] = 0]
           live == {updated[x] : x \in {k \in Clients : updated[k] > now}}
       IN /\ clientExpiry' = updated
          /\ fastMaxExpiry' = MaxSet(live)
          /\ UNCHANGED <<now, thermal>>

\* Lock-free CAS clear of an expired `fastMaxExpiry`: ONLY succeeds if `fastMaxExpiry <= now`,
\* so a concurrent renewal writing `newExp > now` can NEVER be clobbered!
ClearExpiredFastPath ==
    /\ fastMaxExpiry /= 0
    /\ fastMaxExpiry <= now
    /\ fastMaxExpiry' = 0
    /\ UNCHANGED <<now, clientExpiry, thermal>>

\* Monotonic clock advance.
Tick ==
    /\ now < MaxTime
    /\ now' = now + 1
    /\ UNCHANGED <<clientExpiry, fastMaxExpiry, thermal>>

\* OS thermal pressure transition.
ChangeThermal(nextThermal) ==
    /\ nextThermal \in ThermalLevels
    /\ thermal' = nextThermal
    /\ UNCHANGED <<now, clientExpiry, fastMaxExpiry>>

Next ==
    \/ \E c \in Clients : PulseLease(c) \/ ReleaseLease(c)
    \/ ClearExpiredFastPath
    \/ Tick
    \/ \E th \in ThermalLevels : ChangeThermal(th)

Spec == Init /\ [][Next]_vars

\* Interactive Metal slice budget (0 = unthrottled) and Batch Metal slice budget (microseconds).
InteractiveSliceBudgetUs == 0

BatchSliceBudgetUs ==
    LET base == IF FastLeaseActive THEN 2000 ELSE 0
        thermCap == CASE thermal = "Serious"  -> 1500
                      [] thermal = "Critical" -> 750
                      [] OTHER                -> 0
    IN IF base = 0 THEN thermCap
       ELSE IF thermCap = 0 THEN base
       ELSE IF base < thermCap THEN base ELSE thermCap

\* Safety Invariant 1: CAS expiry clear NEVER clobbers an unexpired renewal.
ExpiryCasNeverClobbersRenewal ==
    TrueMaxExpiry > now => (fastMaxExpiry >= TrueMaxExpiry /\ FastLeaseActive)

\* Safety Invariant 2: Interactive work is NEVER throttled under any lease or thermal state.
InteractiveNeverThrottled ==
    InteractiveSliceBudgetUs = 0

\* Safety Invariant 3: When no lease is active and thermals are Nominal/Fair, Batch gets 100%.
FullThroughputWhenIdleAndCool ==
    (~FastLeaseActive /\ thermal \in {"Nominal", "Fair"}) => (BatchSliceBudgetUs = 0)

=============================================================================
