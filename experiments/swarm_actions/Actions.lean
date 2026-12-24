import Std
namespace SwarmActions

inductive State | absent | ready | retired deriving DecidableEq
inductive Event | admit | revoke | unknown

def step : State → Event → State
  | .absent, .admit => .ready
  | .ready, .revoke => .retired
  | s, _ => s

theorem terminal (events : List Event) :
    events.foldl step .retired = .retired := by
  induction events with
  | nil => rfl
  | cons e es ih => cases e <;> exact ih

theorem no_resurrection (events : List Event) :
    (Event.revoke :: events).foldl step .ready ≠ .ready := by
  change events.foldl step .retired ≠ .ready
  rw [terminal]
  decide

theorem unknown_preserves (s : State) : step s .unknown = s := by cases s <;> rfl

def useTool (s : State) (permission matchCount localFault : Nat) :=
  s = .ready ∧ permission = 1 ∧ matchCount = 1 ∧ localFault = 1

theorem conflict_abstains (s : State) (p k f : Nat) (many : k ≥ 2) :
    ¬ useTool s p k f := by
  unfold useTool
  omega

/- Finite set of pending independent tasks, one visit per action.
   After selecting a minimum, the number of unvisited tasks strictly
   decreases if any remain. Does not imply repair succeeds. -/
def untouched (visits : List Nat) := (visits.filter (· == 0)).length

theorem progress (left right : List Nat) (n : Nat)
    (minimal : ∀ v ∈ left ++ n :: right, n ≤ v)
    (pending : 0 ∈ left ++ n :: right) :
    untouched (left ++ (n+1) :: right) + 1 = untouched (left ++ n :: right) := by
  have h := minimal 0 pending
  have e : n = 0 := by omega
  subst n
  simp [untouched, List.filter_append]
  omega

theorem payback (setup hits modelCost localCost : Nat) :
    setup + hits * localCost < hits * modelCost ↔
      setup < hits * (modelCost - localCost) := by
  rw [Nat.mul_sub]
  omega

#print axioms terminal
#print axioms no_resurrection
#print axioms unknown_preserves
#print axioms conflict_abstains
#print axioms progress
#print axioms payback
end SwarmActions
