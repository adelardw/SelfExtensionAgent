import Std

/- Pure decision boundary, conditional on the supplied evidence.
   The order also defines the interchange format for the executable table. -/
inductive Verdict where
  | blocked | provisional | accepted | reusable
  deriving DecidableEq, Repr

open Verdict

structure Evidence where
  finished : Bool
  fresh : Bool
  registered : Bool
  independent : Bool
  disputed : Bool
  strict : Bool
  learning : Bool
  recovered : Bool

def classify (e : Evidence) : Verdict :=
  if !e.finished || !e.fresh then blocked
  else if e.disputed || !e.registered || !e.independent then
    if e.strict then blocked else provisional
  else if e.learning && !e.recovered then reusable
  else accepted

def Supported (e : Evidence) : Prop :=
  e.finished ∧ e.fresh ∧ e.registered ∧ e.independent ∧ ¬ e.disputed

theorem reuse_iff (e : Evidence) :
    classify e = reusable ↔ Supported e ∧ e.learning ∧ ¬ e.recovered := by
  unfold classify Supported
  grind

theorem strict_iff (e : Evidence) (h : e.strict) :
    classify e ≠ blocked ↔ Supported e := by
  unfold classify Supported
  grind

theorem changed_revokes (e : Evidence) :
    classify {e with fresh := false} = blocked := by simp [classify]

theorem disputed_never_reusable (e : Evidence) :
    classify {e with disputed := true} ≠ reusable := by
  simp [reuse_iff, Supported]

-- Even perfect admission cannot infer untested values from a finite panel.
theorem finite_blind_spot (panel : List Nat) :
    ∃ f g : Nat → Nat, (∀ x ∈ panel, f x = g x) ∧ f ≠ g := by
  let k := panel.sum + 1
  have large : ∀ x ∈ panel, x < k := by
    unfold k
    induction panel with
    | nil => simp
    | cons a xs ih =>
      intro x hx
      simp only [List.sum_cons]
      rcases List.mem_cons.mp hx with rfl | h
      · omega
      · have := ih x h
        omega
  refine ⟨fun x => x, fun x => if x = k then x + 1 else x, ?_, ?_⟩
  · intro x hx
    simp [Nat.ne_of_lt (large x hx)]
  · intro he
    have := congrFun he k
    simp at this

def decode (n : Nat) : Evidence :=
  ⟨n.testBit 0, n.testBit 1, n.testBit 2, n.testBit 3,
   n.testBit 4, n.testBit 5, n.testBit 6, n.testBit 7⟩

def main : IO Unit := do
  for n in [:256] do
    IO.println (repr (classify (decode n)))

/- A run can contain arbitrarily many invalidations and retries.
   Only a new check on the current revision can restore a receipt. -/
namespace History

structure State where
  revision : Nat
  receipt : Option Nat

inductive Event where
  | edit | fail | passed (tested : Nat)

def step (s : State) : Event → State
  | .edit => ⟨s.revision + 1, none⟩
  | .fail => ⟨s.revision, none⟩
  | .passed tested =>
    if tested = s.revision then ⟨s.revision, some tested⟩ else ⟨s.revision, none⟩

def Sound (s : State) : Prop :=
  ∀ r, s.receipt = some r → s.revision = r

theorem step_sound (s : State) (e : Event) : Sound (step s e) := by
  cases e <;> simp [step, Sound] <;> split <;> simp_all

theorem history_sound (events : List Event) (s : State) (h : Sound s) :
    Sound (events.foldl step s) := by
  induction events generalizing s with
  | nil => exact h
  | cons e es ih => exact ih _ (step_sound s e)

theorem late_result (s : State) (r : Nat) (old : r ≤ s.revision) :
    (step (step s .edit) (.passed r)).receipt = none := by
  have h : r ≠ s.revision + 1 := by omega
  simp [step, h]

end History
