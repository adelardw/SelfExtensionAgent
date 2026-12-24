import Std
namespace Recovery

/-- Abstract state of the append-only receipt log. An interrupted attempt
    consumes a slot without growing the committed prefix. -/
structure State where
  used : Nat
  receipts : List Nat
  closed : Bool
  updates : Nat

def Valid (b : Nat) (s : State) :=
  s.receipts.length ≤ s.used ∧ s.used ≤ b ∧
  s.updates = (if s.closed then 1 else 0)

inductive Step (b : Nat) : State → State → Prop
  | reserve (s) (openRun : s.closed = false) (room : s.used < b) :
      Step b s {s with used := s.used+1}
  | commit (s r) (openRun : s.closed = false) (paid : s.receipts.length < s.used) :
      Step b s {s with receipts := s.receipts ++ [r]}
  | accept (s r) (openRun : s.closed = false) (paid : s.receipts.length < s.used) :
      Step b s {s with receipts := s.receipts ++ [r], closed := true, updates := s.updates+1}
  | resume (s) : Step b s s

theorem preserves {b s u} (step : Step b s u) (ok : Valid b s) : Valid b u := by
  rcases ok with ⟨hl, hb, hu⟩
  cases step with
  | reserve h room => simp [Valid,h] at *; omega
  | commit r h paid => simp [Valid,h] at *; omega
  | accept r h paid => simp [Valid,h] at *; omega
  | resume => exact ⟨hl,hb,hu⟩

inductive Trace (b : Nat) : State → State → Prop
  | refl (s) : Trace b s s
  | next {s u v} : Trace b s u → Step b u v → Trace b s v

theorem trace_safe {b s t} (run : Trace b s t) (ok : Valid b s) :
    Valid b t ∧ s.used ≤ t.used ∧ ∃ more, t.receipts = s.receipts ++ more := by
  induction run with
  | refl => exact ⟨ok, Nat.le_refl _, [], by simp⟩
  | next _ step ih =>
    obtain ⟨safe,mono,more,h⟩ := ih
    refine ⟨preserves step safe, ?_, ?_⟩
    · cases step <;> first | exact mono | exact Nat.le.step mono
    · cases step with
      | reserve | resume => exact ⟨more,h⟩
      | commit r | accept r => exact ⟨more ++ [r], by simp [h]⟩

theorem once {b s t} (run : Trace b s t) (closed : s.closed = true) : t = s := by
  induction run with
  | refl => rfl
  | next _ action eq =>
    subst_vars
    cases action <;> simp_all

/-- Recovering compressed state by a deterministic fold preserves the prefix. -/
theorem replay {S : Type} (step : S → Nat → S) (initial : S) (tape extra : List Nat) :
    (tape ++ extra).foldl step initial =
    extra.foldl step (tape.foldl step initial) := List.foldl_append

/-- Lessons are applied only for the matching namespace, with strict positive margin. -/
def recall (wins losses : Nat) (same room : Bool) : Bool :=
  same && room && decide (wins > losses)

theorem forget (w l n : Nat) (enough : w ≤ l+n) (same room : Bool) :
    recall w (l+n) same room = false := by
  have h : ¬ (w > l+n) := by omega
  simp [recall,h]

theorem isolate (w l : Nat) (room : Bool) : recall w l false room = false := by
  simp [recall]

/-- Under a stable strategy, one agent or a group of n members. First
    repair needs n calls and one check. Revision needs 2n calls and one check.
    Transfer helps precisely when it avoids enough failed repair attempts. -/
def cold (n : Nat) (bad : Bool) := n+1 + (if bad then 2*n+1 else 0)
def warm (n : Nat) (bad : Bool) := 2*n+1 + (if bad then 0 else n+1)

theorem favorable (n : Nat) :
    cold n true = warm n true + (n+1) := by simp [cold,warm]; omega

theorem unfavorable (n : Nat) :
    warm n false = cold n false + (2*n+1) := by simp [cold,warm]; omega

theorem break_even (n useful harmful : Nat) :
    useful * warm n true + harmful * warm n false <
      useful * cold n true + harmful * cold n false ↔
    harmful * (2*n+1) < useful * (n+1) := by
  rw [favorable, unfavorable, Nat.mul_add harmful, Nat.mul_add useful]
  omega

#print axioms trace_safe
#print axioms once
#print axioms replay
#print axioms forget
#print axioms isolate
#print axioms favorable
#print axioms unfavorable
#print axioms break_even
end Recovery

namespace Recovery
/-- A recalled component is advisory. Admission can only be justified by
    the current local test, and publication still requires a full check. -/
def reuse {A : Type} (check : A → Bool) (old : Option A) : Option A :=
  old.filter check

theorem reject_stale {A : Type} (check : A → Bool) (a : A) (bad : check a = false) :
    reuse check (some a) = none := by simp [reuse, bad]

theorem verified {A : Type} (check : A → Bool) (a : A) (old : Option A)
    (accepted : reuse check old = some a) : check a = true := by
  cases old with
  | none => simp [reuse] at accepted
  | some x =>
    simp [reuse] at accepted
    exact accepted.2

/-- Per-arm operating savings must also cover construction of memory. -/
theorem amortize (coldTokens reusedTokens saving preparation deployments : Nat)
    (perRun : coldTokens = reusedTokens + saving) :
    preparation + deployments * reusedTokens < deployments * coldTokens ↔
      preparation < deployments * saving := by
  rw [perRun, Nat.mul_add]
  omega

#print axioms reject_stale
#print axioms verified
#print axioms amortize
end Recovery
