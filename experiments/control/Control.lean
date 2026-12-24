/- Small, executable specification. Hypotheses about the host remain explicit. -/
namespace Control

inductive Outcome where
  | unknown | stalled | regression | repeatEdit | progress
  deriving DecidableEq

def block (v : Outcome) : Bool :=
  match v with
  | .unknown | .progress => false
  | _ => true

theorem uncertain_does_not_block : block .unknown = false := rfl

def reprobe (used feasible : Bool) : Bool × Bool :=
  if used || !feasible then (used, false) else (true, true)

theorem no_second_probe (used feasible later : Bool)
    (fired : (reprobe used feasible).2 = true) :
    (reprobe (reprobe used feasible).1 later).2 = false := by
  cases used <;> cases feasible <;> cases later <;> simp_all [reprobe]

def survivor (observations : List (Option Bool)) : Bool :=
  observations.all Option.isSome && (observations.filter (· == some true)).length == 1

theorem complete_unique (xs : List (Option Bool)) (h : survivor xs = true) :
    none ∉ xs ∧ (xs.filter (· == some true)).length = 1 := by
  simp [survivor, List.all_eq_true] at h
  exact ⟨fun hn => by have ht := h.1 none hn; simp at ht, h.2⟩

def contribution (a b : Bool) : Nat := if b && !a then 1 else 0

theorem incremental_coverage (a b : Bool) :
    (a || b).toNat = a.toNat + contribution a b := by
  cases a <;> cases b <;> decide

theorem redundant_peer (a : Bool) : contribution a a = 0 := by
  cases a <;> decide

end Control
