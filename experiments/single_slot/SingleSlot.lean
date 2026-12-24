import Std

/- A fixed tape represents one coupling of all independent role outputs.
   The same deterministic fallback receives the entire bank only after every
   original failed. Costs are nonnegative and apply to generation alone. -/
namespace SingleSlot

variable {α : Type}

def first (pass : α → Bool) : List α → Option α
  | [] => none
  | x :: xs => if pass x then some x else first pass xs

def needed (pass : α → Bool) : List α → List α
  | [] => []
  | x :: xs => x :: (if pass x then [] else needed pass xs)

def choose (pass : α → Bool) (combine : List α → Option α) (xs : List α) :=
  match first pass xs with
  | some x => some x
  | none => combine xs

theorem same_first (pass : α → Bool) (xs : List α) :
    first pass (needed pass xs) = first pass xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => cases h : pass x <;> simp [first, needed, h, ih]

theorem full_on_failure (pass : α → Bool) (xs : List α)
    (miss : first pass xs = none) : needed pass xs = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases h : pass x with
    | true => simp [first, h] at miss
    | false =>
      simp [first, h] at miss
      simp [needed, h, ih miss]

theorem same_choice (pass : α → Bool) (combine : List α → Option α) (xs : List α) :
    choose pass combine (needed pass xs) = choose pass combine xs := by
  unfold choose
  rw [same_first]
  cases h : first pass xs with
  | none => rw [full_on_failure pass xs h]
  | some x => rfl

theorem prefix_tape (pass : α → Bool) (xs : List α) :
    ∃ rest, needed pass xs ++ rest = xs := by
  induction xs with
  | nil => exact ⟨[], rfl⟩
  | cons x xs ih =>
    cases h : pass x with
    | true => exact ⟨xs, by simp [needed, h]⟩
    | false =>
      obtain ⟨rest, eq⟩ := ih
      exact ⟨rest, by simp [needed, h, eq]⟩

theorem cost_bound (pass : α → Bool) (cost : α → Nat) (xs : List α) :
    ((needed pass xs).map cost).sum ≤ (xs.map cost).sum := by
  obtain ⟨rest, eq⟩ := prefix_tape pass xs
  have split := congrArg (fun ys => (ys.map cost).sum) eq
  simp only [List.map_append, List.sum_append] at split
  omega

#print axioms same_choice
#print axioms cost_bound
end SingleSlot
