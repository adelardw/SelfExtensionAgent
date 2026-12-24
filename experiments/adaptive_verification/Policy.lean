import Std

/- Abstract controller for one decision. Resource predictions are nonnegative.
   Scores are already rounded and include opportunity cost. -/
namespace SwarmPolicy

structure Room where
  tokens : Nat
  workers : Nat
  seconds : Nat

structure Action where
  id : Nat
  cost : Room
  score : Int

def Fits (a : Action) (b : Room) : Prop :=
  a.cost.tokens ≤ b.tokens ∧ a.cost.workers ≤ b.workers ∧ a.cost.seconds ≤ b.seconds

instance (a : Action) (b : Room) : Decidable (Fits a b) := by
  unfold Fits
  infer_instance

def pick (room : Room) (fallback : Action) : List Action → Action
  | [] => fallback
  | x :: xs =>
    let tail := pick room fallback xs
    if Fits x room ∧ tail.score ≤ x.score then x else tail

theorem admissible (b : Room) (z : Action) (hz : Fits z b) (xs : List Action) :
    Fits (pick b z xs) b ∧ pick b z xs ∈ z :: xs := by
  induction xs with
  | nil => simp [pick, hz]
  | cons x xs ih =>
    simp only [pick]
    split
    · rename_i h
      exact ⟨h.1, by simp⟩
    · exact ⟨ih.1, by simp only [List.mem_cons] at *; grind⟩

theorem maximizes (b : Room) (z : Action) (xs : List Action) (y : Action)
    (hy : y ∈ z :: xs) (hf : Fits y b) :
    y.score ≤ (pick b z xs).score := by
  induction xs with
  | nil =>
    simp at hy
    simp [pick, hy]
  | cons x xs ih =>
    simp only [List.mem_cons] at hy
    have h : y = x ∨ y ∈ z :: xs := by simp only [List.mem_cons]; grind
    simp only [pick]
    split
    · rename_i win
      rcases h with rfl | m
      · exact Int.le_refl _
      · exact Int.le_trans (ih m) win.2
    · rename_i lose
      rcases h with rfl | m
      · have hlt : ¬ (pick b z xs).score ≤ y.score := fun ge => lose ⟨hf, ge⟩
        omega
      · exact ih m

theorem preserves_reserve (b : Room) (z : Action) (hz : Fits z b)
    (xs : List Action) (total reserved : Nat) (budget : b.tokens + reserved ≤ total) :
    (pick b z xs).cost.tokens + reserved ≤ total :=
  Nat.le_trans (Nat.add_le_add_right (admissible b z hz xs).1.1 reserved) budget

#print axioms admissible
#print axioms maximizes
#print axioms preserves_reserve
end SwarmPolicy

namespace SwarmPolicy

/- An executed trace can be a linearization of concurrent reservations. Reserve
   at admission, never reuse the same pre-admission balance for two workers. -/
def consumes (b : Room) (a : Action) : Room :=
  ⟨b.tokens - a.cost.tokens, b.workers - a.cost.workers, b.seconds - a.cost.seconds⟩

def Admitted : Room → List Action → Prop
  | _, [] => True
  | b, a :: tail => Fits a b ∧ Admitted (consumes b a) tail

theorem cumulative_reserve (xs : List Action) (b : Room) (r total : Nat)
    (bound : b.tokens + r ≤ total) (history : Admitted b xs) :
    (xs.map (fun x => x.cost.tokens)).sum + r ≤ total := by
  induction xs generalizing b total with
  | nil => simp; omega
  | cons a xs ih =>
    simp only [Admitted] at history
    have hc := history.1.1
    have hb : (consumes b a).tokens + r ≤ total - a.cost.tokens := by
      simp only [consumes]
      omega
    have ht := ih (consumes b a) (total - a.cost.tokens) hb history.2
    simp only [List.map_cons, List.sum_cons]
    omega

#print axioms cumulative_reserve
end SwarmPolicy
