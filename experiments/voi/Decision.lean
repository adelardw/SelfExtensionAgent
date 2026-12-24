/-
Finite scheduled offers after all access and budget gates. Values are scaled
integers in common units. The error radius is a premise, never inferred from
agreement or from successful syntax. No claim that Python scores are calibrated.
-/
namespace DirectedOffers

structure Offer where
  credit : Int
  cost : Nat
  radius : Nat

def lower (a : Offer) : Int := a.credit - a.cost - a.radius
def choose (a b : Offer) : Offer := if lower a ≥ lower b then a else b

def best (stop : Offer) : List Offer → Offer
  | [] => stop
  | x :: xs => choose (best stop xs) x

theorem feasible (s : Offer) (xs : List Offer) :
    best s xs = s ∨ best s xs ∈ xs := by
  induction xs with
  | nil => exact Or.inl rfl
  | cons x xs ih =>
    simp only [best, choose, List.mem_cons]
    split
    · exact ih.imp_right Or.inr
    · exact Or.inr (Or.inl rfl)

theorem maximal (s a : Offer) (xs : List Offer) (h : a = s ∨ a ∈ xs) :
    lower a ≤ lower (best s xs) := by
  induction xs with
  | nil => simp at h; simp [h, best]
  | cons x xs ih =>
    simp only [List.mem_cons] at h
    have le : lower a ≤ lower (best s xs) ∨ a = x := by
      rcases h with ha | ha | ha
      · exact Or.inl (ih (Or.inl ha))
      · exact Or.inr ha
      · exact Or.inl (ih (Or.inr ha))
    simp only [best, choose]
    split <;> rcases le with hl | rfl <;> omega

def calibrated (v : Offer → Int) (a : Offer) : Prop :=
  lower a ≤ v a ∧ v a ≤ lower a + 2 * a.radius

theorem safe_and_bounded (s : Offer) (xs : List Offer) (v : Offer → Int)
    (zero : lower s = 0)
    (bounds : ∀ a, a = s ∨ a ∈ xs → calibrated v a) :
    0 ≤ v (best s xs) ∧
    ∀ a, a = s ∨ a ∈ xs → v a - v (best s xs) ≤ 2 * a.radius := by
  have hw := (bounds _ (feasible s xs)).1
  constructor
  · have := maximal s s xs (Or.inl rfl)
    omega
  · intro a ha
    have := maximal s a xs ha
    have := (bounds a ha).2
    omega
end DirectedOffers
