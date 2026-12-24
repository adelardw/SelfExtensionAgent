import Std

/- The original inherited similarity is an average of (3 - d) truncated
   at zero. Work in natural numbers, multiplying by the sample count. -/
namespace Inheritance

variable {α : Type} (d : α → α → Nat)

def bonus (x : α) : List α → Nat
  | [] => 0
  | p :: ps => (3 - d x p) + bonus x ps

theorem bounded (tri : ∀ x y p, d x p ≤ d x y + d y p)
    (s x : α) (ps : List α) :
    bonus d x ps ≤ bonus d s ps + ps.length * d s x := by
  induction ps with
  | nil => simp [bonus]
  | cons p ps ih =>
    simp only [bonus, List.length_cons, Nat.succ_mul]
    have := tri s x p
    omega

/-- With no other evidence, the initial plan wins every comparison.
    The secondary key is the smaller distance from the initial plan. -/
theorem seedWins (tri : ∀ x y p, d x p ≤ d x y + d y p)
    (sep : ∀ s x, s ≠ x → 0 < d s x)
    (s x : α) (ps : List α) (hx : s ≠ x) :
    bonus d x ps < bonus d s ps + ps.length * d s x ∨
    (bonus d x ps = bonus d s ps + ps.length * d s x ∧ 0 < d s x) := by
  have := bounded d tri s x ps
  have := sep s x hx
  omega

def hamming : List Bool → List Bool → Nat
  | [], ys => ys.length
  | xs, [] => xs.length
  | x :: xs, y :: ys => (if x = y then 0 else 1) + hamming xs ys

@[simp] theorem right_nil (x : List Bool) : hamming x [] = x.length := by
  cases x <;> simp [hamming]

theorem triangle (x y z : List Bool) :
    hamming x z ≤ hamming x y + hamming y z := by
  induction x generalizing y z with
  | nil =>
    induction y generalizing z with
    | nil => simp [hamming]
    | cons a t ih =>
      cases z with
      | nil => simp [hamming]
      | cons b u =>
        specialize ih u
        simp only [hamming, List.length_cons] at *
        omega
  | cons a t ih =>
    cases y <;> cases z <;> simp only [hamming, List.length_cons]
    · omega
    · rename_i b u
      specialize ih [] u
      simp only [hamming, right_nil] at ih
      split <;> omega
    · rename_i b u
      specialize ih u []
      simp only [right_nil] at ih
      omega
    · rename_i b u c v
      specialize ih u v
      split <;> split <;> split <;> first | omega | grind

theorem separates (s x : List Bool) : s ≠ x → 0 < hamming s x := by
  induction s generalizing x with
  | nil => cases x <;> simp [hamming]
  | cons a t ih =>
    cases x with
    | nil => simp [hamming]
    | cons b u =>
      simp only [hamming]
      split
      · intro h
        rw [Nat.zero_add]
        apply ih
        grind
      · omega

example (s x : List Bool) (ps : List (List Bool)) (hx : s ≠ x) :
    bonus hamming x ps ≤ bonus hamming s ps + ps.length * hamming s x :=
  (seedWins hamming triangle separates s x ps hx).elim Nat.le_of_lt (fun h => Nat.le_of_eq h.1)

end Inheritance
