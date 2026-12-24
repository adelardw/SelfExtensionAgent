import Std
namespace Robust
-- Each action may be an entire assignment, message exchange or tool change.
-- State carries all observations, remaining resources and the incumbent.
-- A fallback successor makes the set of possible outcomes nonempty.
structure Game (S A : Type) where
  stop : S → Int
  allowed : S → List A
  next : S → A → S × List S

variable {S A : Type}
def worst (v : S → Int) (s : S) : List S → Int
  | [] => v s
  | t::ts => min (v t) (worst v s ts)

theorem mono (v w : S → Int) (h : ∀ s, v s ≤ w s) (s : S) (ts : List S) :
    worst v s ts ≤ worst w s ts := by
  induction ts with
  | nil => exact h s
  | cons t ts ih =>
    simp only [worst]
    have := h t
    omega

-- Ties favor the incumbent, including stopping.
def best (f : Option A → Int) : List A → Option A
  | [] => none
  | a::xs =>
    let b := best f xs
    if f b < f (some a) then some a else b

theorem maximal (f : Option A → Int) (xs : List A) :
    (best f xs = none ∨ ∃ a ∈ xs, best f xs = some a) ∧
    f none ≤ f (best f xs) ∧ ∀ a ∈ xs, f (some a) ≤ f (best f xs) := by
  induction xs with
  | nil => simp [best]
  | cons a xs ih =>
    simp only [best]
    split
    · exact ⟨Or.inr ⟨a, by simp, rfl⟩, by have := ih.2.1; omega, by
        intro b hb
        rcases List.mem_cons.mp hb with rfl | h
        · exact Int.le_refl _
        · have := ih.2.2 b h
          omega⟩
    · refine ⟨?_, ih.2.1, ?_⟩
      · rcases ih.1 with h | ⟨b,hb,h⟩
        · exact Or.inl h
        · exact Or.inr ⟨b,by simp [hb],h⟩
      · intro b hb
        rcases List.mem_cons.mp hb with rfl | h
        · omega
        · exact ih.2.2 b h

variable (g : Game S A)
def value (v : S → Int) (s : S) : Option A → Int
  | none => g.stop s
  | some a => worst v (g.next s a).1 (g.next s a).2

abbrev Policy (S A : Type) := Nat → S → Option A
def legal (p : Policy S A) : Prop :=
  ∀ n s a, p n s = some a → a ∈ g.allowed s

def run (p : Policy S A) : Nat → S → Int
  | 0, s => g.stop s
  | n+1, s => value g (run p n) s (p n s)

-- Index n is remaining rounds AFTER this action.
def solve : Nat → S → Int
  | 0, s => g.stop s
  | n+1, s =>
    let f := value g (solve n) s
    f (best f (g.allowed s))

def strategy : Policy S A :=
  fun n s => best (value g (solve g n) s) (g.allowed s)

theorem admissible : legal g (strategy g) := by
  intro n s a h
  unfold strategy at h
  rcases (maximal (value g (solve g n) s) (g.allowed s)).1 with hh | ⟨b,hb,hh⟩
  · rw [hh] at h
    contradiction
  · rw [hh] at h
    cases h
    exact hb

theorem attained (n : Nat) : run g (strategy g) n = solve g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    funext s
    rw [run, ih, solve]
    rfl

theorem robust_optimal (p : Policy S A) (hp : legal g p) (n : Nat) (s : S) :
    run g p n s ≤ run g (strategy g) n s := by
  rw [attained]
  induction n generalizing s with
  | zero => exact Int.le_refl _
  | succ n ih =>
    rw [run, solve]
    have m := maximal (value g (solve g n) s) (g.allowed s)
    cases e : p n s with
    | none => exact m.2.1
    | some a =>
      exact Int.le_trans (mono _ _ ih (g.next s a).1 (g.next s a).2)
        (m.2.2 a (hp n s a e))

#print axioms admissible
#print axioms attained
#print axioms robust_optimal
end Robust
