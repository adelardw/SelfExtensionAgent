import Std
namespace Collective

structure Bid where
  cost : Nat
  gain : Int

-- One group per target. Each bid can encode any allowed role, effort and route.
inductive Feasible : List (List Bid) → Nat → Nat → Int → Prop where
  | empty (n c) : Feasible [] n c 0
  | skip {gs n c v} (g : List Bid) : Feasible gs n c v → Feasible (g::gs) n c v
  | use {g gs n c v} {b : Bid} : b ∈ g → b.cost ≤ c →
      Feasible gs n (c - b.cost) v → Feasible (g::gs) (n+1) c (v+b.gain)

def pick (f : Bid → Int) (base : Int) : List Bid → Int
  | [] => base
  | b::tail => max (f b) (pick f base tail)

theorem pick_spec (f : Bid → Int) (base : Int) (g : List Bid) :
    (pick f base g = base ∨ ∃ b ∈ g, pick f base g = f b) ∧
    base ≤ pick f base g ∧ ∀ b ∈ g, f b ≤ pick f base g := by
  induction g with
  | nil => simp [pick]
  | cons a g ih =>
    rw [pick]
    refine ⟨?_, by have := ih.2.1; omega, ?_⟩
    · by_cases h : pick f base g ≤ f a
      · exact Or.inr ⟨a, by simp, by omega⟩
      rw [show max (f a) (pick f base g) = pick f base g by omega]
      rcases ih.1 with h' | ⟨b,hb,e⟩
      · exact Or.inl h'
      · exact Or.inr ⟨b,by simp [hb],e⟩
    · intro b hb
      rcases List.mem_cons.mp hb with rfl | hm
      · omega
      · have := ih.2.2 b hm
        omega

def optimum : List (List Bid) → Nat → Nat → Int
  | [], _, _ => 0
  | _::gs, 0, c => optimum gs 0 c
  | g::gs, n+1, c =>
    let base := optimum gs (n+1) c
    pick (fun b => if b.cost ≤ c then optimum gs n (c-b.cost) + b.gain else base) base g

theorem attained (gs : List (List Bid)) (n c : Nat) :
    Feasible gs n c (optimum gs n c) := by
  induction gs generalizing n c with
  | nil => exact .empty n c
  | cons g gs ih =>
    cases n with
    | zero => exact .skip g (ih 0 c)
    | succ n =>
      let base := optimum gs (n+1) c
      let f := fun b : Bid => if b.cost ≤ c then optimum gs n (c-b.cost) + b.gain else base
      change Feasible (g::gs) (n+1) c (pick f base g)
      rcases (pick_spec f base g).1 with e | ⟨b,hb,e⟩
      · rw [e]
        exact .skip g (ih _ _)
      · rw [e]
        unfold f
        split
        · exact .use hb (by assumption) (ih _ _)
        · exact .skip g (ih _ _)

theorem dominates {gs : List (List Bid)} {n c : Nat} {v : Int}
    (h : Feasible gs n c v) : v ≤ optimum gs n c := by
  induction h with
  | empty => simp [optimum]
  | @skip gs n c v g _ ih =>
    cases n with
    | zero => exact ih
    | succ n =>
      rw [optimum]
      exact Int.le_trans ih (pick_spec _ _ _).2.1
  | @use g gs n c v b hb hc _ ih =>
    let base := optimum gs (n+1) c
    let f := fun a : Bid => if a.cost ≤ c then optimum gs n (c-a.cost) + a.gain else base
    have le := (pick_spec f base g).2.2 b hb
    change v+b.gain ≤ pick f base g
    simp only [f, if_pos hc] at le ⊢
    omega

-- One-wave proxy regret relative to any feasible alternative, including
-- non-additive real rewards, if whole-plan approximation error is bounded.
theorem regret {gs n c v} (h : Feasible gs n c v) (actual alt ε : Int)
    (best : optimum gs n c ≤ actual + ε) (other : alt ≤ v + ε) :
    alt ≤ actual + 2*ε := by
  have := dominates h
  omega

-- A verified incumbent is never overwritten by an unverified candidate.
variable {A : Type}
def accept (checks : A → List Nat) (old fresh : A) :=
  if (checks old).all (fun k => (checks fresh).contains k) then fresh else old

theorem preserve (checks : A → List Nat) (old fresh : A) (k : Nat)
    (h : k ∈ checks old) : k ∈ checks (accept checks old fresh) := by
  unfold accept
  split
  next ok => simpa using List.all_eq_true.mp ok k h
  next => exact h

theorem recursive_preserve (checks : A → List Nat) (old : A) (xs : List A) (k : Nat)
    (h : k ∈ checks old) : k ∈ checks (xs.foldl (accept checks) old) := by
  induction xs generalizing old with
  | nil => exact h
  | cons x xs ih => exact ih _ (preserve checks old x k h)

-- One indistinguishable input, opposite correct actions. No deterministic
-- architecture can be universally optimal even among two budget-one policies.
theorem no_free_policy (choose : Unit → Bool) :
    ∃ world : Bool, choose () ≠ world ∧ ∃ rival : Unit → Bool, rival () = world := by
  exact ⟨!(choose ()), by cases choose () <;> decide, fun _ => !(choose ()), rfl⟩

#print axioms attained
#print axioms dominates
#print axioms regret
#print axioms recursive_preserve
#print axioms no_free_policy
end Collective
