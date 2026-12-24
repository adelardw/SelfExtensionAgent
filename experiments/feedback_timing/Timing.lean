import Std

/- Binary feedback, frozen actions, first verified success. Costs count attempts.
   An oracle may use hidden labels. A real observer is restricted to what it saw. -/
namespace Timing
variable {α : Type}

-- A first-success policy with no observations other than pass or fail has
-- exactly one continuation at every nonterminal decision.
inductive Retry (α : Type) where
  | stop
  | tryOne (action : α) (afterFailure : Retry α)

def order : Retry α → List α
  | .stop => []
  | .tryOne a next => a :: order next

def run (hit : α → Bool) : Retry α → Option α
  | .stop => none
  | .tryOne a next => if hit a then some a else run hit next

theorem binary_only (hit : α → Bool) (p : Retry α) :
    run hit p = (order p).find? hit := by
  induction p with
  | stop => rfl
  | tryOne a next ih =>
    cases h : hit a <;> simp [run, order, h, ih]

-- The lengths at each stage are upper limits shared across branches.
-- A single bit is available between consecutive stages, only on failure.
inductive Plan (α : Type) : List Nat → Type where
  | done {k : Nat} (xs : List α) (bound : xs.length ≤ k) : Plan α [k]
  | fork {k n : Nat} {ns : List Nat} (xs : List α) (bound : xs.length ≤ k)
      (left right : Plan α (n::ns)) : Plan α (k::n::ns)

def capacity : List Nat → Nat
  | [] => 0
  | k::ks => k + 2 * capacity ks

def flatten : {ks : List Nat} → Plan α ks → List α
  | _, .done xs _ => xs
  | _, .fork xs _ l r => xs ++ (flatten l ++ flatten r)

def accepted (hit : α → Bool) : {ks : List Nat} → Plan α ks → List Bool → Bool
  | _, .done xs _, _ => xs.any hit
  | _, .fork xs _ l _, [] => xs.any hit || accepted hit l []
  | _, .fork xs _ l r, b::bs =>
    xs.any hit || (if b then accepted hit r bs else accepted hit l bs)

theorem union_cap {ks : List Nat} (p : Plan α ks) :
    (flatten p).length ≤ capacity ks := by
  induction p with
  | done xs bound => simpa [flatten, capacity] using bound
  | @fork k n ns xs bound l r hl hr =>
    rw [flatten, List.length_append, List.length_append, capacity]
    omega

theorem path_cap (hit : α → Bool) {ks : List Nat} (p : Plan α ks) (bs : List Bool)
    (h : accepted hit p bs = true) : (flatten p).any hit = true := by
  induction p generalizing bs with
  | done => exact h
  | fork xs _ l r hl hr =>
    simp only [flatten, List.any_append, Bool.or_eq_true]
    cases bs with
    | nil =>
      simp only [accepted, Bool.or_eq_true] at h
      exact h.imp_right fun h' => Or.inl (hl [] h')
    | cons b tail =>
      cases b <;> simp only [accepted, Bool.false_eq_true, if_false, if_true,
        Bool.or_eq_true] at h
      · exact h.imp_right fun h' => Or.inl (hl _ h')
      · exact h.imp_right fun h' => Or.inr (hr _ h')

-- Construct one tree, independent of the task. Its list of actions in
-- pre-order is the target list. A different bit string may select each path.
theorem realize (k : Nat) (ks : List Nat) (xs : List α)
    (h : xs.length ≤ capacity (k::ks)) :
    ∃ p : Plan α (k::ks), flatten p = xs := by
  induction ks generalizing k xs with
  | nil =>
    simp [capacity] at h
    exact ⟨.done xs h, rfl⟩
  | cons n ns ih =>
    let tail := xs.drop k
    let m := capacity (n::ns)
    have hlen : tail.length ≤ 2*m := by
      rw [capacity] at h
      dsimp [tail,m]
      rw [List.length_drop]
      omega
    obtain ⟨l,hl⟩ := ih n (tail.take m) (List.length_take_le m tail)
    obtain ⟨r,hr⟩ := ih n (tail.drop m) (by
      change (tail.drop m).length ≤ m
      rw [List.length_drop]
      omega)
    refine ⟨.fork (xs.take k) (List.length_take_le k xs) l r, ?_⟩
    rw [flatten,hl,hr,List.take_append_drop]
    exact List.take_append_drop k xs

theorem reachable (hit : α → Bool) {ks : List Nat} (p : Plan α ks)
    (h : (flatten p).any hit = true) :
    ∃ bs : List Bool, bs.length < ks.length ∧ accepted hit p bs = true := by
  induction p with
  | done xs _ => exact ⟨[], by simp, h⟩
  | fork xs _ l r hl hr =>
    simp only [flatten,List.any_append,Bool.or_eq_true] at h
    rcases h with hx | h' | h'
    · exact ⟨[],by simp, by simp [accepted, hx]⟩
    · obtain ⟨bs,len,ok⟩ := hl h'
      exact ⟨false::bs, by simpa using len, by simp [accepted,ok]⟩
    · obtain ⟨bs,len,ok⟩ := hr h'
      exact ⟨true::bs, by simpa using len, by simp [accepted,ok]⟩

-- For every target list of the permitted length, there is one deployable
-- tree structure with exactly that coverage under clairvoyant routing.
theorem oracle_exact (k : Nat) (ks : List Nat) (xs : List α)
    (h : xs.length ≤ capacity (k::ks)) :
    ∃ p : Plan α (k::ks), ∀ hit : α → Bool,
      (xs.any hit = true ↔ ∃ bs : List Bool, bs.length ≤ ks.length ∧
        accepted hit p bs = true) := by
  obtain ⟨p,hp⟩ := realize k ks xs h
  refine ⟨p,fun hit => ?_⟩
  rw [← hp]
  constructor
  · intro hx
    obtain ⟨bs,hb,ok⟩ := reachable hit p hx
    exact ⟨bs,by simp only [List.length_cons] at hb; omega,ok⟩
  · rintro ⟨bs,_,ok⟩
    exact path_cap hit p bs ok

theorem earlier_bit (a b : Nat) :
    capacity [a,b+1] = capacity [a+1,b]+1 := by
  simp [capacity]
  omega

#print axioms binary_only
#print axioms union_cap
#print axioms oracle_exact
#print axioms earlier_bit
end Timing

namespace Timing

-- Two continuations A and B. Among failed roots, a_i and b_i count
-- exclusive wins in signal group i. Shared successes cancel.
def gain (a b : Nat) := b-a

theorem signal_value (a₀ a₁ b₀ b₁ : Nat) :
    max a₀ b₀ + max a₁ b₁ =
      (a₀ + a₁) + gain a₀ b₀ + gain a₁ b₁ := by
  unfold gain
  omega

theorem switch_iff (a₀ a₁ b₀ b₁ : Nat) :
    max (a₀+a₁) (b₀+b₁) < max a₀ b₀ + max a₁ b₁ ↔
      (a₀ < b₀ ∧ b₁ < a₁) ∨ (b₀ < a₀ ∧ a₁ < b₁) := by
  omega

-- One false intervention cancels one rescue under unit reward.
-- A priced observer must improve by more than its entire intervention cost.
theorem break_even (base hits saved lost price : Nat)
    (paired : hits + lost = base + saved) :
    base + price < hits ↔ lost + price < saved := by omega

#print axioms switch_iff
#print axioms break_even
end Timing
