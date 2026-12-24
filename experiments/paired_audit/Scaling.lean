import Std

/- Breadth-first simulation. The structure restriction is one nonterminal hit
   at most on any path. It holds for a relevance-respecting paired OR audit.
   The unrestricted model permits additional informative side tests. -/
namespace Scaling

inductive Tree where
  | leaf
  | ask (label : Nat) (miss hit : Tree)

open Tree

def budget : Tree → Nat → Prop
  | leaf, _ => True
  | ask _ a b, 0 => budget a 0 ∧ b = leaf
  | ask _ a b, n+1 => budget a (n+1) ∧ budget b n

def level : Tree → Nat → List Nat
  | leaf, _ => []
  | ask q _ _, 0 => [q]
  | ask _ a b, n+1 => level a n ++ level b n

def breadth (t : Tree) : Nat → List Nat
  | 0 => []
  | n+1 => breadth t n ++ level t n

def trace (x : Nat → Bool) : Tree → List Nat
  | leaf => []
  | ask q a b => q :: (if x q then trace x b else trace x a)

theorem included (x : Nat → Bool) (t : Tree) (d : Nat)
    (h : (trace x t).length ≤ d) : trace x t ⊆ breadth t d := by
  induction d generalizing t with
  | zero =>
    simp at h
    simp [h]
  | succ d ih =>
    cases t with
    | leaf => simp [trace]
    | ask q a b =>
      have expand : breadth (ask q a b) (d+1) = q ::
          ((List.range d).flatMap (fun n => level a n ++ level b n)) := by
        clear h ih
        induction d with
        | zero => simp [breadth, level]
        | succ d hd =>
          rw [breadth, hd, List.range_succ, List.flatMap_append]
          simp [level]
      have sub (s : Tree) (hs : s = a ∨ s = b) (hl : (trace x s).length ≤ d) :
          trace x s ⊆ (List.range d).flatMap (fun n => level a n ++ level b n) := by
        have eq : breadth s d = (List.range d).flatMap (level s) := by
          clear hl ih h expand
          induction d with
          | zero => simp [breadth]
          | succ n he =>
            rw [breadth, he, List.range_succ, List.flatMap_append]
            simp
        intro u hu
        have mem := ih s hl hu
        rw [eq] at mem
        obtain ⟨n, hn, hn'⟩ := List.mem_flatMap.mp mem
        apply List.mem_flatMap.mpr
        exact ⟨n, hn, List.mem_append.mpr (by rcases hs with rfl|rfl <;> simp [hn'])⟩
      rw [expand]
      simp only [trace] at h ⊢
      split at h <;> rename_i hx
      · rw [if_pos hx]
        exact List.cons_subset_cons _ (sub b (Or.inr rfl) (by simpa using h))
      · rw [if_neg hx]
        exact List.cons_subset_cons _ (sub a (Or.inl rfl) (by simpa using h))

theorem level_linear (t : Tree) (d : Nat) (h : budget t 1) :
    (level t d).length ≤ d+1 := by
  have zero (s : Tree) (n : Nat) (hz : budget s 0) : (level s n).length ≤ 1 := by
    induction n generalizing s with
    | zero => cases s <;> simp [level]
    | succ n ih =>
      cases s with
      | leaf => simp [level]
      | ask q a b =>
        obtain ⟨ha,rfl⟩ := hz
        simpa [level] using ih a ha
  induction d generalizing t with
  | zero => cases t <;> simp [level]
  | succ d ih =>
    cases t with
    | leaf => simp [level]
    | ask q a b =>
      simp only [level, List.length_append]
      exact Nat.add_le_add (ih a h.1) (zero b d h.2)

theorem paired_prefix (t : Tree) (d : Nat) (h : budget t 1) :
    2 * (breadth t d).length ≤ d*(d+1) := by
  induction d with
  | zero => simp [breadth]
  | succ d ih =>
    have step := level_linear t d h
    rw [breadth, List.length_append, Nat.add_mul d 1, Nat.mul_add d (d+1), Nat.one_mul, Nat.mul_one]
    omega

theorem general_prefix (t : Tree) (d : Nat) : (breadth t d).length < 2^d := by
  have width (s : Tree) (n : Nat) : (level s n).length ≤ 2^n := by
    induction n generalizing s with
    | zero => cases s <;> simp [level]
    | succ n ih =>
      cases s with
      | leaf => simp [level]
      | ask q a b =>
        rw [level,List.length_append,Nat.pow_succ,Nat.mul_two]
        exact Nat.add_le_add (ih a) (ih b)
  induction d with
  | zero => simp [breadth]
  | succ n ih =>
    rw [breadth,List.length_append,Nat.pow_succ,Nat.mul_two]
    exact Nat.add_lt_add_of_lt_of_le ih (width t n)

-- If n ≤ m², a single breadth-first ordering costs at most m times
-- every relevance-respecting trace after removing duplicate labels.
theorem paired_factor (t : Tree) (d m n : Nat) (h : budget t 1) (hn : n ≤ m*m) :
    min n (breadth t d).length ≤ m*d := by
  by_cases hd : d ≤ m
  · have hp := paired_prefix t d h
    have := Nat.mul_le_mul_right d hd
    rw [Nat.mul_add, Nat.mul_one] at hp
    have h2 : d ≤ d*d := by cases d with
                               | zero => simp
                               | succ k => rw [Nat.mul_succ]; omega
    omega
  · exact Nat.le_trans (Nat.min_le_left _ _) (Nat.le_trans hn (Nat.mul_le_mul_left m (by omega)))

-- n ≥ 2^k. Short traces are cheap to simulate. Long traces cost at most n.
theorem unrestricted_factor (t : Tree) (d k n : Nat) (hd : 0 < d) (hn : 2^k ≤ n) :
    k * min n (breadth t d).length ≤ n*d := by
  by_cases h : k ≤ d
  · rw [Nat.mul_comm]
    exact Nat.mul_le_mul (Nat.min_le_left _ _) h
  · have hk : k ≤ d * 2^(k-d) := by
      have aux (a : Nat) : d + a ≤ d * 2^a := by
        induction a with
        | zero => simp
        | succ a ih =>
          rw [Nat.pow_succ, ← Nat.mul_assoc]
          omega
      have := aux (k-d)
      omega
    have small : min n (breadth t d).length ≤ 2^d :=
      Nat.le_trans (Nat.min_le_right _ _) (Nat.le_of_lt (general_prefix t d))
    apply Nat.le_trans (Nat.mul_le_mul hk small)
    rw [Nat.mul_assoc, ← Nat.pow_add, Nat.sub_add_cancel (by omega), Nat.mul_comm]
    exact Nat.mul_le_mul_right d hn

theorem sum_perm {xs ys : List Nat} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap => simp; omega
  | trans _ _ ih jh => exact ih.trans jh

-- The unique successful label in the right block is uniform. Every fixed
-- order must pay at least its within-block rank on each row.
theorem rank_floor {ranks : List Nat} (size : Nat)
    (h : ranks.Perm ((List.range size).map Nat.succ)) :
    2*ranks.sum = size*(size+1) := by
  rw [sum_perm h]
  clear h
  induction size with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ,List.map_append,List.sum_append]
    simp only [List.map_cons,List.map_nil,List.sum_cons,List.sum_nil]
    rw [Nat.add_mul n 1, Nat.mul_add n (n+1), Nat.one_mul, Nat.mul_one]
    omega

#print axioms paired_factor
#print axioms unrestricted_factor
#print axioms included
#print axioms rank_floor
-- k+1 private groups. Each nonterminal hit closes at least one group.
theorem width_power (t : Tree) (d k : Nat) (h : budget t k) :
    (level t d).length ≤ (d+1)^k := by
  induction d generalizing t k with
  | zero => cases t <;> simp [level]
  | succ d ih =>
    cases t with
    | leaf => simp [level]
    | ask q a b =>
      cases k with
      | zero =>
        obtain ⟨ha,rfl⟩ := h
        simpa [level] using ih a 0 ha
      | succ k =>
        rw [level,List.length_append]
        apply Nat.le_trans (Nat.add_le_add (ih a (k+1) h.1) (ih b k h.2))
        rw [Nat.pow_succ, Nat.pow_succ, ← Nat.mul_succ]
        exact Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (by omega) k)

theorem group_prefix (t : Tree) (d k : Nat) (h : budget t k) :
    (breadth t d).length ≤ d^(k+1) := by
  induction d with
  | zero => simp [breadth]
  | succ d ih =>
    rw [breadth,List.length_append,Nat.pow_succ,Nat.mul_succ]
    apply Nat.add_le_add _ (width_power t d k h)
    rw [Nat.pow_succ] at ih
    exact Nat.le_trans ih (Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (by omega) k))

theorem group_factor (t : Tree) (d k m n : Nat)
    (h : budget t k) (hn : n ≤ m^(k+1)) :
    min n (breadth t d).length ≤ m^k*d := by
  by_cases hd : d ≤ m
  · have hp := group_prefix t d k h
    rw [Nat.pow_succ] at hp
    exact Nat.le_trans (Nat.min_le_right _ _)
      (Nat.le_trans hp (Nat.mul_le_mul_right _ (Nat.pow_le_pow_left hd k)))
  · rw [Nat.pow_succ] at hn
    exact Nat.le_trans (Nat.min_le_left _ _)
      (Nat.le_trans hn (Nat.mul_le_mul_left _ (by omega)))

-- On m^(k+1) equally weighted rows, the last group has one distinct hit per
-- row. Compare its summed ranks against an adaptive cap of (k+1)*m per row.
theorem group_lower (m k : Nat) (ranks : List Nat) (adaptiveTotal : Nat)
    (h : ranks.Perm ((List.range (m^(k+1))).map Nat.succ))
    (cap : adaptiveTotal ≤ m^(k+1)*((k+1)*m)) :
    m^k * adaptiveTotal ≤ (k+1)*(2*ranks.sum) := by
  rw [rank_floor _ h]
  apply Nat.le_trans (Nat.mul_le_mul_left _ cap)
  calc
    m^k * (m^(k+1)*((k+1)*m)) = (k+1)*(m^(k+1)*m^(k+1)) := by
      rw [Nat.pow_succ]
      ac_rfl
    _ ≤ _ := Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (by omega))

#print axioms group_factor
#print axioms group_lower
end Scaling
