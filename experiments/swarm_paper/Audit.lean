import Std

/- One row per task. Each entry is (passes of A) - (passes of B)
   for a single artifact under the old checker. All identical artifacts
   in that task must keep the same verdict. A refinement can only reject. -/
namespace Audit

inductive Drop : List Int → Int → Prop
  | empty : Drop [] 0
  | keep {xs v} (x : Int) (tail : Drop xs v) : Drop (x :: xs) v
  | remove {xs v} (x : Int) (tail : Drop xs v) : Drop (x :: xs) (x + v)

def exposure : List Int → Int
  | [] => 0
  | x :: xs => max 0 x + exposure xs

theorem drop_bound {xs : List Int} {v : Int} (h : Drop xs v) : v ≤ exposure xs := by
  induction h with
  | empty => exact Int.le_refl _
  | keep x tail ih => simp only [exposure]; omega
  | remove x tail ih => simp only [exposure]; omega

theorem drop_attained (xs : List Int) : Drop xs (exposure xs) := by
  induction xs with
  | nil => exact .empty
  | cons x xs ih =>
    rw [exposure]
    by_cases h : 0 ≤ x
    · rw [Int.max_eq_right h]
      exact .remove x ih
    · rw [Int.max_eq_left (by omega : x ≤ 0), Int.zero_add]
      exact .keep x ih

/- Skipping a task costs nothing. Opening it consumes one unit, independently
   of how many distinct artifacts are rejected in that task. -/
inductive Loss : List (List Int) → Nat → Int → Prop
  | nil (k : Nat) : Loss [] k 0
  | skip {ts k v} (t : List Int) (h : Loss ts k v) : Loss (t :: ts) k v
  | take {ts k v t d} (row : Drop t d) (h : Loss ts k v) : Loss (t :: ts) (k+1) (d+v)

def worst : List (List Int) → Nat → Int
  | [], _ => 0
  | _ :: ts, 0 => worst ts 0
  | t :: ts, k+1 => max (worst ts (k+1)) (exposure t + worst ts k)

theorem loss_bound {ts k v} (h : Loss ts k v) : v ≤ worst ts k := by
  induction h with
  | nil => exact Int.le_refl _
  | @skip ts k v t h ih =>
    cases k with
    | zero => exact ih
    | succ k => exact Int.le_trans ih (Int.le_max_left _ _)
  | take row h ih =>
    exact Int.le_trans (Int.add_le_add (drop_bound row) ih) (Int.le_max_right _ _)

theorem loss_attained (ts : List (List Int)) (k : Nat) : Loss ts k (worst ts k) := by
  induction ts generalizing k with
  | nil => exact .nil _
  | cons t ts ih =>
    cases k with
    | zero => exact .skip t (ih 0)
    | succ k =>
      rw [worst]
      by_cases h : worst ts (k+1) ≤ exposure t + worst ts k
      · rw [Int.max_eq_right h]
        exact .take (drop_attained t) (ih k)
      · rw [Int.max_eq_left (by omega : exposure t + worst ts k ≤ worst ts (k+1))]
        exact .skip t (ih (k+1))

theorem strict_certificate (ts : List (List Int)) (k : Nat) (gap : Int) :
    (∀ v, Loss ts k v → 0 < gap - v) ↔ worst ts k < gap := by
  constructor
  · intro h
    have := h _ (loss_attained ts k)
    omega
  · intro h v hv
    have := loss_bound hv
    omega

example : worst [[2, -1], [1, -1], [0]] 1 = 2 := by decide
example : worst [[2, -1], [1, -1], [0]] 2 = 3 := by decide

#print axioms drop_bound
#print axioms drop_attained
#print axioms loss_bound
#print axioms loss_attained
#print axioms strict_certificate
end Audit

namespace Probes

/- Each row contains the failed probe IDs for one eligible, accepted run.
   Repeated submissions have repeated rows. Probe IDs are unique across tasks. -/
def hit (ks row : List Nat) := ks.any (fun k => row.contains k)

def rejected (ks : List Nat) (rows : List (List Nat)) :=
  rows.countP (hit ks)

theorem union_bound (k : Nat) (ks : List Nat) (rows : List (List Nat)) :
    rejected (k :: ks) rows ≤ rejected [k] rows + rejected ks rows := by
  induction rows with
  | nil => simp [rejected]
  | cons r rs ih =>
    unfold rejected at *
    simp only [List.countP_cons, hit, List.any_cons, List.any_nil, Bool.or_false] at *
    by_cases a : k ∈ r <;> by_cases b : ∃ x ∈ ks, x ∈ r <;>
      simp [a, b] <;> omega

theorem bounded_damage (ks : List Nat) (rows : List (List Nat)) (b : Nat)
    (bound : ∀ k ∈ ks, rejected [k] rows ≤ b) :
    rejected ks rows ≤ ks.length * b := by
  induction ks with
  | nil => simp [rejected, hit]
  | cons k ks ih =>
    have h := ih (fun x hx => bound x (List.mem_cons_of_mem k hx))
    have step := Nat.le_trans (union_bound k ks rows)
      (Nat.add_le_add (bound k (by simp)) h)
    simpa [Nat.add_mul, Nat.add_comm] using step

theorem no_reversal (ks : List Nat) (left right : List (List Nat)) (b : Nat)
    (bound : ∀ k ∈ ks, rejected [k] left ≤ b)
    (gap : right.length + ks.length * b ≤ left.length) :
    right.length - rejected ks right ≤ left.length - rejected ks left := by
  have := bounded_damage ks left b bound
  omega

/- Instantiate with the two decisive checks numbered 0 and 1, all others
   unused. Ten further Evolved and all eleven Flat files pass all probes. -/
def leftRows := [[0], [1]] ++ List.replicate 10 ([] : List Nat)
def rightRows := List.replicate 11 ([] : List Nat)

theorem two_needed (ks : List Nat) (small : ks.length ≤ 1) :
    rightRows.length - rejected ks rightRows ≤ leftRows.length - rejected ks leftRows := by
  apply no_reversal ks leftRows rightRows 1
  · intro k _
    by_cases zero : k = 0
    · subst k
      decide
    · by_cases one : k = 1
      · subst k
        decide
      · simp [leftRows, rejected, hit, zero, one, List.replicate_succ]
  · simp [leftRows, rightRows]
    omega

theorem two_suffice :
    leftRows.length - rejected [0,1] leftRows < rightRows.length - rejected [0,1] rightRows := by
  decide

#print axioms union_bound
#print axioms bounded_damage
#print axioms no_reversal
#print axioms two_needed
#print axioms two_suffice
end Probes
