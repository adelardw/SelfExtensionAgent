import Std

/- A common order of probes. Slots that fail eligibility have no row.
   A sequential scheduler reads each row up to its first disagreement,
   inclusive, or the end of the capped list. It caches the longest prefix.
   A batch scheduler asks one more label while any survivor remains. -/
namespace Contrast.Order

variable {Probe : Type}
abbrev Row (P : Type) := P → Bool

def cost (r : Row Probe) : List Probe → Nat
  | [] => 0
  | p :: ps => if r p then cost r ps + 1 else 1

def survives (r : Row Probe) (ps : List Probe) := ps.all r

def unionCost (ps : List Probe) : List (Row Probe) → Nat
  | [] => 0
  | r :: rs => max (cost r ps) (unionCost ps rs)

def serial (ps : List Probe) : List (Row Probe) → Nat
  | [] => 0
  | r :: rs => if survives r ps then cost r ps else max (cost r ps) (serial ps rs)

def batch : List Probe → List (Row Probe) → Nat
  | [], _ => 0
  | _ :: _, [] => 0
  | p :: ps, r :: rs => batch ps ((r :: rs).filter (fun x => x p)) + 1

theorem upper (r : Row Probe) (ps : List Probe) : cost r ps ≤ ps.length := by
  induction ps with
  | nil => simp [cost]
  | cons p ps ih => simp only [cost, List.length_cons]; split <;> omega

theorem full (r : Row Probe) (ps : List Probe) (h : survives r ps = true) :
    cost r ps = ps.length := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    simp [survives] at h
    simp [cost, h.1, ih (List.all_eq_true.mpr h.2)]

theorem unionUpper (ps : List Probe) (rs : List (Row Probe)) :
    unionCost ps rs ≤ ps.length := by
  induction rs with
  | nil => simp [unionCost]
  | cons r rs ih => have := upper r ps; simp only [unionCost]; omega

theorem serialUnion (ps : List Probe) (rs : List (Row Probe)) :
    serial ps rs = unionCost ps rs := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    simp only [serial, unionCost, ih]
    split
    · next h => have := unionUpper ps rs; rw [full _ _ h]; omega
    · rfl

theorem advance (p : Probe) (ps : List Probe) (r : Row Probe) (rs : List (Row Probe)) :
    unionCost (p :: ps) (r :: rs) =
      unionCost ps ((r :: rs).filter (fun x => x p)) + 1 := by
  induction rs generalizing r with
  | nil => cases h : r p <;> simp [unionCost, cost, h]
  | cons s rs ih =>
    rw [unionCost, ih s, List.filter_cons (x := r)]
    cases h : r p <;> simp only [cost, h, Bool.false_eq_true, if_false, if_true]
    · omega
    · rw [unionCost]; omega

theorem batchUnion (ps : List Probe) (rs : List (Row Probe)) :
    batch ps rs = unionCost ps rs := by
  induction ps generalizing rs with
  | nil =>
    induction rs with
    | nil => rfl
    | cons r rs ih =>
      simp [batch] at ih
      simp [batch, unionCost, cost, ← ih]
  | cons p ps ih =>
    cases rs with
    | nil => rfl
    | cons r rs => rw [batch, ih, advance]

theorem equalLabels (ps : List Probe) (rs : List (Row Probe)) :
    serial ps rs = batch ps rs := by rw [serialUnion, batchUnion]

end Contrast.Order

#print axioms Contrast.Order.equalLabels
