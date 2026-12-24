import Gap

/- Lift per-row inequalities to every finite multiset, with repetitions.
   Thus the bound holds under arbitrary rational joint laws. -/
namespace Paired

theorem find_mix {fs vs : List Nat} {ms : List Mix} {v : Nat}
    (h : covers fs vs ms = true) (hv : v ∈ vs) : ∃ m, valid fs v m = true := by
  induction vs generalizing ms with
  | nil => simp at hv
  | cons x xs ih =>
    cases ms with
    | nil => simp [covers] at h
    | cons m ms =>
      simp only [covers, Bool.and_eq_true] at h
      rcases List.mem_cons.mp hv with rfl | hv
      · exact ⟨m, h.1⟩
      · exact ih h.2 hv

def bill (fs : List Nat) (m : Mix) (xs : List Nat) :=
  (xs.map (mixCost fs m)).sum

theorem bill_cons (fs : List Nat) (w j : Nat) (ms : Mix) (xs : List Nat) :
    bill fs ((w,j)::ms) xs =
      w * charge (fs[j]?.getD 0) xs + bill fs ms xs := by
  induction xs with
  | nil => simp [bill, charge]
  | cons r rs ih =>
    simp only [bill, List.map_cons, List.sum_cons, charge, Nat.mul_add] at ih ⊢
    rw [ih]
    simp only [mixCost, List.map_cons, List.sum_cons]
    omega

theorem lower_bill {multiplier : Nat} {fs xs : List Nat} {m : Mix} {target : Nat}
    (validIds : ∀ e ∈ m, e.2 < fs.length)
    (worse : ∀ f ∈ fs, target < multiplier * charge f xs) :
    weight m * (target + 1) ≤ multiplier * bill fs m xs := by
  induction m with
  | nil => simp [weight]
  | cons e ms ih =>
    obtain ⟨w,j⟩ := e
    obtain ⟨hj, tail⟩ := List.forall_mem_cons.mp validIds
    change j < fs.length at hj
    have step := Nat.mul_le_mul_left w (Nat.succ_le_of_lt (worse _ (List.getElem_mem hj)))
    rw [bill_cons, List.getElem?_eq_getElem hj, Option.getD_some, Nat.mul_add multiplier,
        ← Nat.mul_assoc multiplier w, Nat.mul_comm multiplier w, Nat.mul_assoc w multiplier]
    change (w + weight ms) * _ ≤ _
    rw [Nat.add_mul]
    exact Nat.add_le_add step (ih tail)

theorem upper_bill {fs xs : List Nat} {m : Mix} {v : Nat}
    (law : ∀ i ∈ rows, 18 * mixCost fs m i ≤ 23 * weight m * cost v i)
    (ok : ∀ i ∈ xs, i ∈ rows) :
    18 * bill fs m xs ≤ weight m * (23 * charge v xs) := by
  induction xs with
  | nil => simp [bill, charge]
  | cons r rs ih =>
    obtain ⟨hr,tail⟩ := List.forall_mem_cons.mp ok
    have step := law r hr
    rw [Nat.mul_comm 23, Nat.mul_assoc] at step
    simp only [bill, charge, List.map_cons, List.sum_cons, Nat.mul_add]
    exact Nat.add_le_add step (ih tail)

theorem lift_bound {fs xs : List Nat} {m : Mix} {v : Nat}
    (h : valid fs v m = true) (ok : ∀ i ∈ xs, i ∈ rows) :
    ∃ f ∈ fs, 18 * charge f xs ≤ 23 * charge v xs := by
  simp only [valid, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  apply Classical.byContradiction
  intro fail
  have worse : ∀ f ∈ fs, 23 * charge v xs < 18 * charge f xs := by
    intro f hf
    exact Nat.lt_of_not_ge (fun le => fail ⟨f,hf,le⟩)
  have both := Nat.le_trans (lower_bill h.1.2 worse) (upper_bill h.2 ok)
  exact (Nat.not_succ_le_self _) (Nat.le_of_mul_le_mul_left both h.1.1)

theorem adaptivity_gap (xs : List Nat) (ok : ∀ i ∈ xs, i ∈ rows)
    (v : Nat) (hv : v ∈ adaptive) :
    ∃ f ∈ fixed, 18 * charge f xs ≤ 23 * charge v xs := by
  obtain ⟨m,h⟩ := find_mix certified hv
  exact lift_bound h ok

#print axioms adaptivity_gap
#print axioms sharp

theorem lookup {fs vs : List Nat} {ms : List Mix} {v : Nat} {p : Bound}
    (h : coverAt p fs vs ms = true) (hv : v ∈ vs) : ∃ m, good p fs v m = true := by
  induction vs generalizing ms with
  | nil => simp at hv
  | cons x xs ih =>
    cases ms with
    | nil => simp [coverAt] at h
    | cons m ms =>
      simp only [coverAt,Bool.and_eq_true] at h
      rcases List.mem_cons.mp hv with rfl | hv
      · exact ⟨m,h.1⟩
      · exact ih h.2 hv

theorem upper_at {fs xs : List Nat} {m : Mix} {v : Nat} {p : Bound}
    (law : ∀ i ∈ rows, p.den * mixCost fs m i + weight m * (p.penalty * flag i)
      ≤ weight m * (p.num * cost v i + p.offset))
    (ok : ∀ i ∈ xs, i ∈ rows) :
    p.den * bill fs m xs + weight m * (p.penalty * different xs) ≤
      weight m * (p.num * charge v xs + p.offset * xs.length) := by
  induction xs with
  | nil => simp [bill, different, charge]
  | cons r rs ih =>
    obtain ⟨hr,tail⟩ := List.forall_mem_cons.mp ok
    have step := law r hr
    have previous := ih tail
    simp only [bill,different,charge,List.map_cons,List.sum_cons,List.length_cons,
      Nat.mul_add,Nat.mul_one] at step previous ⊢
    omega

theorem constrained {p : Bound} {ms : List Mix}
    (cover : coverAt p fixed adaptive ms = true)
    (xs : List Nat) (ok : ∀ i ∈ xs, i ∈ rows)
    (share : p.offset * xs.length ≤ p.penalty * different xs)
    (v : Nat) (hv : v ∈ adaptive) :
    ∃ f ∈ fixed, p.den * charge f xs ≤ p.num * charge v xs := by
  obtain ⟨m,h⟩ := lookup cover hv
  simp only [good,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true] at h
  have up := upper_at (p := p) (v := v) (fs := fixed) (m := m) h.2 ok
  have extra := Nat.mul_le_mul_left (weight m) share
  rw [Nat.mul_add] at up
  apply Classical.byContradiction
  intro fail
  have worse : ∀ f ∈ fixed, p.num * charge v xs < p.den * charge f xs := by
    intro f hf
    exact Nat.lt_of_not_ge (fun le => fail ⟨f,hf,le⟩)
  have low := lower_bill h.1.2 worse
  rw [Nat.mul_add,Nat.mul_one] at low
  have := h.1.1
  omega

theorem at_least_half (xs : List Nat) (ok : ∀ i ∈ xs, i ∈ rows)
    (share : xs.length ≤ 2 * different xs) (v : Nat) (hv : v ∈ adaptive) :
    ∃ f ∈ fixed, 24 * charge f xs ≤ 29 * charge v xs :=
  constrained half_cert xs ok (by simp only [halfGap]; omega) v hv

theorem at_least_three_quarters (xs : List Nat) (ok : ∀ i ∈ xs, i ∈ rows)
    (share : 3 * xs.length ≤ 4 * different xs) (v : Nat) (hv : v ∈ adaptive) :
    ∃ f ∈ fixed, 56 * charge f xs ≤ 61 * charge v xs :=
  constrained most_cert xs ok (by simp only [mostGap]; omega) v hv

#print axioms at_least_half
#print axioms at_least_three_quarters
#print axioms half_sharp
#print axioms most_sharp
end Paired
namespace Paired
def decisive (v f : Nat) : Bool :=
  rows.all (fun r => gap r == 0 || cost v r == cost f r)

def representatives := [93,95,117,119].map fun j => fixed[j]?.getD 0

set_option maxHeartbeats 8000000
set_option maxRecDepth 20000

theorem decisive_cover : adaptive.all (fun v => representatives.any (decisive v)) = true := by
  decide +kernel

theorem reps_in {x : Nat} (hx : x ∈ representatives) : x ∈ fixed := by
  obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hx
  have n : fixed.length = 120 := sizes.2
  have hj' : j < fixed.length := by simp at hj; omega
  rw [List.getElem?_eq_getElem hj', Option.getD_some]
  exact List.getElem_mem hj'

theorem always_different (xs : List Nat) (ok : ∀ i ∈ xs, i ∈ rows ∧ gap i ≠ 0)
    (v : Nat) (hv : v ∈ adaptive) :
    ∃ f ∈ fixed, charge f xs = charge v xs := by
  obtain ⟨f,hf,h⟩ := List.any_eq_true.mp (List.all_eq_true.mp decisive_cover v hv)
  refine ⟨f, reps_in hf, ?_⟩
  apply congrArg List.sum
  apply List.map_congr_left
  intro i hi
  obtain ⟨hr,hd⟩ := ok i hi
  have he := List.all_eq_true.mp h i hr
  have hno : (gap i == 0) = false := by simp [hd]
  rw [hno, Bool.false_or] at he
  exact (eq_of_beq he).symm

#print axioms always_different
end Paired
