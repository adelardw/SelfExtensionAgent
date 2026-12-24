import Std

/- One dispatch step after subtracting communication and within-target overlap.
   Each signed marginal is measured in the same units. The empty wave is legal.
   'ordered' means sorted across all targets after the within-target charges.
   Nothing here assumes correctness of the estimated marginal values. -/
namespace Feedback

def takePositive : Nat → List Int → List Int
  | 0, _ => []
  | _ + 1, [] => []
  | k + 1, v :: vs => if 0 < v then v :: takePositive k vs else []

def Ordered (xs : List Int) := xs.Pairwise (fun a b => b ≤ a)

theorem feasible (k : Nat) (xs : List Int) :
    (takePositive k xs).Sublist xs ∧ (takePositive k xs).length ≤ k := by
  induction k generalizing xs with
  | zero => simp [takePositive]
  | succ k ih =>
    cases xs with
    | nil => simp [takePositive]
    | cons x xs =>
      obtain ⟨sub, len⟩ := ih xs
      by_cases pos : 0 < x
      · simp [takePositive, pos, sub, len]
      · simp [takePositive, pos]

theorem nonpositive {ys : List Int} (h : ∀ y ∈ ys, y ≤ 0) : ys.sum ≤ 0 := by
  induction ys with
  | nil => simp
  | cons y ys ih =>
      have a := h y (by simp)
      have b := ih (fun z hz => h z (List.mem_cons_of_mem _ hz))
      rw [List.sum_cons]
      omega

/- An alternative is an arbitrary subset of entries, listed in original order.
   Strictly positive heads may replace the first entry of any nonempty alternative. -/
theorem optimal (k : Nat) (xs ys : List Int) (ordered : Ordered xs)
    (sub : ys.Sublist xs) (fits : ys.length ≤ k) :
    ys.sum ≤ (takePositive k xs).sum := by
  induction k generalizing xs ys with
  | zero =>
    have : ys = [] := by simpa using fits
    simp [this, takePositive]
  | succ k ih =>
    cases xs with
    | nil =>
      have : ys = [] := by simpa using sub
      simp [this, takePositive]
    | cons x xs =>
      obtain ⟨head, tail⟩ := List.pairwise_cons.mp ordered
      have hi : ∀ y ∈ ys, y ≤ x := by
        intro y h
        rcases List.mem_cons.mp (sub.subset h) with eq | inside
        · omega
        · exact head y inside
      by_cases pos : 0 < x
      · simp only [takePositive, if_pos pos, List.sum_cons]
        cases ys with
        | nil =>
          have h := ih xs [] tail (by simp) (by simp)
          simp only [List.sum_nil] at h ⊢
          omega
        | cons y ys =>
          have h := ih xs ys tail sub.of_cons_cons (by simpa using fits)
          have headBound := hi y (by simp)
          rw [List.sum_cons]
          omega
      · simp only [takePositive, if_neg pos, List.sum_nil]
        exact nonpositive (fun y hy => Int.le_trans (hi y hy) (by omega))

/- The jth accepted draft of a target is charged 4 for each earlier one.
   Sum of charges for k drafts is exactly four times the number of pairs. -/
def overlaps : Nat → Nat
  | 0 => 0
  | n + 1 => overlaps n + n

def adjusted (pressure : Int) (i : Nat) (v : Int) : Int :=
  v - pressure - 4 * (i : Int)

theorem diminishing (pressure : Int) (i : Nat) (x y : Int) (h : y ≤ x) :
    adjusted pressure (i + 1) y < adjusted pressure i x := by
  unfold adjusted
  omega

def net (p : Int) : List Int → Int
  | [] => 0
  | x :: xs => adjusted p xs.length x + net p xs

theorem overlap_charge (p : Int) (xs : List Int) :
    net p xs = xs.sum - (xs.length : Int) * p - 4 * (overlaps xs.length : Int) := by
  induction xs with
  | nil => simp [net, overlaps]
  | cons x xs ih =>
    simp [net, ih, adjusted, overlaps, Int.add_mul]
    omega

/- A trace is a sequence of dynamically recomputed waves. Clients may spend
   any fraction of the available slots. Empty waves return control to the root. -/
inductive Trace (reserve : Nat) : Nat → List Nat → Prop
  | done {budget} : reserve ≤ budget → Trace reserve budget []
  | step {budget workers rest} : 0 < workers → workers + reserve ≤ budget →
      Trace reserve (budget - workers) rest → Trace reserve budget (workers :: rest)

theorem bounded {r b : Nat} {xs : List Nat} (h : Trace r b xs) :
    xs.sum + r ≤ b ∧ xs.length ≤ xs.sum := by
  induction h with
  | done h => simp [h]
  | step positive cap _ ih =>
    simp only [List.sum_cons, List.length_cons]
    omega

/- Exact context for a worker means it can recover the observation needed
   for its downstream decision. Different workers may need different packets. -/
variable {S M N A B C : Type}

def Enough (packet : S → M) (need : S → A) :=
  ∃ decode : M → A, ∀ s, decode (packet s) = need s

theorem compose_context {p : S → M} {q : S → N} {a : S → A} {b : S → B}
    (left : Enough p a) (right : Enough q b) (join : A → B → C) :
    Enough (fun s => (p s, q s)) (fun s => join (a s) (b s)) := by
  obtain ⟨f, hf⟩ := left
  obtain ⟨g, hg⟩ := right
  exact ⟨fun z => join (f z.1) (g z.2), fun s => by simp [hf, hg]⟩

theorem cannot_compress {p : S → M} {a : S → A} {s t : S}
    (same : p s = p t) (different : a s ≠ a t) : ¬ Enough p a := by
  rintro ⟨decode, eq⟩
  apply different
  rw [← eq s, ← eq t, same]

/- A role is a prompt constructor and a decoder for a frozen API. The decoder
   can reject a response. Seeds may be arbitrary and correlated across calls. -/
structure Role (State Packet Prompt Reply Action : Type) where
  route : State → Packet
  prompt : Packet → Prompt
  decode : Reply → Option Action

def invoke {P R Z : Type} (api : P → Z → R) (role : Role S M P R A)
    (s : S) (seed : Z) :=
  role.decode (api (role.prompt (role.route s)) seed)

theorem indistinguishable {P R Z : Type} (api : P → Z → R) (role : Role S M P R A)
    {s t : S} (same : role.route s = role.route t) (seed : Z) :
    invoke api role s seed = invoke api role t seed := by
  unfold invoke
  rw [same]

/- If a mandatory action differs on two states merged by the packet, this
   worker cannot always solve both for any common seed. -/
theorem information_limit {P R Z : Type} (api : P → Z → R) (role : Role S M P R A)
    (need : S → A) {s t : S} (same : role.route s = role.route t)
    (diff : need s ≠ need t) (seed : Z) :
    invoke api role s seed ≠ some (need s) ∨ invoke api role t seed ≠ some (need t) := by
  by_cases h : invoke api role s seed = some (need s)
  · right
    intro eq
    apply diff
    exact Option.some.inj (h.symm.trans ((indistinguishable api role same seed).trans eq))
  · exact Or.inl h

/- Per state, compare whole feasible waves including the empty (solo) action.
   'value' must include downstream effects and use the same units as 'estimate'.
   No assumption that the shipped heuristic satisfies this calibration. -/
theorem regret (value estimate : A → Int) (allowed : A → Prop) (eps : Int)
    (calibrated : ∀ a, allowed a → estimate a - eps ≤ value a ∧ value a ≤ estimate a + eps)
    (chosen : A) (feasibleChoice : allowed chosen)
    (best : ∀ a, allowed a → estimate a ≤ estimate chosen) :
    ∀ a, allowed a → value a - value chosen ≤ 2 * eps := by
  intro a ha
  have h := best a ha
  have h₁ := (calibrated chosen feasibleChoice).1
  have h₂ := (calibrated a ha).2
  omega

theorem positive_transfer (value estimate : A → Int) (eps : Int) (solo wave : A)
    (low : estimate wave - eps ≤ value wave) (high : value solo ≤ estimate solo + eps)
    (margin : 2 * eps < estimate wave - estimate solo) : value solo < value wave := by
  omega

/- A sufficient condition for strict advantage. A fixed strategy must use one
   of the same feasible allocations in both states. The two scores can include
   frequency weights, costs and downstream consequences. If no single allocation
   is jointly optimal, separate state-dependent optima strictly beat every fixed
   choice. This says nothing about whether an actual model realizes the optima. -/
theorem adaptation_iff (u v : A → Int) (allowed : A → Prop) (x y : A)
    (bestU : ∀ a, allowed a → u a ≤ u x) (bestV : ∀ a, allowed a → v a ≤ v y) :
    (∀ a, allowed a → u a + v a < u x + v y) ↔
      ¬ ∃ a, allowed a ∧ u a = u x ∧ v a = v y := by
  constructor
  · rintro strict ⟨a, ha, e, f⟩
    have := strict a ha
    omega
  · intro separated a ha
    have hu := bestU a ha
    have hv := bestV a ha
    have h : ¬ (u a = u x ∧ v a = v y) := fun both => separated ⟨a, ha, both⟩
    omega

theorem adaptive_gain (u v : A → Int) (allowed : A → Prop) (x y a b fixed : A)
    (ha : allowed a) (hb : allowed b) (_hf : allowed fixed)
    (eps : Int) (predictionU predictionV : A → Int)
    (boundU : ∀ z, allowed z → predictionU z - eps ≤ u z ∧ u z ≤ predictionU z + eps)
    (boundV : ∀ z, allowed z → predictionV z - eps ≤ v z ∧ v z ≤ predictionV z + eps)
    (chooseU : ∀ z, allowed z → predictionU z ≤ predictionU a)
    (chooseV : ∀ z, allowed z → predictionV z ≤ predictionV b)
    (hx : allowed x) (hy : allowed y)
    (margin : 4 * eps < u x + v y - (u fixed + v fixed)) :
    u fixed + v fixed < u a + v b := by
  have ru := regret u predictionU allowed eps boundU a ha chooseU x hx
  have rv := regret v predictionV allowed eps boundV b hb chooseV y hy
  omega

#print axioms feasible
#print axioms optimal
#print axioms diminishing
#print axioms overlap_charge
#print axioms bounded
#print axioms compose_context
#print axioms cannot_compress
#print axioms indistinguishable
#print axioms information_limit
#print axioms regret
#print axioms positive_transfer
#print axioms adaptation_iff
#print axioms adaptive_gain
end Feedback
