import Std

/- Generic statements about fixed traces. A prover checks the model of the
scheduler. It does not certify external inference or the Python interpreter. -/
namespace Portfolio

variable {α : Type} (ok : α → Bool)

def run (budget : Nat) (xs : List α) := (xs.take budget).find? ok

def spent : Nat → List α → Nat
  | 0, _ => 0
  | _ + 1, [] => 0
  | n + 1, x :: xs => 1 + if ok x then 0 else spent n xs

theorem call_bound (budget : Nat) (xs : List α) : spent ok budget xs ≤ budget := by
  induction budget generalizing xs with
  | zero => simp [spent]
  | succ n ih =>
    cases xs with
    | nil => simp [spent]
    | cons x xs =>
      have := ih xs
      simp only [spent]
      split <;> omega

theorem accepted_checked {b : Nat} {xs : List α} {x : α}
    (h : run ok b xs = some x) : x ∈ xs.take b ∧ ok x = true :=
  ⟨List.mem_of_find?_eq_some h, List.find?_some h⟩

theorem success_iff (b : Nat) (xs : List α) :
    (run ok b xs).isSome = true ↔ ∃ x ∈ xs.take b, ok x = true :=
  List.find?_isSome

theorem order_invariant {b : Nat} {xs ys : List α}
    (p : xs.Perm ys) (h : xs.length ≤ b) :
    (run ok b xs).isSome = (run ok b ys).isSome := by
  have g : ys.length ≤ b := p.length_eq ▸ h
  apply Bool.eq_iff_iff.mpr
  rw [success_iff, success_iff, List.take_of_length_le h, List.take_of_length_le g]
  exact ⟨fun ⟨x, hx, valid⟩ => ⟨x, p.mem_iff.mp hx, valid⟩,
         fun ⟨x, hx, valid⟩ => ⟨x, p.mem_iff.mpr hx, valid⟩⟩

theorem selected_ties_control (root first second : α) :
    (run ok 3 [root, second, first]).isSome =
    (run ok 3 [root, first, second]).isSome :=
  order_invariant ok ((List.Perm.swap first second []).cons root) (by simp)

-- Abstract yield streams. Abandon an exhausted branch immediately.
def weave : List α → List α → List α
  | [], ys => ys
  | x :: xs, [] => x :: xs
  | x :: xs, y :: ys => x :: y :: weave xs ys

theorem protected_prefix (n : Nat) (xs ys : List α) :
    xs.take n ⊆ (weave xs ys).take (2*n) := by
  induction n generalizing xs ys with
  | zero => simp
  | succ n ih =>
    cases xs with
    | nil => simp
    | cons x xs =>
      cases ys with
      | nil =>
        rw [weave]
        intro v hv
        have h : n+1 ≤ 2*(n+1) := by omega
        have eq : ((x :: xs).take (2*(n+1))).take (n+1) = (x :: xs).take (n+1) := by
          rw [List.take_take, Nat.min_eq_left h]
        rw [← eq] at hv
        exact List.mem_of_mem_take hv
      | cons y ys =>
        rw [weave, show 2*(n+1) = 2*n+2 by omega]
        intro v hv
        simp only [List.take_succ_cons, List.mem_cons] at hv ⊢
        exact hv.elim Or.inl (fun h => Or.inr (Or.inr (ih xs ys h)))

theorem reserve (n : Nat) (xs ys : List α)
    (h : (run ok n xs).isSome = true) :
    (run ok (2*n) (weave xs ys)).isSome = true := by
  rw [success_iff] at h ⊢
  obtain ⟨x, hx, good⟩ := h
  exact ⟨x, protected_prefix n xs ys hx, good⟩

-- Oldest first. The caller provides the older history and the visible suffix.
def protect (shape : α → Bool) (older visible : List α) : List α :=
  if visible.any shape then visible else
    match older.reverse.find? shape, visible with
    | some a, _ :: tail => a :: tail
    | _, _ => visible

theorem protect_length (shape : α → Bool) (older visible : List α) :
    (protect shape older visible).length = visible.length := by
  unfold protect
  split
  · rfl
  · cases visible <;> cases older.reverse.find? shape <;> rfl

theorem protect_coverage (shape : α → Bool)
    (necessary : ∀ a, ok a = true → shape a = true)
    (older visible : List α) (h : visible.any ok = true) :
    protect shape older visible = visible := by
  obtain ⟨a, ha, good⟩ := List.any_eq_true.mp h
  have seen : visible.any shape = true := List.any_eq_true.mpr ⟨a, ha, necessary a good⟩
  simp [protect, seen]

-- A single task has a set of winning roles. The first winner in an arrival
-- order is pivotal. Earlier players have not covered this task.
theorem pivotal {xs : List α} {x : α} (before : xs.any ok = false) :
    (xs ++ [x]).any ok = ok x := by simp [before]

-- Count each unit as 1/60. This is integral for one to five winning roles.
theorem credit_efficiency (m : Nat) (bounded : m ≤ 5) :
    m * (60 / m) = if m = 0 then 0 else 60 := by
  have : m = 0 ∨ m = 1 ∨ m = 2 ∨ m = 3 ∨ m = 4 ∨ m = 5 := by omega
  rcases this with h|h|h|h|h|h <;> subst m <;> decide

-- A multiset of remaining capacities suffices when every remaining item may
-- go into any bin. Choosing a capacity removes one occurrence, not all.
def Fits : List Nat → List Nat → Prop
  | [], _ => True
  | w :: ws, caps =>
    ∃ c ∈ caps, w ≤ c ∧ Fits ws ((c-w) :: caps.erase c)

theorem fits_perm (ws : List Nat) {a b : List Nat} (perm : a.Perm b) :
    Fits ws a ↔ Fits ws b := by
  induction ws generalizing a b with
  | nil => simp [Fits]
  | cons w ws ih =>
    constructor
    · rintro ⟨c, hc, h, rest⟩
      exact ⟨c, perm.mem_iff.mp hc, h, (ih ((perm.erase c).cons (c-w))).mp rest⟩
    · rintro ⟨c, hc, h, rest⟩
      exact ⟨c, perm.mem_iff.mpr hc, h, (ih ((perm.erase c).cons (c-w))).mpr rest⟩

theorem equal_bin_pruning (ws : List Nat) (w c : Nat) (pre post : List Nat) :
    Fits ws (pre ++ (c-w) :: post) ↔
    Fits ws ((c-w) :: (pre ++ c :: post).erase c) := by
  have pp : (pre ++ c :: post).Perm (c :: (pre ++ post)) := List.perm_middle
  have erased : ((pre ++ c :: post).erase c).Perm (pre ++ post) := by
    simpa using pp.erase c
  exact fits_perm ws (List.perm_middle.trans (erased.symm.cons _))

-- Exchange the first two items. They either use one bin or two bins.
theorem fits_swap (x y : Nat) (ws caps : List Nat)
    (h : Fits (x :: y :: ws) caps) : Fits (y :: x :: ws) caps := by
  obtain ⟨c, hc, xc, next⟩ := h
  obtain ⟨d, hd, yd, rest⟩ := next
  rw [List.mem_cons] at hd
  rcases hd with same | diff
  · subst d
    rw [List.erase_cons_head] at rest
    refine ⟨c, hc, by omega, c-y, by simp, by omega, ?_⟩
    rw [List.erase_cons_head, show c-y-x = c-x-y by omega]
    exact rest
  · have pc := List.perm_cons_erase hc
    have pd := List.perm_cons_erase diff
    have hh := pc.trans (pd.cons c)
    have goal := hh.trans (List.Perm.swap d c _)
    apply (fits_perm _ goal).mpr
    refine ⟨d, by simp, yd, ?_⟩
    rw [List.erase_cons_head]
    apply (fits_perm _ (List.Perm.swap c (d-y) _)).mpr
    refine ⟨c, by simp, xc, ?_⟩
    rw [List.erase_cons_head]
    apply (fits_perm _ (List.Perm.swap (d-y) (c-x) _)).mpr
    have eq := (pd.cons (c-x)).erase d
    have drop : (((c-x) :: d :: (caps.erase c).erase d).erase d).Perm
        ((c-x) :: (caps.erase c).erase d) := by
      have move := (List.Perm.swap d (c-x) ((caps.erase c).erase d)).erase d
      simpa using move
    exact (fits_perm ws ((eq.trans drop).cons (d-y))).mp rest

theorem item_order {xs ys : List Nat} (perm : xs.Perm ys) (caps : List Nat) :
    Fits xs caps ↔ Fits ys caps := by
  induction perm generalizing caps with
  | nil => rfl
  | cons w _ ih =>
    simp only [Fits]
    exact exists_congr fun _ => and_congr_right fun _ => and_congr_right fun _ => ih _
  | swap x y ws => exact ⟨fits_swap y x ws caps, fits_swap x y ws caps⟩
  | trans _ _ left right => exact (left caps).trans (right caps)

-- Integer units are half a solved instance. This allows negative credit.
def twiceA (base a b both : Int) := (a-base)+(both-b)
def twiceB (base a b both : Int) := (b-base)+(both-a)

theorem attribution_sum (base a b both : Int) :
    twiceA base a b both + twiceB base a b both = 2*(both-base) := by
  unfold twiceA twiceB
  omega

theorem observed_credit :
    twiceA 33 105 43 106 = 135 ∧ twiceB 33 105 43 106 = 11 := by decide

end Portfolio

namespace Portfolio

-- Enumerate each permutation by pulling an unused index out of the suffix.
def orders : Nat → List Nat → List (List Nat)
  | 0, _ => [[]]
  | n+1, pool => pool.flatMap fun i => (orders n (pool.erase i)).map (i :: ·)

def permutations := orders 5 [0,1,2,3,4]

def pivotCount (wins : List Nat) (i : Nat) :=
  permutations.countP fun xs => xs.find? (wins.contains ·) == some i

def fair (wins : List Nat) : Bool :=
  (List.range 5).all fun i =>
    pivotCount wins i == if wins.contains i then 120 / wins.length else 0

def coalitions : Nat → List (List Nat)
  | 0 => [[]]
  | n+1 => let sub := coalitions n
           sub ++ sub.map (n :: ·)

theorem five_players : permutations.length = 120 ∧
    permutations.eraseDups.length = 120 ∧
    permutations.all (·.isPerm [0,1,2,3,4]) = true ∧
    (coalitions 5).length = 32 ∧ (coalitions 5).eraseDups.length = 32 ∧
    (coalitions 5).all fair = true := by
  set_option maxHeartbeats 3000000 in
    decide +kernel

end Portfolio

namespace Portfolio

-- An abstract evidence record. Equality is on the scope and candidate, not an
-- assumption of collision resistance about a particular digest implementation.
structure Evidence where
  scope : Nat
  candidate : Nat
  sequenceId : Nat
  success : Bool
  stale : Bool
  fields : List Nat

def usable (scope candidate start stop : Nat) (required : List Nat) (e : Evidence) : Bool :=
  e.scope == scope && e.candidate == candidate && start < e.sequenceId &&
    e.sequenceId ≤ stop && e.success && !e.stale && !required.isEmpty &&
    required.all (e.fields.contains ·)

def resume (scope candidate start stop : Nat) (required : List Nat)
    (approved : Bool) (records : List Evidence) :=
  approved && records.any (usable scope candidate start stop required)

theorem fresh_evidence {s c start stop : Nat} {keys : List Nat}
    {approved : Bool} {rows : List Evidence}
    (h : resume s c start stop keys approved rows = true) :
    approved = true ∧ keys ≠ [] ∧ ∃ e ∈ rows,
      e.scope = s ∧ e.candidate = c ∧ start < e.sequenceId ∧ e.sequenceId ≤ stop ∧
      e.success = true ∧ e.stale = false ∧ keys ⊆ e.fields := by
  obtain ⟨yes, found⟩ := Bool.and_eq_true_iff.mp h
  obtain ⟨e, mem, bound⟩ := List.any_eq_true.mp found
  simp [usable, List.all_eq_true] at bound
  obtain ⟨⟨⟨⟨⟨⟨⟨hs,hc⟩,lo⟩,hi⟩,pass⟩,fresh⟩,nonempty⟩,covered⟩ := bound
  exact ⟨yes, nonempty, e, mem, hs, hc, lo, hi, pass, fresh, fun _ hx => covered _ hx⟩

theorem stale_only_rejected {s c start stop : Nat} {keys : List Nat} {rows : List Evidence}
    {approved : Bool} (old : ∀ e ∈ rows, e.sequenceId ≤ start) :
    resume s c start stop keys approved rows = false := by
  apply Bool.eq_false_iff.mpr
  intro h
  obtain ⟨_,_,e,mem,_,_,lo,_⟩ := fresh_evidence h
  exact Nat.not_lt_of_le (old e mem) lo

-- Candidates are retained across generations. This holds on a fixed development
-- score function and makes no statement about a different test distribution.
theorem incumbent_bound {α : Type} (score : α → Nat) (current : α)
    (past proposals : List α) (best : α) (mem : current ∈ past)
    (elite : ∀ x ∈ past ++ proposals, score x ≤ score best) :
    score current ≤ score best :=
  elite current (List.mem_append_left _ mem)

end Portfolio

namespace Portfolio

-- Even an oracle scheduler cannot manufacture an answer outside its pool.
theorem pool_ceiling {α : Type} (ok : α → Bool) (b : Nat) (plan pool : List α)
    (allowed : plan ⊆ pool) (h : (run ok b plan).isSome = true) :
    pool.any ok = true := by
  obtain ⟨x, hx, valid⟩ := (success_iff ok b plan).mp h
  exact List.any_eq_true.mpr ⟨x, allowed (List.mem_of_mem_take hx), valid⟩

end Portfolio
