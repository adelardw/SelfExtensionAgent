import Std

/- A persistent library may change after a development attempt. Decisions share
   one hard budget. The transition and the independent checker are parameters. -/
namespace Extension

variable {T D X : Type}

structure World (T D X : Type) where
  valid : T → Prop
  incumbent : T
  trusted : valid incumbent
  proposals : List D
  synth : List T → D → T
  check : T → Bool
  sound : ∀ t, check t = true → valid t
  price : List T → D → Nat
  reward : X → List T → Nat → Nat

variable (w : World T D X)

/- The candidate never chooses its own acceptance. Negative results still cost. -/
def admit (lib : List T) (d : D) : List T :=
  let t := w.synth lib d
  if w.check t then t :: lib else lib

def Valid (lib : List T) := ∀ t ∈ lib, w.valid t

theorem retained (lib : List T) (d : D) : lib ⊆ admit w lib d := by
  simp only [admit]
  split <;> simp

theorem admitted (lib : List T) (d : D) (ok : Valid w lib) :
    Valid w (admit w lib d) := by
  intro t ht
  simp only [admit] at ht
  split at ht
  · rename_i h
    rcases List.mem_cons.mp ht with eq|old
    · exact eq ▸ w.sound _ h
    · exact ok t old
  · exact ok t ht

def publish (lib : List T) : List D → List T
  | [] => lib
  | d :: ds => publish (admit w lib d) ds

theorem lineage (lib : List T) (ds : List D) (ok : Valid w lib) :
    Valid w (publish w lib ds) ∧ lib ⊆ publish w lib ds := by
  induction ds generalizing lib with
  | nil => exact ⟨ok,List.Subset.refl _⟩
  | cons d ds ih =>
    obtain ⟨safe,incl⟩ := ih _ (admitted w lib d ok)
    exact ⟨safe, List.Subset.trans (retained w lib d) incl⟩

/- Given a finite workload x and a library, choose a sequence of development
   steps or stop and use the library. 'reward' includes execution, routing
   and final checks under the remaining budget. It need not increase. -/
def allowed (lib : List T) (b : Nat) :=
  w.proposals.filter fun d => decide (w.price lib d ≤ b)

def legal : Nat → List T → Nat → List D → Prop
  | _, _, _, [] => True
  | 0, _, _, _::_ => False
  | n+1, lib, b, d::ds =>
      d ∈ allowed w lib b ∧ legal n (admit w lib d) (b-w.price lib d) ds

def cost (lib : List T) : List D → Nat
  | [] => 0
  | d::ds => w.price lib d + cost (admit w lib d) ds

theorem feasible (n : Nat) (lib : List T) (b : Nat) (ds : List D)
    (ok : legal w n lib b ds) : cost w lib ds ≤ b := by
  induction ds generalizing n lib b with
  | nil => exact Nat.zero_le _
  | cons d rest ih =>
    cases n with
    | zero => exact False.elim ok
    | succ k =>
      rw [legal] at ok
      have fits := of_decide_eq_true (List.mem_filter.mp ok.1).2
      have later := ih _ _ _ ok.2
      rw [cost]
      omega

def score (x : X) (lib : List T) (b : Nat) (ds : List D) :=
  w.reward x (publish w lib ds) (b-cost w lib ds)

theorem step (x : X) (lib : List T) (b : Nat) (d : D) (ds : List D) :
    score w x lib b (d::ds) =
      score w x (admit w lib d) (b-w.price lib d) ds := by
  simp only [score,publish,cost,Nat.sub_sub]

/- A best legal sequence exists without assuming its designer knows future
   labels. This definition describes a retrospective upper bound. -/
def Optimal (x : X) (n : Nat) (lib : List T) (b : Nat) (ds : List D) :=
  legal w n lib b ds ∧ ∀ alt, legal w n lib b alt →
    score w x lib b alt ≤ score w x lib b ds

private theorem finite_max {A : Type} (f : A → Nat) (base : A) (xs : List A) :
    ∃ a ∈ base::xs, ∀ z ∈ base::xs, f z ≤ f a := by
  induction xs with
  | nil => exact ⟨base,by simp,by simp⟩
  | cons h t ih =>
    obtain ⟨a,ha,ge⟩ := ih
    rcases Nat.le_total (f a) (f h) with le|le
    · refine ⟨h,by simp,?_⟩
      intro z hz
      simp only [List.mem_cons] at hz
      rcases hz with rfl|rfl|m
      · exact Nat.le_trans (ge _ (by simp)) le
      · exact Nat.le_refl _
      · exact Nat.le_trans (ge _ (by simp [m])) le
    · refine ⟨a,by
        rcases List.mem_cons.mp ha with rfl|m
        · simp
        · simp [m],?_⟩
      intro z hz
      simp only [List.mem_cons] at hz
      rcases hz with rfl|rfl|m
      · exact ge _ (by simp)
      · exact le
      · exact ge _ (by simp [m])

theorem optimal_exists (x : X) (n : Nat) (lib : List T) (b : Nat) :
    ∃ ds, Optimal w x n lib b ds := by
  induction n generalizing lib b with
  | zero =>
    refine ⟨[], trivial, ?_⟩
    intro alt h
    cases alt with
    | nil => exact Nat.le_refl _
    | cons => exact False.elim h
  | succ k ih =>
    let next := fun d => Classical.choose (ih (admit w lib d) (b-w.price lib d))
    have best (d : D) : Optimal w x k (admit w lib d) (b-w.price lib d) (next d) :=
      Classical.choose_spec (ih _ _)
    let choices := (allowed w lib b).map (fun d => d :: next d)
    obtain ⟨ds,inMenu,ge⟩ := finite_max (score w x lib b) [] choices
    refine ⟨ds,?_,?_⟩
    · rcases List.mem_cons.mp inMenu with e|m
      · subst ds; trivial
      obtain ⟨d,h,rfl⟩ := List.mem_map.mp m
      exact ⟨h,(best d).1⟩
    intro alt ok
    cases alt with
    | nil => exact ge _ List.mem_cons_self
    | cons d tail =>
      have ub := ge (d::next d) (List.mem_cons_of_mem _ (List.mem_map.mpr ⟨d,ok.1,rfl⟩))
      rw [step] at ub ⊢
      exact Nat.le_trans ((best d).2 _ ok.2) ub

/- The real break-even criterion for one candidate. The gross improvement
   at reduced budget must exceed the opportunity cost on the old library.
   Monotonicity of the old library makes the truncated comparison exact. -/
theorem one_step_iff (x : X) (lib : List T) (b : Nat) (d : D)
    (fits : d ∈ allowed w lib b)
    (mon : ∀ i j, i ≤ j → w.reward x lib i ≤ w.reward x lib j) :
    let rem := b - w.price lib d
    let before := w.reward x lib b
    let reduced := w.reward x lib rem
    let after := w.reward x (admit w lib d) rem
    (legal w 1 lib b [d] ∧ score w x lib b [] < score w x lib b [d]) ↔
      before - reduced < after - reduced := by
  have h := mon _ _ (Nat.sub_le b (w.price lib d))
  simp only [score,cost,publish,Nat.add_zero,Nat.sub_zero,legal,fits,true_and]
  omega

theorem rejected_no_gain (x : X) (lib : List T) (b : Nat) (d : D)
    (mon : ∀ i j, i ≤ j → w.reward x lib i ≤ w.reward x lib j)
    (no : w.check (w.synth lib d) = false) :
    score w x lib b [d] ≤ score w x lib b [] := by
  simp only [score,cost,publish,admit,no,Bool.false_eq_true,if_false,Nat.add_zero,Nat.sub_zero]
  exact mon _ _ (Nat.sub_le _ _)

/- A probe can enable a future tool even with no stand-alone value. -/
def synergy : World Nat Nat Unit where
  valid := fun _ => True
  incumbent := 0
  trusted := trivial
  proposals := [1,2]
  synth := fun lib d => if d == 2 && !(lib.contains 1) then 0 else d
  check := fun n => n != 0
  sound := by simp
  price := fun _ _ => 1
  reward := fun _ lib b => if b > 0 && lib.contains 2 then 1 else 0

theorem needs_two :
    score synergy () [0] 3 [] = 0 ∧ score synergy () [0] 3 [1] = 0 ∧
    score synergy () [0] 3 [2] = 0 ∧ score synergy () [0] 3 [1,2] = 1 ∧
    score synergy () [0] 2 [1,2] = 0 := by decide +kernel

/- A failed investment has a real opportunity cost. A successful build
   can still be worse on a different workload. -/
def shifted : World Nat Nat Bool where
  valid := fun _ => True
  incumbent := 0
  trusted := trivial
  proposals := [1,2]
  synth := fun _ d => d
  check := fun n => n == 1
  sound := by simp
  price := fun _ _ => 1
  reward := fun x lib b => if x then
    (if lib.contains 1 && b > 0 then 1 else 0)
    else if 2 ≤ b then 1 else 0

theorem shift_counterexample :
    score shifted true [0] 2 [] < score shifted true [0] 2 [1] ∧
    score shifted false [0] 2 [1] < score shifted false [0] 2 [] ∧
    score shifted false [0] 2 [2] < score shifted false [0] 2 [] := by decide +kernel

/- Realizable guarantee for a stream of checked attempts. No future rows
   are needed for funding. A row is the entire episode, including training. -/
structure Row where
  primary : Nat
  build : Nat
  retry : Nat
  first : Bool
  second : Bool

def Row.fee (r : Row) := r.build + r.retry + r.primary

def funded (cap : Nat) : Nat → List Row → Prop
  | _, [] => True
  | balance, r :: rs =>
      r.primary ≤ cap ∧ r.retry ≤ cap ∧ r.build + r.retry ≤ balance ∧
      (r.first = true → r.retry = 0) ∧
      funded cap (balance - (r.build + r.retry) + (cap - r.primary)) rs

def spent (rs : List Row) := (rs.map Row.fee).sum

theorem prefix_budget (cap balance : Nat) (rs : List Row)
    (ok : funded cap balance rs) (n : Nat) :
    spent (rs.take n) ≤ balance + (rs.take n).length * cap := by
  induction rs generalizing n balance with
  | nil => simp [spent]
  | cons r rs ih =>
    cases n with
    | zero => simp [spent]
    | succ k =>
      obtain ⟨hp,_,can,_,tail⟩ := ok
      have h := ih _ tail k
      simp only [List.take_succ_cons,List.length_cons,Nat.succ_mul,spent,
        List.map_cons,List.sum_cons,Row.fee] at h ⊢
      omega

def accepted (rs : List Row) := rs.countP (fun r => r.first || r.second)
def protectedHits (rs : List Row) := rs.countP Row.first
def rescued (rs : List Row) := rs.countP (fun r => !r.first && r.second)

theorem protected_exact (rs : List Row) :
    accepted rs = protectedHits rs + rescued rs := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    simp only [accepted,protectedHits,rescued,List.countP_cons] at ih ⊢
    cases r.first <;> cases r.second <;> simp <;> omega

/- Online index on one immutable revision. xs are avoidable nonnegative
   scan costs, net of per-lookup base cost. The decision sees the current
   request before paying it. Construction and validation succeed for price c. -/
def online (c : Nat) : Nat → List Nat → Nat
  | rent, [] => rent
  | rent, x::xs =>
    if rent+x < c then online c (rent+x) xs else rent+c

theorem online_cases (c rent : Nat) (xs : List Nat) (h : rent < c) :
    (rent+xs.sum < c ∧ online c rent xs = rent+xs.sum) ∨
    (c ≤ rent+xs.sum ∧ c ≤ online c rent xs ∧ online c rent xs < 2*c) := by
  induction xs generalizing rent with
  | nil => exact Or.inl ⟨h,rfl⟩
  | cons x xs ih =>
    rw [online,List.sum_cons,← Nat.add_assoc]
    split
    · rename_i e
      exact ih _ e
    · right; omega

theorem competitive (base c : Nat) (xs : List Nat) (pos : 0 < c) :
    let opt := min (base+xs.sum) (base+c)
    opt ≤ base+online c 0 xs ∧ base+online c 0 xs ≤ 2*opt ∧
      base+online c 0 xs < base+2*c := by
  have h := online_cases c 0 xs pos
  dsimp only
  omega

theorem tight (c : Nat) (pos : 0 < c) :
    online c 0 [c-1,1] = 2*c-1 := by
  rw [online,if_pos (by omega),online,if_neg (by omega)]
  omega

/- A certificate binds *all* answers to the reference, not a few smoke tests. -/
def lookup {K V : Type} (rev storedRev : Nat) (good : Bool)
    (scan stored : K → V) (key : K) :=
  if rev == storedRev && good then stored key else scan key

theorem exact_lookup {K V : Type} (rev storedRev : Nat) (good : Bool)
    (scan stored : K → V) (key : K)
    (checked : rev = storedRev → good = true → ∀ k, stored k = scan k) :
    lookup rev storedRev good scan stored key = scan key := by
  unfold lookup
  split
  · rename_i h
    simp only [Bool.and_eq_true,beq_iff_eq] at h
    exact checked h.1 h.2 _
  · rfl

/- On a shared prefix, only disagreements between the two continuations
   can affect the final result. Each may use a different causal budget. -/
structure Pair where
  first : Bool
  resume : Bool
  extension : Bool

def hitsWith (choose : Pair → Bool) (rs : List Pair) :=
  rs.countP fun r => r.first || choose r

def exclusive (choose other : Pair → Bool) (rs : List Pair) :=
  rs.countP fun r => !r.first && choose r && !other r

theorem net_gain (rs : List Pair) :
    hitsWith Pair.extension rs + exclusive Pair.resume Pair.extension rs =
      hitsWith Pair.resume rs + exclusive Pair.extension Pair.resume rs := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    simp only [hitsWith,exclusive,List.countP_cons] at ih ⊢
    cases r.first <;> cases r.resume <;> cases r.extension <;> simp <;> omega

/- A minimal counterexample to any distribution-free choice between two
   incomparable continuations after the same miss. -/
theorem no_safe_switch : ∀ chooseNew : Bool, ∃ old new : Bool,
    (if chooseNew then new else old) = false ∧ (old || new) = true := by
  intro chooseNew
  exact ⟨chooseNew,!chooseNew,by cases chooseNew <;> decide⟩

/- Kernel replay of concrete escaping witnesses is generated in batches.
   The checker uses original input coordinates and requires exact equality. -/
structure Fill where
  weights : List Nat
  bins : Nat
  capacity : Nat
  answer : List Nat

def validFill (f : Fill) : Bool :=
  f.weights.length == f.answer.length && f.answer.all (· < f.bins) &&
    (List.range f.bins).all fun j =>
      (f.weights.zip f.answer).foldl (fun s p => if p.2 == j then s+p.1 else s) 0 == f.capacity

theorem batch_valid {xs : List Fill} (ok : xs.all validFill = true) :
    ∀ x ∈ xs, validFill x = true := List.all_eq_true.mp ok

#print axioms batch_valid
#print axioms net_gain
#print axioms no_safe_switch
#print axioms lineage
#print axioms feasible
#print axioms optimal_exists
#print axioms one_step_iff
#print axioms rejected_no_gain
#print axioms needs_two
#print axioms shift_counterexample
#print axioms prefix_budget
#print axioms protected_exact
#print axioms competitive
#print axioms tight
#print axioms exact_lookup
end Extension
