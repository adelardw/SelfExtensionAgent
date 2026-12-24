import Std

/- S is observable controller state including its belief about hidden worlds.
   Each distinct report has ONE successor: merge indistinguishable histories.
   Natural fees are encoded as extra + 1. Actions may change the configuration. -/
namespace Boundary
variable {S A O R : Type}

structure Interface (S A O R : Type) where
  finish : S → R → Prop
  allowed : S → A → Prop
  extra : S → A → Nat
  next : S → A → O → Option S

inductive Plan (A O R : Type) where
  | stop (r : R)
  | act (a : A) (follow : O → Plan A O R)

variable (g : Interface S A O R) (enable : A → Prop)

def legal (s : S) (a : A) (n : Nat) : Prop :=
  enable a ∧ g.allowed s a ∧ g.extra s a ≤ n ∧ ∃ o t, g.next s a o = some t

-- A semantic judgement for a specified contingent program. All reachable
-- outcomes must be handled. An impossible action cannot prove anything.
inductive Safe : S → Nat → Plan A O R → Prop where
  | stop {s b r} : g.finish s r → Safe s b (.stop r)
  | act {s n a follow} : legal g enable s a n →
      (∀ o t, g.next s a o = some t → Safe t (n - g.extra s a) (follow o)) →
      Safe s (n+1) (.act a follow)

def win (s : S) (b : Nat) : Prop :=
  (∃ r, g.finish s r) ∨
    match b with
    | 0 => False
    | n+1 => ∃ a, legal g enable s a n ∧
        ∀ o t, g.next s a o = some t → win t (n - g.extra s a)
termination_by b
decreasing_by omega

-- A losing certificate must cover EVERY legal first action. Its bad
-- continuation can depend on that action.
def blocked (s : S) (b : Nat) : Prop :=
  (∀ r, ¬ g.finish s r) ∧
    match b with
    | 0 => True
    | n+1 => ∀ a, legal g enable s a n →
        ∃ o t, g.next s a o = some t ∧ blocked t (n - g.extra s a)
termination_by b
decreasing_by omega

theorem necessary {s b p} (h : Safe g enable s b p) : win g enable s b := by
  induction h with
  | stop f => rw [win.eq_def]; exact .inl ⟨_, f⟩
  | act ok _ ih => rw [win.eq_def]; exact .inr ⟨_, ok, ih⟩

theorem sufficient (s : S) (b : Nat) :
    win g enable s b → ∃ p, Safe g enable s b p := by
  classical
  induction b using Nat.strongRecOn generalizing s with
  | ind b ih =>
    rw [win.eq_def]
    rintro (⟨r,h⟩ | step)
    · exact ⟨.stop r, .stop h⟩
    cases b with
    | zero => contradiction
    | succ n =>
      obtain ⟨a,ok,next⟩ := step
      have sub (o : O) (t : S) (e : g.next s a o = some t) :=
        ih (n - g.extra s a) (by omega) t (next o t e)
      obtain ⟨o₀,t₀,e₀⟩ := ok.2.2.2
      let fallback := Classical.choose (sub o₀ t₀ e₀)
      let f : O → Plan A O R := fun o =>
        if h : ∃ t, g.next s a o = some t then
          Classical.choose (sub o (Classical.choose h) (Classical.choose_spec h))
        else fallback
      refine ⟨.act a f, .act ok ?_⟩
      intro o t e
      have h : ∃ u, g.next s a o = some u := ⟨t,e⟩
      have eq : Classical.choose h = t := Option.some.inj ((Classical.choose_spec h).symm.trans e)
      subst t
      simp only [f, dif_pos h]
      exact Classical.choose_spec (sub o _ e)

theorem exact_boundary (s : S) (b : Nat) :
    win g enable s b ↔ ∃ p, Safe g enable s b p :=
  ⟨sufficient g enable s b, fun ⟨_,h⟩ => necessary g enable h⟩

theorem obstruction (s : S) (b : Nat) :
    blocked g enable s b ↔ ¬ win g enable s b := by
  classical
  induction b using Nat.strongRecOn generalizing s with
  | ind b ih =>
    rw [blocked.eq_def,win.eq_def]
    cases b with
    | zero => simp
    | succ n =>
      simp only [not_or, not_exists]
      apply and_congr_right
      intro _
      constructor
      · intro deny a h
        obtain ⟨o,t,e,ht⟩ := deny a h.1
        exact (ih (n-g.extra s a) (by omega) t).mp ht (h.2 o t e)
      · intro deny a ok
        apply Classical.byContradiction
        intro no
        apply deny a
        refine ⟨ok, ?_⟩
        intro o t e
        apply Classical.byContradiction
        intro lose
        exact no ⟨o,t,e,(ih (n-g.extra s a) (by omega) t).mpr lose⟩

-- A component is indispensable at this state and budget exactly when
-- some plan works and every plan that avoids the component fails.
theorem indispensable (without : A → Prop) (s : S) (b : Nat) :
    (win g enable s b ∧ blocked g (fun a => enable a ∧ without a) s b) ↔
    ((∃ p, Safe g enable s b p) ∧
      ∀ p, ¬ Safe g (fun a => enable a ∧ without a) s b p) := by
  rw [obstruction, exact_boundary, exact_boundary, not_exists]

#print axioms exact_boundary
#print axioms obstruction
#print axioms indispensable
end Boundary

namespace Boundary
variable {S A O R : Type} (g : Interface S A O R)

-- If a single executor can realize every observation and successor at the
-- same price, consuming the same remaining budget is always possible.
-- Here the same underlying action can have two distinct implementation names.
theorem simulate (large small : A → Prop)
    (copy : ∀ s a, large a → g.allowed s a →
      ∃ c, small c ∧ g.allowed s c ∧ g.extra s c ≤ g.extra s a ∧
        g.next s c = g.next s a)
    {s b p} (h : Safe g large s b p) :
    ∀ B ≥ b, ∃ t, Safe g small s B t := by
  classical
  induction h with
  | stop f => exact fun _ _ => ⟨_, .stop f⟩
  | @act s n a follow ok _ ih =>
    intro B bound
    obtain ⟨c,hc,allowed,price,equivalent⟩ := copy s a ok.1 ok.2.1
    obtain ⟨o₀,t₀,e₀⟩ := ok.2.2.2
    cases B with
    | zero => omega
    | succ k =>
      have room := ok.2.2.1
      have sub (o : O) (t : S) (e : g.next s a o = some t) :=
        ih o t e (k - g.extra s c) (by omega)
      let fallback := Classical.choose (sub o₀ t₀ e₀)
      let after : O → Plan A O R := fun o =>
        if h : ∃ t, g.next s a o = some t then
          Classical.choose (sub o (Classical.choose h) (Classical.choose_spec h))
        else fallback
      refine ⟨.act c after, .act ⟨hc,allowed,by omega,o₀,t₀,by rw [equivalent]; exact e₀⟩ ?_⟩
      intro o t e
      rw [equivalent] at e
      have h : ∃ u, g.next s a o = some u := ⟨t,e⟩
      have eq : Classical.choose h = t := Option.some.inj ((Classical.choose_spec h).symm.trans e)
      subst t
      simp only [after, dif_pos h]
      exact Classical.choose_spec (sub o _ e)

theorem monotone {x y : A → Prop} (subset : ∀ a, x a → y a) {s b B}
    (room : b ≤ B) (h : win g x s b) : win g y s B := by
  obtain ⟨p,hp⟩ := (exact_boundary g x s b).mp h
  exact (exact_boundary g y s B).mpr
    (simulate g x y (fun _ a h ok => ⟨a,subset a h,ok, Nat.le_refl _,rfl⟩) hp B room)

-- Capability families can overlap, a single action may require several.
-- A is available, K is the type of capabilities, uses is the incidence table.
variable {K : Type} (uses : A → K → Prop)
def has (pool : K → Prop) (a : A) := ∀ k, uses a k → pool k

theorem minimal_iff (pool : K → Prop) (s : S) (b : Nat) :
    (win g (has uses pool) s b ∧ ∀ sub : K → Prop, (∀ k, sub k → pool k) → win g (has uses sub) s b →
      ∀ k, pool k → sub k) ↔
    (win g (has uses pool) s b ∧ ∀ k, pool k → blocked g (has uses (fun j => pool j ∧ j ≠ k)) s b) := by
  classical
  apply and_congr_right
  intro _
  constructor
  · intro minimal k hk
    apply (obstruction g _ s b).mpr
    intro smaller
    exact (minimal _ (fun _ v => v.1) smaller k hk).2 rfl
  · intro missing sub subset ok k hk
    apply Classical.byContradiction
    intro no
    apply (obstruction g _ s b).mp (missing k hk)
    apply monotone g _ (Nat.le_refl b) ok
    intro a ha j hj
    exact ⟨subset j (ha j hj),fun e => no (e ▸ ha j hj)⟩


-- A winning pool contains an inclusion-minimal winning subpool. No powerset
-- enumeration is required in this proof. Drop a dispensable capability and
-- apply strong induction to the strictly shorter list of available capabilities.
def core (pool : K → Prop) (s : S) (b : Nat) :=
  win g (has uses pool) s b ∧
  ∀ k, pool k → blocked g (has uses (fun j => pool j ∧ j ≠ k)) s b

theorem frontier_iff (catalog : List K) (full : ∀ k, k ∈ catalog)
    (pool : K → Prop) (s : S) (b : Nat) :
    win g (has uses pool) s b ↔
      ∃ small : K → Prop, (∀ k, small k → pool k) ∧ core g uses small s b := by
  classical
  constructor
  · intro ok
    suffices shrink : ∀ (active : List K) (c : K → Prop), (∀ k, c k → k ∈ active) →
        win g (has uses c) s b →
        ∃ small : K → Prop, (∀ k, small k → c k) ∧ core g uses small s b from
      shrink catalog pool (fun k _ => full k) ok
    intro active
    induction active using WellFounded.induction (measure (fun xs : List K => xs.length)).wf with
    | h active ih =>
      intro c covers solvable
      by_cases removable : ∃ k, c k ∧ win g (has uses (fun j => c j ∧ j ≠ k)) s b
      · obtain ⟨k,hk,still⟩ := removable
        let reduced := active.filter (fun j => decide (j ≠ k))
        have lt : reduced.length < active.length :=
          List.length_filter_lt_length_iff_exists.mpr ⟨k,covers k hk,by simp⟩
        obtain ⟨small,sub,proof⟩ := ih reduced lt (fun j => c j ∧ j ≠ k)
          (fun j hj => List.mem_filter.mpr ⟨covers j hj.1, decide_eq_true hj.2⟩) still
        exact ⟨small, fun j h => (sub j h).1, proof⟩
      · refine ⟨c,fun _ h => h,solvable,?_⟩
        intro k hk
        exact (obstruction g _ s b).mpr (fun w => removable ⟨k,hk,w⟩)
  · rintro ⟨small,sub,ok,_⟩
    exact monotone g (fun _ h k used => sub k (h k used)) (Nat.le_refl b) ok

#print axioms frontier_iff

#print axioms simulate
#print axioms monotone
#print axioms minimal_iff
end Boundary
