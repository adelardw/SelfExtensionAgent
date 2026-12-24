import Std

/- Abstract permission ceilings, per-wave bounds and absorbing context isolation.
   This abstraction deliberately has no accuracy oracle and no cost predictor. -/
namespace NodeHarness

structure Limits where
  tool : Nat → Prop
  driver : Nat → Prop
  width : Nat
  turns : Nat
  bytes : Nat
  privateContext : Bool

def restrict (p r : Limits) : Limits where
  tool t := p.tool t ∧ r.tool t
  driver h := p.driver h ∧ r.driver h
  width := min p.width r.width
  turns := min p.turns r.turns
  bytes := min p.bytes r.bytes
  privateContext := p.privateContext || r.privateContext

def Weaker (a b : Limits) : Prop :=
  (∀ t, a.tool t → b.tool t) ∧ (∀ h, a.driver h → b.driver h) ∧
  a.width ≤ b.width ∧ a.turns ≤ b.turns ∧ a.bytes ≤ b.bytes ∧
  (b.privateContext = true → a.privateContext = true)

theorem weaker_refl (a : Limits) : Weaker a a := by
  simp [Weaker]

theorem weaker_trans {a b c : Limits} (h : Weaker a b) (g : Weaker b c) :
    Weaker a c := by
  rcases h with ⟨ht,hd,hw,hn,hb,hp⟩
  rcases g with ⟨gt,gd,gw,gn,gb,gp⟩
  exact ⟨fun t x => gt t (ht t x), fun d x => gd d (hd d x),
         Nat.le_trans hw gw, Nat.le_trans hn gn, Nat.le_trans hb gb, fun x => hp (gp x)⟩

theorem restrict_below (p r : Limits) : Weaker (restrict p r) p := by
  exact ⟨fun _ h => h.1, fun _ h => h.1, Nat.min_le_left _ _, Nat.min_le_left _ _,
         Nat.min_le_left _ _, fun h => by simp [restrict, h]⟩

/-- Strongest joint policy among those admitted by both participants. -/
theorem greatest_joint (a p r : Limits) :
    Weaker a (restrict p r) ↔ Weaker a p ∧ Weaker a r := by
  unfold Weaker
  simp only [restrict, Nat.le_min, Bool.or_eq_true]
  constructor
  · rintro ⟨t,d,⟨w,v⟩,⟨s,u⟩,⟨b,c⟩,q⟩
    exact ⟨⟨fun i x => (t i x).1,fun i x => (d i x).1,w,s,b,fun x => q (.inl x)⟩,
           ⟨fun i x => (t i x).2,fun i x => (d i x).2,v,u,c,fun x => q (.inr x)⟩⟩
  · rintro ⟨⟨t,d,w,s,b,q⟩,⟨t',d',v,u,c,q'⟩⟩
    exact ⟨fun i x => ⟨t i x,t' i x⟩,fun i x => ⟨d i x,d' i x⟩,
           ⟨w,v⟩,⟨s,u⟩,⟨b,c⟩,fun x => x.elim q q'⟩

theorem finite_path (root : Limits) (path : List Limits) :
    Weaker (path.foldl restrict root) root := by
  induction path generalizing root with
  | nil => exact weaker_refl _
  | cons h t ih => exact weaker_trans (ih _) (restrict_below root h)

/-- Per-edge bounds cannot stand in for admission against a common pool. -/
theorem reserve (pool parent : Nat) (costs : List Nat)
    (admit : costs.sum + parent ≤ pool) : parent ≤ pool - costs.sum := by
  omega

theorem separate_checks_insufficient :
    ∃ (pool a b : Nat), a ≤ pool ∧ b ≤ pool ∧ pool < a + b := by
  exact ⟨1,1,1,by decide⟩

#print axioms greatest_joint
#print axioms finite_path
#print axioms reserve
#print axioms separate_checks_insufficient
end NodeHarness
